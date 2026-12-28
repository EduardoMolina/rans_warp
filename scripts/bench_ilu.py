"""Time the block ILU(0) and ILUB preconditioners of a case, with and without graph capture.

Builds the case's mesh (with its node ordering) and discretization, assembles
the Jacobian at the free stream plus the pseudo-time term at a given CFL
number, then times, for graph capture off and on:

* the level-scheduled factorization,
* one ILU(0) application (forward and backward solves),
* one ILUB application (``--sweeps`` Richardson iterations),

and checks that both modes give the same result. Times are averages over
``--repeat`` calls after one warm-up call (and the capture), with the device
synchronized around each batch.

Usage::

    python scripts/bench_ilu.py cases/onera_m6/turb_hexa.toml --device cuda:0
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import warp as wp

from rans_warp.config.case import load_case
from rans_warp.io.mesh_io import read_mesh
from rans_warp.linalg.precond import BlockILU0, BlockILUSmoother
from rans_warp.mesh.ordering import rcm_order, renumber_nodes
from rans_warp.runtime import initialize
from rans_warp.solver import ptc
from rans_warp.solver.backend import make_backend
from rans_warp.solver.driver import build_discretization
from rans_warp.types import mat66d, vec6d


def _timed(dev, fn, repeat: int) -> float:
    fn()  # warm-up (eager), then the capture on the second call
    fn()
    wp.synchronize_device(dev)
    t0 = time.perf_counter()
    for _ in range(repeat):
        fn()
    wp.synchronize_device(dev)
    return (time.perf_counter() - t0) / repeat


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("case", help="case TOML file")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--cfl", type=float, default=1000.0, help="CFL number of the pseudo-time term")
    ap.add_argument("--sweeps", type=int, default=20, help="Richardson iterations of ILUB")
    ap.add_argument("--repeat", type=int, default=20)
    ap.add_argument("--ilu-precision", default="double", choices=("double", "single"), help="storage of the factors")
    args = ap.parse_args()

    initialize(quiet=True)
    dev = wp.get_device(args.device)
    case = load_case(args.case)
    mesh = read_mesh(case.mesh.file, fix=case.mesh.fix, device=dev)
    if case.mesh.reorder == "rcm":
        mesh = renumber_nodes(mesh, rcm_order(mesh))
    disc = build_discretization(case, mesh, dev)  # not the device of the case
    n = mesh.n_nodes
    X = disc.freestream_state()
    co = disc.coefficients(X)
    A = disc.pattern.make_matrix(mat66d)
    disc.jacobian(X, co, out=A)
    bk = make_backend(disc, X)
    Tm = disc.time_matrix(X) if getattr(disc, "variables", "") == "primitive" else None
    mask = getattr(disc, "pseudo_time_mask", None)
    if Tm is not None and mask is None:
        mask = bk.ones_mask()
    ptc._add_pseudo_time_matrix(bk, bk.diagonal_blocks(), disc.nodal_time_scale(co), args.cfl, mask, Tm, A)
    b = wp.array(np.random.default_rng(0).normal(size=(n, 6)), dtype=vec6d, device=dev)

    results = {}
    for capture in (False, True):
        ilu = BlockILU0(disc.pattern, capture=capture, precision=args.ilu_precision)
        s = ilu.schedule
        if not capture:
            print(f"{n} nodes, {disc.pattern.nnz} blocks, {s.n_lower} lower and {s.n_upper} upper levels "
                  f"({n / s.n_lower:.0f} rows per level), {args.ilu_precision}-precision factors, device {dev}", flush=True)
        t_fac = _timed(dev, lambda: ilu.factorize(A), args.repeat)
        x = wp.zeros_like(b)
        t_ilu = _timed(dev, lambda: ilu.apply(b, x), args.repeat)
        smoother = BlockILUSmoother(disc.pattern, sweeps=args.sweeps, capture=capture,
                                    precision=args.ilu_precision).factorize(A)
        z = wp.zeros_like(b)
        t_ilub = _timed(dev, lambda: smoother.apply(b, z), max(1, args.repeat // 4))
        results[capture] = (x.numpy(), z.numpy())
        levels = s.n_lower + s.n_upper
        print(f"capture {'on ' if capture else 'off'}: factorize {1e3 * t_fac:8.2f} ms | "
              f"ILU apply {1e3 * t_ilu:8.3f} ms ({1e6 * t_ilu / levels:6.2f} us/level) | "
              f"ILUB({args.sweeps}) apply {1e3 * t_ilub:9.2f} ms | ILUB iterations {smoother.last_iterations}",
              flush=True)
    for k, name in enumerate(("ILU", "ILUB")):
        a, c = results[False][k], results[True][k]
        print(f"{name}: max |capture on - off| / max |off| = {np.abs(c - a).max() / np.abs(a).max():.2e}")


if __name__ == "__main__":
    main()
