"""Time the building blocks of a Newton-Krylov step on one device.

Prints milliseconds per call, on boxes of one cell type with the discretization settings of the DPW-8 W1 case (SA-neg,
primitive unknowns, pressure shock switch, no reconstructed viscous flux):

* ``coefficients``, ``residual`` (coefficients given) and ``product``, the residual evaluation of a matrix-free product;
* ``jacobian``, the assembled Jacobian, and ``spmv``, a product with it;
* ``orthogonalize``, one Arnoldi step against ``--vectors`` basis vectors;
* ``ilu0 factor`` and ``ilu0 solve``, with the number of levels of the triangular solves.

Usage::

    python scripts/bench_kernels.py --device cuda:0 --nodes 150000
    python scripts/bench_kernels.py --device cpu --nodes 2000 --kinds tet,hex
    python scripts/bench_kernels.py --device cuda:0 --json before.json     # then compare two versions of the code
    PYTHONPATH=../other_version/src python scripts/bench_kernels.py        # another version of the code

Without ``PYTHONPATH`` the script times the code of its own folder, also if another copy is installed. The first line of
the output names the folder that was timed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import warp as wp

if not any(Path(p, "rans_warp").is_dir() for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import rans_warp  # noqa: E402
from rans_warp.runtime import initialize  # noqa: E402

initialize(quiet=True)

from rans_warp.discretization.euler import EulerSettings  # noqa: E402
from rans_warp.discretization.rans import RANSDiscretization  # noqa: E402
from rans_warp.linalg.krylov import fgmres  # noqa: E402
from rans_warp.linalg.precond import BlockILU0  # noqa: E402
from rans_warp.mesh.generators import box_mesh  # noqa: E402
from rans_warp.physics.gas import FreeStream, primitive_to_conservative  # noqa: E402
from rans_warp.physics.sa_neg import SAModel  # noqa: E402
from rans_warp.physics.viscous import ViscousGas  # noqa: E402
from rans_warp.types import vec6d  # noqa: E402

KINDS = ("tet", "prism", "pyramid", "hex")


def build(kind: str, nodes: int, device) -> tuple[RANSDiscretization, wp.array]:
    """A RANS box with two no-slip walls and a smooth state that switches the shock capturing on."""
    n = max(2, round(nodes ** (1.0 / 3.0)) - 1)
    if kind == "pyramid":  # its boxes have one extra node per cube
        n = max(2, round((nodes / 2.0) ** (1.0 / 3.0)))
    mesh = box_mesh(kind, n, perturb=0.15, seed=3)
    bcs = {"ymin": "no_slip_adiabatic", "ymax": "no_slip_adiabatic"}
    bcs.update({m.name: "farfield" for m in mesh.markers if m.name not in bcs})
    st = EulerSettings(variables="primitive", sc_method="pressure", sc_pressure_kappa=0.5, viscous_strong_residual=False)
    disc = RANSDiscretization(mesh, FreeStream(mach=0.76, alpha=0.5), ViscousGas(reynolds=1000.0), SAModel(ft2=True), bcs,
                              st, device=device)
    x = mesh.coords
    vel = np.stack([0.9 - 0.5 * x[:, 0], 0.1 * np.cos(2 * x[:, 2]), -0.1 * x[:, 0] * x[:, 1]], 1)
    U = primitive_to_conservative(1 + 0.2 * np.sin(3 * x[:, 0]), vel, (1 + 0.6 * x[:, 0] ** 2) / 1.4,
                                  4.0 + 3.0 * np.sin(2 * x[:, 0]))
    return disc, disc.solver_state(U)


def timed(device, fn, seconds: float) -> float:
    """Milliseconds per call: the fastest of the calls that fit in ``seconds``, after two warm-up calls."""
    for _ in range(2):  # compile; capture a graph
        fn()
    wp.synchronize_device(device)
    best, t_end, calls = np.inf, time.perf_counter() + seconds, 0
    while calls < 3 or time.perf_counter() < t_end:
        t0 = time.perf_counter()
        fn()
        wp.synchronize_device(device)
        best = min(best, time.perf_counter() - t0)
        calls += 1
    return 1e3 * best


class _Shift:
    """A cheap operator with a full Krylov space, so that the Arnoldi process dominates the solve."""

    shape = None

    def __init__(self, n: int, device):
        self.d = wp.array(np.linspace(1.0, 50.0, 6 * n).reshape(n, 6), dtype=vec6d, device=device)

    def matvec(self, x, y, z, alpha, beta):
        wp.launch(_scale_kernel, dim=x.shape[0], inputs=[self.d, x, y, wp.float64(alpha), wp.float64(beta)], outputs=[z],
                  device=x.device)


@wp.kernel(enable_backward=False)
def _scale_kernel(d: wp.array(dtype=vec6d), x: wp.array(dtype=vec6d), y: wp.array(dtype=vec6d), alpha: wp.float64,
                  beta: wp.float64, z: wp.array(dtype=vec6d)):
    i = wp.tid()
    s = alpha * wp.cw_mul(d[i], x[i])
    if beta != wp.float64(0.0):
        s += beta * y[i]
    z[i] = s


def bench(kind: str, args) -> dict:
    """All timings of one cell type."""
    import warp.sparse as wps
    from warp.optim.linear import LinearOperator

    disc, X = build(kind, args.nodes, args.device)
    dev, n = disc.device, disc.mesh.n_nodes
    co = disc.coefficients(X)
    R = disc.residual(X, co)
    A = disc.jacobian(X, co)
    ms = {
        "coefficients": timed(dev, lambda: disc.coefficients(X), args.seconds),
        "residual": timed(dev, lambda: disc.residual(X, co, out=R), args.seconds),
        "product": timed(dev, lambda: disc.residual(X, None, out=R), args.seconds),
        "jacobian": timed(dev, lambda: disc.jacobian(X, co, out=A), args.seconds),
    }
    y = wp.zeros_like(R)
    ms["spmv"] = timed(dev, lambda: wps.bsr_mv(A, R, y), args.seconds)
    # a solve of m iterations orthogonalizes against 1 ... m vectors: m = 2 k - 1 averages k
    m = 2 * args.vectors - 1
    shift = _Shift(n, dev)
    op = LinearOperator(shape=(6 * n, 6 * n), dtype=wp.float64, device=dev, matvec=shift.matvec)
    b = wp.array(np.random.default_rng(0).standard_normal((n, 6)), dtype=vec6d, device=dev)
    ms["orthogonalize"] = timed(dev, lambda: fgmres(op, b, wp.zeros_like(b), tol=1e-300, restart=m, maxiter=m),
                                args.seconds) / m
    disc.jacobian(X, co, out=A)
    wp.launch(_dominant_kernel, dim=n, inputs=[disc.pattern.offsets, disc.pattern.diagonal_blocks()],
              outputs=[A.values], device=dev)
    ilu = BlockILU0(disc.pattern)
    ms["ilu0 factor"] = timed(dev, lambda: ilu.factorize(A), args.seconds)
    ms["ilu0 solve"] = timed(dev, lambda: ilu.apply(b, y), args.seconds)
    cells = sum(c.shape[0] for c in disc.dmesh.cells.values())
    return {"nodes": n, "cells": cells, "blocks": disc.pattern.nnz, "levels": ilu.schedule.n_lower, "ms": ms}


@wp.kernel(enable_backward=False)
def _dominant_kernel(offsets: wp.array(dtype=wp.int32), diag: wp.array(dtype=wp.int32),
                     values: wp.array(dtype=wp.types.matrix(shape=(6, 6), dtype=wp.float64))):
    """Diagonal shift that makes the factorization well defined (its cost does not depend on the values)."""
    i = wp.tid()
    s = wp.float64(0.0)
    for p in range(offsets[i], offsets[i + 1]):
        s += wp.sqrt(wp.ddot(values[p], values[p]))
    values[diag[i]] = values[diag[i]] + s * wp.identity(n=6, dtype=wp.float64)


def main() -> None:
    """Command line."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--nodes", type=int, default=150000, help="approximate number of nodes")
    ap.add_argument("--kinds", default=",".join(KINDS), help="cell types, comma-separated")
    ap.add_argument("--vectors", type=int, default=30, help="basis vectors of the 'orthogonalize' row")
    ap.add_argument("--seconds", type=float, default=0.5, help="measuring time per row")
    ap.add_argument("--json", type=Path, help="also write the results to this file")
    args = ap.parse_args()
    out = {k: bench(k, args) for k in args.kinds.split(",")}
    print(Path(rans_warp.__file__).parent)
    print(f"{args.device}, ms per call\n{'':16}" + "".join(f"{k:>12}" for k in out))
    for row in ("nodes", "cells", "blocks", "levels"):
        print(f"{row:16}" + "".join(f"{r[row]:12d}" for r in out.values()))
    for row in next(iter(out.values()))["ms"]:
        print(f"{row:16}" + "".join(f"{r['ms'][row]:12.3f}" for r in out.values()))
    if args.json:
        args.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
