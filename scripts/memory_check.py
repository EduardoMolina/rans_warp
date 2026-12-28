"""Peak memory of a steady case on every GPU, measured with two nonlinear steps.

The peak depends on the arrays in use, not on how far a run has converged, so one step with the
assembled Jacobian and one with matrix-free products (JFNK) from the free stream show it. Both start
above ``cfl_cap``, where the preconditioner is built from a matrix of its own. GMRES allocates all its
``linear_restart`` vectors but stops after two, so the steps are useless as such and end after one attempt.
Nothing is written.

Three values per device, in GB (1e9 bytes):

``set-up``, ``assembled``, ``JFNK``
    the largest use of Warp's memory pool up to the end of that phase, so they never decrease;
``card``
    memory of the whole card in use at the end: also what the pool keeps in reserve, the CUDA
    context, and other programs. It decides whether a grid fits.

On the CPU, the first three are the bytes that Warp allocates, over all partitions together.

Usage::

    python scripts/memory_check.py cases/HLPW6-TC1/case.toml
    python scripts/memory_check.py cases/HLPW6-TC1/case.toml --ilu-precision single
    python scripts/memory_check.py cases/HLPW6-TC1/case.toml --partitions 1 --ilu-precision single
    PYTHONPATH=../other_version/src python scripts/memory_check.py cases/HLPW6-TC1/case.toml    # another version of the code
"""

from __future__ import annotations

import argparse
import math
from dataclasses import replace
from pathlib import Path

import warp as wp

import rans_warp
from rans_warp.config.case import CaseError, load_case
from rans_warp.io.mesh_io import read_mesh
from rans_warp.mesh.ordering import rcm_order, renumber_nodes
from rans_warp.runtime import initialize
from rans_warp.solver.driver import (
    build_discretization,
    build_distributed_discretization,
)
from rans_warp.solver.ptc import solve_ptc


def _peaks(devices) -> list[int]:
    """Largest use of the memory pool of each GPU so far; on the CPU the peak of all allocations."""
    if devices[0].is_cuda:
        return [wp.get_mempool_used_mem_high(d) for d in devices]
    return [int(wp._src.context.runtime.core.wp_alloc_tracker_get_peak_bytes())]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("case", type=Path)
    ap.add_argument("--partitions", type=int, default=None, help="default: the case's")
    ap.add_argument("--ilu-precision", default=None, choices=("double", "single"), help="default: the case's")
    ap.add_argument("--linear-restart", type=int, default=None, help="stored Krylov vectors (default: the case's)")
    ap.add_argument("--mesh", type=Path, default=None, help="another grid of the case")
    ap.add_argument("--device", default=None, help="default: the case's; with several partitions, [parallel] devices")
    args = ap.parse_args(argv)
    initialize()
    try:
        case = load_case(args.case)
        st = case.solver
        if args.ilu_precision:
            st = replace(st, ilu_precision=args.ilu_precision)
        if args.linear_restart:
            st = replace(st, linear_restart=args.linear_restart)
        cfl = 2.0 * st.cfl_cap if math.isfinite(st.cfl_cap) else st.cfl_initial
        st = replace(st, max_iterations=1, linear_maxiter=2, cfl_initial=cfl, cfl_min=cfl, cfl_max=max(st.cfl_max, cfl), verbose=False)
        case = replace(case, solver=st)
        if args.device:
            case = replace(case, device=args.device)
        if args.partitions:
            case = replace(case, parallel=replace(case.parallel, partitions=args.partitions))
    except (CaseError, ValueError) as exc:
        print(f"error: {exc}")
        return 2
    with wp.ScopedMemoryTracker("memory_check", print=False):
        wp._src.context.runtime.core.wp_alloc_tracker_reset()
        mesh = read_mesh(args.mesh.resolve() if args.mesh else case.mesh.file, fix=case.mesh.fix, device=case.device)
        if case.mesh.reorder == "rcm":
            mesh = renumber_nodes(mesh, rcm_order(mesh))
        parts = case.parallel.partitions
        disc = (build_distributed_discretization if parts > 1 else build_discretization)(case, mesh)
        used = [wp.get_device(d) for d in (disc.layout.devices if parts > 1 else [disc.device])]
        devices = [d for k, d in enumerate(used) if d not in used[:k]]
        U = disc.freestream_state()
        columns = [_peaks(devices)]
        for jfnk in (False, True):
            solve_ptc(disc, U, replace(st, jfnk=jfnk, jfnk_below=math.inf))
            columns.append(_peaks(devices))
    print(f"\n{Path(rans_warp.__file__).parent}\n{args.case}: {mesh.n_nodes} nodes, {parts} partition(s), {st.preconditioner} factors in "
          f"{getattr(st, 'ilu_precision', 'double')} precision, {st.linear_restart} stored Krylov vectors\n")
    print("| device | partitions | set-up | assembled | JFNK | card |\n|" + " --- |" * 6)
    for k, d in enumerate(devices):
        n = used.count(d)
        card = f"{(d.total_memory - d.free_memory) / 1e9:.2f} of {d.total_memory / 1e9:.1f}" if d.is_cuda else "-"
        print(f"| {d.alias}{' (' + d.name + ')' if d.is_cuda else ''} | {n} | "
              + " | ".join(f"{c[k] / 1e9:.6f}" for c in columns) + f" | {card} |")
    total = f", all GPUs together: {sum(columns[-1]) / 1e9:.2f} GB" if len(devices) > 1 else ""
    print(f"\nlargest peak: {max(columns[-1]) / 1e9:.3f} GB{total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
