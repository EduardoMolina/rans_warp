"""Which finite-difference step do the JFNK products of a case need?

Continues a finished run from its restart file for one PTC step, once per value of
``jfnk_epsilon`` (the relative step :math:`\\varepsilon` in
:math:`\\epsilon = \\varepsilon (1 + \\|U\\|)/\\|v\\|`), always from the same state and
CFL number, and tabulates the JFNK linear solve: Krylov vectors, the true relative
linear residual and whether the attempt was accepted.

How to read it: a GMRES that stops before ``linear_maxiter`` believes it met
``linear_tol``. A much larger true residual then means that the products are not those
of one linear operator. If larger steps cure it, round-off was the cause; if smaller
steps do, the residual is not smooth over the step. The run's files are only read.

Usage::

    python scripts/jfnk_step_check.py cases/DPW8-W1/case.toml \\
        --restart results/gpu_scaling/case_hybrid/p4/L1_Helden_restart.h5 --partitions 4 --cfl 985 --norms state,scaled
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

from rans_warp.config.case import CaseError, load_case
from rans_warp.io.mesh_io import read_mesh
from rans_warp.io.restart import RestartError
from rans_warp.mesh.ordering import rcm_order, renumber_nodes
from rans_warp.runtime import initialize
from rans_warp.solver.driver import build_discretization, build_distributed_discretization, load_restart
from rans_warp.solver.ptc import solve_ptc

EPSILONS = "1.5e-9,1.5e-8,1.5e-7,1.5e-6,1.5e-5"


def check(disc, case, restart, epsilons, cfl=None, norms=None):
    """One step per value; yields ``(norm, epsilon, PTCStep, seconds)``."""
    for norm, e in ((n, e) for n in norms or [case.solver.jfnk_norm] for e in epsilons):
        U0, start, _ = load_restart(restart, disc, case.flow.equations, cfl)
        st = replace(case.solver, jfnk=True, jfnk_below=math.inf, jfnk_epsilon=e, jfnk_norm=norm, max_iterations=1,
                     rel_tol=0.0, abs_tol=0.0, verbose=False)
        t0 = time.perf_counter()
        res = solve_ptc(disc, U0, st, restart=start)
        yield norm, e, res.history[0], time.perf_counter() - t0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("case", type=Path)
    ap.add_argument("--restart", type=Path, required=True, help="restart file of a run of this case and mesh")
    ap.add_argument("--cfl", type=float, default=None, help="CFL number of the step (default: the saved one)")
    ap.add_argument("--epsilons", default=EPSILONS, help=f"comma-separated values (default {EPSILONS})")
    ap.add_argument("--norms", default=None, help="comma-separated values of jfnk_norm (state, scaled; default: the case's)")
    ap.add_argument("--partitions", type=int, default=None, help="default: the case's")
    ap.add_argument("--mesh", type=Path, default=None, help="another grid of the case")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    try:
        epsilons = [float(e) for e in args.epsilons.split(",")]
    except ValueError:
        ap.error("--epsilons must be numbers separated by commas")
    if not all(e > 0.0 for e in epsilons):
        ap.error("--epsilons must be positive")
    norms = args.norms.split(",") if args.norms else None
    if norms and not set(norms) <= {"state", "scaled"}:
        ap.error("--norms must be state, scaled or both")
    if not args.restart.is_file():
        ap.error(f"no restart file {args.restart}")
    initialize()
    try:
        case = load_case(args.case)
        if args.device:
            case = replace(case, device=args.device)
        if args.partitions:
            case = replace(case, parallel=replace(case.parallel, partitions=args.partitions))
        mesh = read_mesh(args.mesh.resolve() if args.mesh else case.mesh.file, fix=case.mesh.fix, device=case.device)
        if case.mesh.reorder == "rcm":
            mesh = renumber_nodes(mesh, rcm_order(mesh))
        build = build_distributed_discretization if case.parallel.partitions > 1 else build_discretization
        disc = build(case, mesh)
        _, start, _ = load_restart(args.restart, disc, case.flow.equations, args.cfl)
    except (CaseError, RestartError) as exc:
        print(f"error: {exc}")
        return 2
    print(f"{args.restart}: step {start.iteration}, CFL {start.cfl:.4g}, linear_tol {case.solver.linear_tol:g}, "
          f"linear_maxiter {case.solver.linear_maxiter}\n")
    print("| jfnk_norm | jfnk_epsilon | vectors | true linear residual | JFNK attempt | step taken with | relaxation | seconds |")
    print("|" + " --- |" * 8)
    for norm, e, h, seconds in check(disc, case, args.restart, epsilons, args.cfl, norms):
        a = h.attempts[0]
        taken = h.operator if h.attempts[-1].accepted else "none (rejected)"
        print(f"| {norm} | {e:.2g} | {a.linear.iterations} | {a.linear_relative:.2e} | {a.reason or 'accepted'} | {taken} | "
              f"{h.relaxation:.3f} | {seconds:.0f} |", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
