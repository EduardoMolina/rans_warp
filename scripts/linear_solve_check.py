"""Exit gate of milestone M11: J x = b and J^T y = c without the time term, on a case's converged state.

Linearizes a finished run about its restart file and solves both systems for
physical right-hand sides:

* forward: ``b = -dR/dalpha`` (central difference of the residual at the fixed
  state), so that ``x = dU/dalpha``, the response of the flow to the angle of attack;
* transposed: ``c = dC/dU``, the derivative of a force coefficient (``--coefficient``,
  by default the pressure part of the lift), so that ``y`` is minus its adjoint field.

Both give the slope of the coefficient at fixed force directions, ``c.x = b.y``. Their
difference shows what the linear tolerance means for a sensitivity. The run's files
are only read.

Usage::

    python scripts/linear_solve_check.py cases/onera_m6/turb_hexa.toml \\
        --restart cases/onera_m6/output/onera_m6_turb_hexa_restart.h5 --fill 0,1,2
    python scripts/linear_solve_check.py cases/onera_m6/case.toml --device cuda:0 \\
        --restart cases/onera_m6/output/onera_m6_restart.h5 --fill 0,1,2 --ordering mesh,multicolor
    python scripts/linear_solve_check.py cases/DPW8-W1/case.toml --restart w1_L1_restart.h5 --partitions 4
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from rans_warp.config.case import CaseError, load_case
from rans_warp.io.mesh_io import read_mesh
from rans_warp.io.restart import RestartError
from rans_warp.linalg.precond import ORDERINGS
from rans_warp.mesh.ordering import rcm_order, renumber_nodes
from rans_warp.post.forces import COEFFICIENTS, force_derivatives
from rans_warp.runtime import initialize
from rans_warp.solver.driver import build_discretization, build_distributed_discretization, load_restart
from rans_warp.solver.linearized import LinearizedSettings, LinearizedSolver


def _field(disc, values):
    """Nodal values (global numbering) as a vector of the discretization."""
    if getattr(disc, "layout", None) is not None:
        return disc.from_global(values)
    import warp as wp

    from rans_warp.types import vec6d

    return wp.array(values, dtype=vec6d, device=disc.device)


def alpha_rhs(build, case, mesh, U: np.ndarray, step: float = 1e-3) -> np.ndarray:
    """``-dR/dalpha`` per degree at the fixed state ``U`` (solver variables, global numbering)."""
    R = []
    for s in (step, -step):
        d = build(replace(case, flow=replace(case.flow, alpha=case.flow.alpha + s)), mesh)
        R.append(d.residual(_field(d, U)).numpy())
    return -(R[0] - R[1]) / (2.0 * step)


def lift_rhs(disc, case, U: np.ndarray, name: str = "CL_pressure") -> np.ndarray:
    """``dC/dU`` of a force coefficient at fixed directions (solver variables, global numbering)."""
    return force_derivatives(disc, _field(disc, U), case.reference, coefficients=[name])[name]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("case", type=Path)
    ap.add_argument("--restart", type=Path, required=True, help="restart file of a converged run of this case and mesh")
    ap.add_argument("--fill", default="1", help="comma-separated levels of fill of ILU(k) (default 1)")
    ap.add_argument("--ordering", default="mesh", help=f"comma-separated orders of elimination, of {ORDERINGS} (default mesh)")
    ap.add_argument("--ilu-precision", default="double", choices=("double", "single"),
                    help="precision of the stored factors (default double)")
    ap.add_argument("--coefficient", default="CL_pressure", choices=COEFFICIENTS,
                    help="force coefficient of the transposed system (default CL_pressure)")
    ap.add_argument("--tol", type=float, default=1e-8)
    ap.add_argument("--krylov", type=int, default=200, help="Krylov vectors before a restart (default 200)")
    ap.add_argument("--maxiter", type=int, default=1000)
    ap.add_argument("--partitions", type=int, default=None, help="default: the case's")
    ap.add_argument("--schwarz-overlap", type=int, default=None, help="default: the case's")
    ap.add_argument("--mesh", type=Path, default=None, help="another grid of the case")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    try:
        fills = [int(k) for k in args.fill.split(",")]
    except ValueError:
        ap.error("--fill must be integers separated by commas")
    orderings = args.ordering.split(",")
    if not set(orderings) <= set(ORDERINGS):
        ap.error(f"--ordering must be of {ORDERINGS}")
    if not args.restart.is_file():
        ap.error(f"no restart file {args.restart}")
    initialize()
    try:
        case = load_case(args.case)
        if args.device:
            case = replace(case, device=args.device)
        if args.partitions:
            case = replace(case, parallel=replace(case.parallel, partitions=args.partitions))
        if args.schwarz_overlap is not None:
            case = replace(case, solver=replace(case.solver, schwarz_overlap=args.schwarz_overlap))
        mesh = read_mesh(args.mesh.resolve() if args.mesh else case.mesh.file, fix=case.mesh.fix, device=case.device)
        if case.mesh.reorder == "rcm":
            mesh = renumber_nodes(mesh, rcm_order(mesh))
        build = build_distributed_discretization if case.parallel.partitions > 1 else build_discretization
        disc = build(case, mesh)
        X, start, _ = load_restart(args.restart, disc, case.flow.equations)
    except (CaseError, RestartError) as exc:
        print(f"error: {exc}")
        return 2
    U = X.numpy()
    b, c = alpha_rhs(build, case, mesh, U), lift_rhs(disc, case, U, args.coefficient)
    C = case.solver.turbulence_scale
    devices = ", ".join(dict.fromkeys(str(d) for d in (disc.layout.devices if case.parallel.partitions > 1 else [disc.device])))
    print(f"{args.restart}: step {start.iteration}, {mesh.n_nodes} nodes, {case.parallel.partitions} partition(s) on {devices}, "
          f"|R| = {np.linalg.norm(disc.residual(X).numpy()):.2e}\n")
    print(f"| fill | system | converged | vectors | residual | seconds | set-up (s) | d{args.coefficient}/dalpha per degree | order |")
    print("|" + " --- |" * 9)
    ok = True
    for k, ordering in ((k, o) for k in fills for o in orderings):
        st = LinearizedSettings(linear_tol=args.tol, linear_restart=args.krylov, linear_maxiter=args.maxiter, ilu_fill=k,
                                ilu_ordering=ordering, ilu_precision=args.ilu_precision, turbulence_scale=C,
                                schwarz_overlap=case.solver.schwarz_overlap)
        s = LinearizedSolver(disc, X, st)
        slopes = []
        for name, rhs, other, solve in (("J x = b", b, c, s.solve), ("J^T y = c", c, b, s.solve_transpose)):
            f = _field(disc, rhs)
            t0 = time.perf_counter()
            s.prepare(transposed=solve == s.solve_transpose)
            t1 = time.perf_counter()
            x, r = solve(f)
            t2 = time.perf_counter()
            slopes.append(float(np.sum(other * x.numpy())))
            ok &= r.converged
            print(f"| {k} | {name} | {'yes' if r.converged else 'NO'} | {r.iterations} | "
                  f"{r.residual * args.tol / r.target:.1e} | {t2 - t1:.1f} | {t1 - t0:.1f} | {slopes[-1]:.10g} | {ordering} |", flush=True)
        print(f"\nfill {k}, {ordering}: relative difference of the two slopes {abs(slopes[0] - slopes[1]) / abs(slopes[0]):.1e}\n", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
