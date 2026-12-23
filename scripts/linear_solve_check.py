"""Exit gate of milestone M11: J x = b and J^T y = c without the time term, on a case's converged state.

Linearizes a finished run about its restart file and solves both systems for
physical right-hand sides:

* forward: ``b = -dR/dalpha`` (central difference of the residual at the fixed
  state), so that ``x = dU/dalpha``, the response of the flow to the angle of attack;
* transposed: ``c = dCL_p/dU``, the derivative of the pressure part of the lift
  coefficient, so that ``y`` is minus its adjoint field.

Both give the pressure lift slope at fixed force directions, ``c.x = b.y``. Their
difference shows what the linear tolerance means for a sensitivity. The run's files
are only read.

Usage::

    python scripts/linear_solve_check.py cases/onera_m6/turb_hexa.toml \\
        --restart cases/onera_m6/output/onera_m6_turb_hexa_restart.h5 --fill 0,1,2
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
from rans_warp.discretization.euler import BCKind
from rans_warp.io.mesh_io import read_mesh
from rans_warp.io.restart import RestartError
from rans_warp.mesh.ordering import rcm_order, renumber_nodes
from rans_warp.physics.gas import GAMMA
from rans_warp.post.forces import pressure_nodal_forces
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


def lift_rhs(disc, case, U: np.ndarray) -> np.ndarray:
    """``dCL_p/dU``: derivative of the pressure lift coefficient at fixed directions (solver variables)."""
    mesh, fs, ref = disc.mesh, disc.freestream, case.reference
    counts = mesh.marker_face_counts()
    no_slip = (BCKind.NO_SLIP_ADIABATIC, BCKind.NO_SLIP_ISOTHERMAL)
    markers = ref.markers or [n for n, k in disc.bc_kinds.items() if k in no_slip and counts.get(n, 0)]
    markers = markers or [n for n, k in disc.bc_kinds.items() if k == BCKind.SLIP_WALL and counts.get(n, 0)]
    # the pressure force is linear in the nodal pressures: sum_a p_a N_a with N_a = int phi_a n
    N = pressure_nodal_forces(mesh, np.ones(mesh.n_nodes), 0.0, list(markers), disc.settings.degree)
    a = np.radians(fs.alpha)
    g = N @ np.array([-np.sin(a), 0.0, np.cos(a)]) / (fs.dynamic_pressure * ref.area)
    c = np.zeros_like(U)
    if disc.variables == "primitive":  # (p, u, T, nu_tilde)
        c[:, 0] = g
    else:
        u = U[:, 1:4] / U[:, :1]
        c[:, 0] = g * (GAMMA - 1.0) * 0.5 * np.sum(u * u, axis=1)
        c[:, 1:4] = -g[:, None] * (GAMMA - 1.0) * u
        c[:, 4] = g * (GAMMA - 1.0)
    return c


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("case", type=Path)
    ap.add_argument("--restart", type=Path, required=True, help="restart file of a converged run of this case and mesh")
    ap.add_argument("--fill", default="1", help="comma-separated levels of fill of ILU(k) (default 1)")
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
    b, c = alpha_rhs(build, case, mesh, U), lift_rhs(disc, case, U)
    C = case.solver.turbulence_scale
    print(f"{args.restart}: step {start.iteration}, {mesh.n_nodes} nodes, {case.parallel.partitions} partition(s), "
          f"|R| = {np.linalg.norm(disc.residual(X).numpy()):.2e}\n")
    print("| fill | system | converged | vectors | residual | seconds | set-up (s) | dCL_p/dalpha per degree |")
    print("|" + " --- |" * 8)
    ok = True
    for k in fills:
        st = LinearizedSettings(linear_tol=args.tol, linear_restart=args.krylov, linear_maxiter=args.maxiter, ilu_fill=k,
                                turbulence_scale=C, schwarz_overlap=case.solver.schwarz_overlap)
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
                  f"{r.residual * args.tol / r.target:.1e} | {t2 - t1:.1f} | {t1 - t0:.1f} | {slopes[-1]:.10g} |", flush=True)
        print(f"\nfill {k}: relative difference of the two slopes {abs(slopes[0] - slopes[1]) / abs(slopes[0]):.1e}\n", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
