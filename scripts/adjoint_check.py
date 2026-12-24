"""Exit gate of milestone M12: adjoint gradients against converged runs at nearby flow conditions.

Starts from a finished run, removes what is left of its residual with Newton steps without the time
term, and computes the gradients of the coefficients in ``[adjoint]``. Then, for every parameter and step h, it
converges the flow at ``D + h`` and ``D - h`` the same way and prints

* the central difference ``(C(D + h) - C(D - h)) / 2h`` and its difference from the gradient;
* the Taylor remainder ``|C(D + h) - C(D) - h dC/dD|``. It falls with ``h**2`` if the gradient is right.

A derivative that is zero by symmetry has no relative difference ("-"): there the change of the coefficient over the
step must be below 1e-12 in both. The run's files are only read. Newton's method needs the exact Jacobian (no reconstructed viscous flux, no RC) and a
state close to the solution, so keep the steps small.

Usage::

    python scripts/adjoint_check.py cases/onera_m6/turb_hexa.toml \\
        --state cases/onera_m6/output/onera_m6_turb_hexa_restart.h5 --steps alpha=0.004,0.002 mach=4e-4,2e-4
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
from rans_warp.mesh.ordering import rcm_order, renumber_nodes
from rans_warp.post.forces import force_coefficients
from rans_warp.runtime import initialize
from rans_warp.solver.adjoint import PARAMETERS, flow_partials, solve_adjoint
from rans_warp.solver.driver import build_discretization, build_distributed_discretization, load_restart
from rans_warp.solver.linearized import LinearizedSettings, LinearizedSolver


def _field(disc, values):
    """Nodal values (global numbering) as a vector of the discretization."""
    if getattr(disc, "layout", None) is not None:
        return disc.from_global(values)
    import warp as wp

    from rans_warp.types import vec6d

    return wp.array(values, dtype=vec6d, device=disc.device)


def newton(disc, U: np.ndarray, settings: LinearizedSettings, target: float, max_steps: int = 12, log=print):
    """Newton's method without the time term from a nearby state; returns the state and its residual norm."""
    w = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0 / settings.turbulence_scale])
    U, R = U.copy(), disc.residual(_field(disc, U)).numpy()
    for k in range(max_steps):
        norm = np.linalg.norm(R)
        if norm <= target:
            break
        t0 = time.perf_counter()
        x, r = LinearizedSolver(disc, _field(disc, U), settings).solve(_field(disc, -R))
        x, a = x.numpy(), 1.0
        while True:  # the residual must fall, in the norm of the linear solver
            V = U + a * x
            Rn = disc.residual(_field(disc, V)).numpy()
            if np.linalg.norm(Rn * w) < np.linalg.norm(R * w):
                break
            a *= 0.5
            if a < 1e-3:
                log(f"    step {k + 1}: no decrease from {norm:.2e}")
                return U, float(norm)
        U, R = V, Rn
        log(f"    step {k + 1}: residual {norm:.2e} -> {np.linalg.norm(R):.2e}, {r.iterations} vectors, "
            f"relaxation {a:.3g}, {time.perf_counter() - t0:.0f} s")
    return U, float(np.linalg.norm(R))


def _steps(items):
    out = {}
    for item in items:
        name, _, values = item.partition("=")
        if name not in PARAMETERS or not values:
            raise ValueError(f"--steps {item!r}: expected PARAMETER=h1,h2,... with one of {list(PARAMETERS)}")
        out[name] = [abs(float(v)) for v in values.split(",")]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("case", type=Path)
    ap.add_argument("--state", type=Path, default=None, help="restart file of a converged run (default: the case's)")
    ap.add_argument("--steps", nargs="+", default=["alpha=0.004,0.002", "mach=4e-4,2e-4"], metavar="PARAMETER=H1,H2")
    ap.add_argument("--drop", type=float, default=1e-10, help="residual of the converged states, relative to the start")
    ap.add_argument("--tol", type=float, default=1e-5, help="largest relative difference accepted (default 1e-5)")
    ap.add_argument("--partitions", type=int, default=None, help="default: the case's")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    try:
        steps = _steps(args.steps)
    except ValueError as exc:
        ap.error(str(exc))
    initialize()
    try:
        case = load_case(args.case)
        if args.device:
            case = replace(case, device=args.device)
        if args.partitions:
            case = replace(case, parallel=replace(case.parallel, partitions=args.partitions))
        mesh = read_mesh(case.mesh.file, fix=case.mesh.fix, device=case.device)
        if case.mesh.reorder == "rcm":
            mesh = renumber_nodes(mesh, rcm_order(mesh))
        distributed = case.parallel.partitions > 1
        disc = build_distributed_discretization(case, mesh) if distributed else build_discretization(case, mesh)
        X, start, _ = load_restart(args.state or case.output.restart_file, disc, case.flow.equations)
    except (CaseError, RestartError) as exc:
        print(f"error: {exc}")
        return 2
    wd = disc.wall_distance if getattr(disc, "turbulent", False) else None
    adj, target = case.adjoint, args.drop * start.initial_residual
    st = LinearizedSettings(linear_tol=1e-5, linear_restart=adj.linear_restart, linear_maxiter=adj.linear_maxiter,
                            preconditioner=adj.preconditioner, ilu_fill=adj.ilu_fill,
                            turbulence_scale=case.solver.turbulence_scale, schwarz_overlap=case.solver.schwarz_overlap)
    log = lambda s: print(s, flush=True)  # noqa: E731
    log("base state")
    U, norm = newton(disc, X.numpy(), st, target, log=log)
    ok = norm <= target
    X = _field(disc, U)
    names = list(adj.coefficients)
    C0 = force_coefficients(disc, X, case.reference).as_dict()
    dR, dC = flow_partials(case, mesh, U, list(steps), names, wd)
    lam = solve_adjoint(disc, X, names, case.reference, replace(st, linear_tol=adj.linear_tol), lambda a: log(
        f"adjoint of {a.coefficient}: {'converged' if a.linear.converged else 'NOT converged'}, "
        f"{a.linear.iterations} vectors, {a.seconds:.0f} s"))
    ok &= all(a.linear.converged for a in lam.values())
    grad = {k: {p: dC[k][p] - np.sum(a.field * dR[p]) for p in steps} for k, a in lam.items()}
    table = []
    for p, hs in steps.items():
        for h in hs:
            C = {}
            for s in (h, -h):
                log(f"{p} {s:+g}")
                c = replace(case, flow=replace(case.flow, **{p: getattr(case.flow, p) + s}))
                d = (build_distributed_discretization(c, mesh, wd) if distributed
                     else build_discretization(c, mesh, wall_distance=wd))
                V, norm = newton(d, U, st, target, log=log)
                ok &= norm <= target
                C[s] = force_coefficients(d, _field(d, V), case.reference).as_dict()
            for k in names:
                fd, g = (C[h][k] - C[-h][k]) / (2 * h), grad[k][p]
                zero = max(abs(g), abs(fd)) * h < 1e-12
                table.append((k, p, h, g, fd, 0.0 if zero else abs(g - fd) / abs(fd), abs(C[h][k] - C0[k] - h * g)))
    log("\n| coefficient | parameter | step | adjoint | converged runs | relative difference | Taylor remainder |")
    log("|" + " --- |" * 7)
    for k, p, h, g, fd, e, t in sorted(table, key=lambda r: (names.index(r[0]), r[1], -r[2])):
        log(f"| {k} | {p} | {h:g} | {g:.9g} | {fd:.9g} | {f'{e:.1e}' if e else '-'} | {t:.2e} |")
    # the smallest step of each parameter decides
    best = {(r[0], r[1]): r[5] for r in sorted(table, key=lambda r: -r[2])}
    ok &= all(e <= args.tol for e in best.values())
    log(f"\n{'passed' if ok else 'FAILED'} (tolerance {args.tol:g} at the smallest step, all states and solves converged)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
