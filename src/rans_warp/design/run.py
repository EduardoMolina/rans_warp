"""Shape optimization of a case file: the ``rans-warp design`` command."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rans_warp.config.case import CaseConfig, CaseError
from rans_warp.design.problem import DesignPoint, DesignProblem
from rans_warp.design.sqp import SQPIteration, SQPResult, SQPSettings, minimize_sqp
from rans_warp.io.mesh_io import read_mesh, write_mesh
from rans_warp.io.pyvista_io import write_boundary, write_volume
from rans_warp.io.restart import RestartData, write_restart
from rans_warp.mesh.mesh import UnstructuredMesh
from rans_warp.mesh.ordering import rcm_order, renumber_nodes
from rans_warp.post.forces import force_markers
from rans_warp.runtime import initialize
from rans_warp.solver.driver import build_discretization, build_distributed_discretization, load_restart, solution_fields
from rans_warp.solver.newton import nodal_vector

__all__ = ["DesignRun", "run_design"]


@dataclass
class DesignRun:
    """Outcome of :func:`run_design`.

    Attributes
    ----------
    problem : DesignProblem
        The problem, with the undeformed design in ``problem.baseline``.
    final : DesignPoint
        The last accepted design.
    result : SQPResult
        Result of the optimizer, scaled.
    files : dict of str to pathlib.Path
        Written files.
    """

    problem: DesignProblem
    final: DesignPoint
    result: SQPResult
    files: dict[str, Path] = field(default_factory=dict)


def _summary(problem: DesignProblem, point: DesignPoint) -> dict:
    alpha, shape = problem.split(point.d)
    return {
        "variables": dict(zip(problem.names, map(float, point.d))), "alpha": alpha,
        "coefficients": point.values,
        "constraints": dict(zip(problem.constraint_names, map(float, problem.constraint_values(point)))),
        "relative_residual": point.residual,
        "control_points": problem.variables.control_points(shape).tolist(),
    }


def run_design(case: CaseConfig, state: str | Path | None = None, start: str | Path | None = None,
               mesh: UnstructuredMesh | None = None, verbose: bool = True) -> DesignRun:
    """Optimize the shape of a finished run.

    Parameters
    ----------
    case : CaseConfig
        The case, with a ``[design]`` section (:mod:`rans_warp.config.design`).
    state : str or pathlib.Path, optional
        Restart file of the converged run of the undeformed shape (default: the one the case writes).
    start : str or pathlib.Path, optional
        ``<name>_design.json`` of an earlier design run with the same variables, to continue from its last design.
        Baseline values stay those of the undeformed shape.
    mesh : UnstructuredMesh, optional
        Use this mesh instead of reading ``case.mesh.file``.
    verbose : bool, optional
        Print progress.

    Returns
    -------
    DesignRun
        The final design. Files, updated after every accepted design: ``<name>_design.json`` (variables, coefficients,
        constraints, control points) and ``<name>_design_history.csv``; at the end ``<name>_design.cgns`` (mesh),
        ``<name>_design_restart.h5``, ``<name>_design.vtu`` and ``<name>_design_walls.vtp`` (flow, with the displacement of the
        nodes as ``displacement``).

    Raises
    ------
    CaseError
        If the case has no ``[design]`` section or the section does not fit the mesh.
    rans_warp.io.restart.RestartError
        If the state file is missing or does not match the case.
    """
    if case.design is None:
        raise CaseError("the case has no [design] section")
    t0 = time.perf_counter()
    initialize()
    say = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    cfg = case.design
    if mesh is None:
        mesh = read_mesh(case.mesh.file, fix=case.mesh.fix, device=case.device)
        if case.mesh.reorder == "rcm":
            mesh = renumber_nodes(mesh, rcm_order(mesh))
    build = build_distributed_discretization if case.parallel.partitions > 1 else build_discretization
    disc = build(case, mesh)
    X, first, _ = load_restart(Path(state) if state is not None else case.output.restart_file, disc, case.flow.equations)
    U = X.numpy()
    del disc, X
    try:
        problem = DesignProblem(case, mesh, U, first.initial_residual, say)
    except ValueError as exc:
        raise CaseError(f"[design]: {exc}") from exc
    s0 = problem.scaled_start
    if start is not None:
        try:
            old = json.loads(Path(start).read_text())["design"]["variables"]
        except (OSError, ValueError, KeyError) as exc:
            raise CaseError(f"{start}: not a design file ({exc})") from exc
        if list(old) != problem.names:
            raise CaseError(f"{start} has other design variables than this case")
        s0 = np.array([old[k] for k in problem.names]) / problem.scale
        problem.scaled_values(s0)

    out, name = case.output.directory, f"{case.output.name}_design"
    out.mkdir(parents=True, exist_ok=True)
    files = {"summary": out / f"{name}.json", "history": out / f"{name}_history.csv"}
    base = problem.baseline
    say(f"{len(problem.names)} variables on {', '.join(problem.motion.moving)} ({len(problem.motion.nodes)} nodes), "
        f"{len(problem.constraint_names)} constraints, optimizer {cfg.optimizer}")
    shown = list(dict.fromkeys([cfg.objective, "CL", "CD", "CM"]))
    rows, best = [], [base]

    def write_summary(message="running", converged=False):
        files["summary"].write_text(json.dumps({
            "converged": converged, "message": message, "objective": cfg.objective,
            "flow_solutions": problem.flow_solutions, "adjoint_solutions": problem.adjoint_solutions,
            "seconds": time.perf_counter() - t0,
            "baseline": _summary(problem, base), "design": _summary(problem, best[0]),
            "constraint_limits": {k: [None if not np.isfinite(v) else float(v) for v in lim]
                                  for k, lim in zip(problem.constraint_names, problem.constraint_limits)},
        }, indent=2))

    def report(it: SQPIteration):
        d = it.s * problem.scale
        point = None if it.message else problem.flow(d)  # known already
        values = {k: point.values[k] if point else float("nan") for k in shown}
        rows.append({"iteration": it.iteration, "accepted": int(it.accepted), **values,
                     "alpha": problem.split(d)[0], "violation": it.violation, "optimality": it.optimality,
                     "radius": it.radius, "seconds": time.perf_counter() - t0, **dict(zip(problem.names, d))})
        with open(files["history"], "w", newline="") as fh:
            w = csv.DictWriter(fh, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        say(f"design {it.iteration:3d} {'accepted' if it.accepted else 'rejected'}  "
            + "  ".join(f"{k} {v:.6f}" for k, v in values.items())
            + f"  alpha {problem.split(d)[0]:.3f}  violation {it.violation:.1e}  optimality {it.optimality:.1e}  "
              f"radius {it.radius:.2g}" + (f"\n  {it.message}" if it.message else ""))
        if it.accepted:
            best[0] = point
            write_summary()

    settings = SQPSettings(max_iterations=cfg.max_iterations, radius=cfg.trust_radius, max_radius=cfg.trust_radius,
                           optimality_tol=cfg.optimality_tol,
                           objective_tol=cfg.objective_tol, constraint_tol=cfg.constraint_tol)
    if cfg.optimizer == "ipopt":
        from rans_warp.design.ipopt import minimize_ipopt as minimize  # noqa: PLC0415
    else:
        minimize = minimize_sqp
    result = minimize(problem.scaled_values, problem.scaled_gradients, s0, problem.scaled_bounds,
                      problem.scaled_constraint_bounds, settings, report)
    final = best[0]
    write_summary(result.message, result.converged)

    disc = build(final.case, final.mesh)
    X = nodal_vector(disc, final.U)
    fields = {**solution_fields(final.case, disc, X), "displacement": final.mesh.coords - mesh.coords}
    files["mesh"] = write_mesh(out / f"{name}.cgns", final.mesh)
    files["restart"] = write_restart(out / f"{name}_restart.h5", RestartData(
        state=final.U, variables=disc.variables, coords=np.asarray(final.mesh.coords), iteration=0,
        cfl=cfg.restart_cfl, initial_residual=problem.initial_residual,
        residual=final.residual * problem.initial_residual, equations=case.flow.equations, history="", gamma=disc.freestream.gamma))
    files["volume"] = write_volume(out / f"{name}.vtu", final.mesh, point_data=fields)
    files["walls"] = write_boundary(out / f"{name}_walls.vtp", final.mesh, point_data=fields,
                                    markers=force_markers(disc, case.reference))
    say(f"\n{'converged' if result.converged else 'NOT converged'}: {result.message}; {problem.flow_solutions} flow solutions, "
        f"{problem.adjoint_solutions} adjoints, {time.perf_counter() - t0:.0f} s\n")
    say("| quantity | start | design | change |\n| --- | --- | --- | --- |")
    for k in shown:
        a, b = base.values[k], final.values[k]
        say(f"| {k} | {a:.6g} | {b:.6g} | {f'{100 * (b - a) / abs(a):+.2f} %' if abs(a) > 1e-9 else '-'} |")
    say(f"| alpha | {problem.split(base.d)[0]:.4g} | {problem.split(final.d)[0]:.4g} | |")
    for k, v, (lo, hi) in zip(problem.constraint_names, problem.constraint_values(final), problem.constraint_limits):
        if k not in shown:
            say(f"| {k} | {1.0 if k not in final.values else base.values[k]:.6g} | {v:.6g} | limits {lo:g}, {hi:g} |")
    say("")
    for k, v in files.items():
        say(f"  {k}: {v}")
    return DesignRun(problem, final, result, files)
