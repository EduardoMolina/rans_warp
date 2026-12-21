"""Run a case: read the mesh, build the discretization, solve, write the output."""

from __future__ import annotations

import csv
import io
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import warp as wp

from rans_warp.config.case import CaseConfig
from rans_warp.discretization.euler import BCKind, EulerDiscretization
from rans_warp.discretization.navier_stokes import NavierStokesDiscretization
from rans_warp.discretization.rans import RANSDiscretization
from rans_warp.io.mesh_io import read_mesh
from rans_warp.io.pyvista_io import write_boundary, write_volume
from rans_warp.io.restart import RestartData, read_restart, write_restart
from rans_warp.mesh.mesh import UnstructuredMesh
from rans_warp.mesh.ordering import rcm_order, renumber_nodes
from rans_warp.physics.variables import to_conservative
from rans_warp.post.fields import flow_fields
from rans_warp.post.forces import ForceCoefficients, force_coefficients
from rans_warp.runtime import initialize
from rans_warp.solver.ptc import PTCRestart, PTCResult, solve_ptc
from rans_warp.types import vec6d

__all__ = ["RunResult", "build_discretization", "history_csv", "load_restart", "run_case", "write_history"]


@dataclass
class RunResult:
    """Outcome of :func:`run_case`.

    Attributes
    ----------
    mesh : UnstructuredMesh
        The mesh used.
    discretization : EulerDiscretization
        The discretization (holds the device mesh and settings);
        a :class:`~rans_warp.discretization.navier_stokes.NavierStokesDiscretization`
        for viscous runs.
    solution : PTCResult
        Solver result (final state and history).
    files : dict of str to pathlib.Path
        Written files: ``volume`` (.vtu), ``walls`` (.vtp, if any), ``history``
        (.csv), ``restart`` (.h5) and ``summary`` (.json).
    seconds : float
        Total wall time.
    forces : ForceCoefficients or None
        Force and moment coefficients on the walls (``None`` without walls).
    """

    mesh: UnstructuredMesh
    discretization: EulerDiscretization
    solution: PTCResult
    files: dict[str, Path]
    seconds: float
    forces: ForceCoefficients | None = field(default=None)


def history_csv(result: PTCResult, previous: str = "") -> str:
    """The convergence history as CSV text.

    Parameters
    ----------
    result : PTCResult
        Solver result.
    previous : str, optional
        History of the runs before a restart (CSV text, as stored in the restart
        file): its rows come first, then the steps of ``result`` (the restart state
        itself, row ``result.first_iteration``, is the last previous row). Columns
        that only one of them has are left empty in the other's rows.

    Returns
    -------
    str
        Header and one row per step, starting with the initial state.
    """
    keys = list(dict.fromkeys(k for h in result.history for k in h.extra))
    header = ["iteration", "residual", "cfl", "relaxation", "linear_iterations", "linear_residual", "seconds",
              "operator", "limit", "rejections", *keys]
    rows = []
    if not previous:
        r0 = result.initial_residual if result.start_residual is None else result.start_residual
        rows.append({"iteration": result.first_iteration, "residual": f"{r0:.6e}"})
    for h in result.history:
        rows.append({"iteration": h.iteration, "residual": f"{h.residual:.6e}", "cfl": f"{h.cfl:.4e}",
                     "relaxation": f"{h.relaxation:.4f}", "linear_iterations": h.linear.iterations,
                     "linear_residual": f"{h.linear.residual:.4e}", "seconds": f"{h.seconds:.3f}",
                     "operator": h.operator, "limit": f"{h.limit:.4g}", "rejections": h.rejections,
                     **{k: f"{v:.8e}" for k, v in h.extra.items()}})
    if previous:
        reader = csv.DictReader(io.StringIO(previous))
        old = list(reader)
        header = list(dict.fromkeys([*(reader.fieldnames or []), *header]))
        rows = old + rows
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=header, restval="", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def write_history(path: str | Path, result: PTCResult, previous: str = "") -> Path:
    """Write the convergence history as CSV.

    Parameters
    ----------
    path : str or pathlib.Path
        Output file.
    result : PTCResult
        Solver result.
    previous : str, optional
        History of the runs before a restart (see :func:`history_csv`).

    Returns
    -------
    pathlib.Path
        The written file.
    """
    path = Path(path)
    path.write_text(history_csv(result, previous))
    return path


def load_restart(path: str | Path, disc: EulerDiscretization, equations: str | None = None,
                 cfl: float | None = None) -> tuple:
    """Initial state and controller state of a run that continues from a restart file.

    Parameters
    ----------
    path : str or pathlib.Path
        Restart file (:mod:`rans_warp.io.restart`).
    disc : EulerDiscretization
        Discretization of the run (its mesh numbering and variables).
    equations : str, optional
        Governing equations of the run (checked against the file).
    cfl : float, optional
        CFL number of the first step (default: the saved one).

    Returns
    -------
    U0 : warp.array
        Initial state in the variables of ``disc`` (the saved state itself when the
        variables are the same, converted through the conservative state otherwise).
    start : PTCRestart
        Steps taken, first CFL number and reference residual.
    history : str
        Convergence history so far (CSV text).

    Raises
    ------
    rans_warp.io.restart.RestartError
        If the file does not match the mesh or the equations.
    """
    data = read_restart(path)
    data.check_mesh(disc.mesh.coords, equations)
    if data.variables == disc.variables:
        U0 = wp.array(data.state, dtype=vec6d, device=disc.device)
    else:
        U0 = disc.solver_state(to_conservative(data.state, data.variables))
    return U0, PTCRestart(data.iteration, data.cfl if cfl is None else cfl, data.initial_residual), data.history


def build_discretization(case: CaseConfig, mesh: UnstructuredMesh) -> EulerDiscretization:
    """The discretization a case selects (Euler, Navier-Stokes or RANS).

    Parameters
    ----------
    case : CaseConfig
        The configuration.
    mesh : UnstructuredMesh
        The mesh.

    Returns
    -------
    EulerDiscretization
        The discretization on the case's device.
    """
    fs = case.flow.freestream()
    if not case.flow.viscous:
        return EulerDiscretization(mesh, fs, case.boundaries, case.discretization, case.device)
    kw = dict(wall_temperature={k: w.temperature for k, w in case.walls.items()},
              wall_velocity={k: w.velocity for k, w in case.walls.items()}, device=case.device)
    if case.flow.equations == "rans":
        return RANSDiscretization(mesh, fs, case.flow.gas(), case.turbulence, case.boundaries, case.discretization,
                                  **kw)
    return NavierStokesDiscretization(mesh, fs, case.flow.gas(), case.boundaries, case.discretization, **kw)


def run_case(case: CaseConfig, mesh: UnstructuredMesh | None = None, verbose: bool = True) -> RunResult:
    """Run a steady case end to end.

    Parameters
    ----------
    case : CaseConfig
        The configuration.
    mesh : UnstructuredMesh, optional
        Use this mesh instead of reading ``case.mesh.file``.
    verbose : bool, optional
        Print progress.

    Returns
    -------
    RunResult
        Mesh, discretization, solution and output files.
    """
    t0 = time.perf_counter()
    initialize()
    if mesh is None:
        mesh = read_mesh(case.mesh.file, fix=case.mesh.fix, device=case.device)
        if case.mesh.reorder == "rcm":
            mesh = renumber_nodes(mesh, rcm_order(mesh))
    if verbose:
        print(mesh.summary(), flush=True)
    disc = build_discretization(case, mesh)
    fs = disc.freestream
    if verbose:
        if case.turbulence is not None:
            print(f"  turbulence model         {case.turbulence.name}")
        for name, kind in disc.bc_kinds.items():
            print(f"  {name:24s} {kind.name.lower()}")
    solver = case.solver
    if verbose and not solver.verbose:
        from dataclasses import replace

        solver = replace(solver, verbose=True)
    wall_kinds = (BCKind.SLIP_WALL, BCKind.NO_SLIP_ADIABATIC, BCKind.NO_SLIP_ISOTHERMAL)
    walls = [n for n, k in disc.bc_kinds.items() if k in wall_kinds and mesh.marker_face_counts().get(n, 0)]
    every = case.output.force_interval

    def monitor(it, U):
        if walls and every and it % every == 0:
            c = force_coefficients(disc, U, case.reference)
            return {"CL": c.CL, "CD": c.CD, "CM": c.CM}
        return None

    U0, start, previous = disc.freestream_state(), None, ""
    if case.restart is not None:
        U0, start, previous = load_restart(case.restart.file, disc, case.flow.equations, case.restart.cfl)
        if verbose:
            print(f"restart from {case.restart.file} (step {start.iteration}, CFL {start.cfl:.4g})", flush=True)

    out = case.output.directory
    out.mkdir(parents=True, exist_ok=True)
    restart_file = case.output.restart_file

    def save(res):
        return write_restart(restart_file, RestartData(
            state=res.U.numpy(), variables=disc.variables, coords=np.asarray(mesh.coords), iteration=res.iteration,
            cfl=res.cfl, initial_residual=res.initial_residual, residual=res.residual,
            equations=case.flow.equations, history=history_csv(res, previous)))

    interval = case.output.restart_interval

    def checkpoint(res):
        if interval and res.iteration % interval == 0:
            save(res)

    result = solve_ptc(disc, U0, solver, callback=monitor, restart=start, checkpoint=checkpoint if interval else None)
    Uc = disc.conservative(result.U)
    fields = flow_fields(Uc, fs)
    files = {"volume": None}
    if isinstance(disc, RANSDiscretization):
        fields["nut"] = Uc[:, 5] / Uc[:, 0]
        fields["eddy_viscosity"] = disc.eddy_viscosity(result.U)
        fields["wall_distance"] = np.minimum(disc.wall_distance, 1e30)
    if case.flow.viscous and len(disc.wall_nodes):
        _, viscous, area = disc.wall_forces(result.U)
        q = fs.dynamic_pressure if fs.dynamic_pressure > 0 else 1.0
        cf = np.zeros((mesh.n_nodes, 3))
        cf[disc.wall_nodes] = viscous / area[:, None] / q  # viscous traction on the wall / q_inf
        fields["skin_friction"] = cf
    files["volume"] = write_volume(out / f"{case.output.name}.vtu", mesh, point_data=fields)
    forces = None
    if walls:
        files["walls"] = write_boundary(out / f"{case.output.name}_walls.vtp", mesh, point_data=fields, markers=walls)
        forces = force_coefficients(disc, result.U, case.reference)
    files["history"] = write_history(out / f"{case.output.name}_history.csv", result, previous)
    files["restart"] = save(result)
    seconds = time.perf_counter() - t0
    summary = {
        "converged": bool(result.converged), "steps": len(result.history), "iteration": result.iteration,
        "restarted_from": str(case.restart.file) if case.restart is not None else None,
        "initial_residual": result.initial_residual, "residual": result.residual, "seconds": seconds,
        "nodes": mesh.n_nodes, "equations": case.flow.equations,
        "turbulence_model": case.turbulence.name if case.turbulence is not None else None,
        "viscous_strong_residual": bool(getattr(disc, "viscous_strong_residual", False)),
        "variables": disc.variables,
        "forces": forces.as_dict() if forces else None,
    }
    files["summary"] = out / f"{case.output.name}_summary.json"
    files["summary"].write_text(json.dumps(summary, indent=2))
    if verbose:
        state = "converged" if result.converged else "NOT converged"
        print(f"{state} in {len(result.history)} steps, residual {result.residual:.3e}, {seconds:.1f} s")
        if forces:
            print("  " + "  ".join(f"{k} {v:.6f}" for k, v in forces.as_dict().items()))
        for k, v in files.items():
            print(f"  {k}: {v}")
    return RunResult(mesh, disc, result, files, seconds, forces)
