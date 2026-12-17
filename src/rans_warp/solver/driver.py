"""Run a case: read the mesh, build the discretization, solve, write the output."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rans_warp.config.case import CaseConfig
from rans_warp.discretization.euler import BCKind, EulerDiscretization
from rans_warp.discretization.navier_stokes import NavierStokesDiscretization
from rans_warp.discretization.rans import RANSDiscretization
from rans_warp.io.mesh_io import read_mesh
from rans_warp.io.pyvista_io import write_boundary, write_volume
from rans_warp.mesh.mesh import UnstructuredMesh
from rans_warp.mesh.ordering import rcm_order, renumber_nodes
from rans_warp.post.fields import flow_fields
from rans_warp.post.forces import ForceCoefficients, force_coefficients
from rans_warp.runtime import initialize
from rans_warp.solver.ptc import PTCResult, solve_ptc

__all__ = ["RunResult", "build_discretization", "run_case", "write_history"]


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
        (.csv) and ``summary`` (.json).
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


def write_history(path: str | Path, result: PTCResult) -> Path:
    """Write the convergence history as CSV.

    Parameters
    ----------
    path : str or pathlib.Path
        Output file.
    result : PTCResult
        Solver result.

    Returns
    -------
    pathlib.Path
        The written file.
    """
    path = Path(path)
    keys = list(dict.fromkeys(k for h in result.history for k in h.extra))
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["iteration", "residual", "cfl", "relaxation", "linear_iterations", "linear_residual", "seconds",
                    "operator", "limit", "rejections", *keys])
        w.writerow([0, f"{result.initial_residual:.6e}", "", "", "", "", "", "", "", ""] + [""] * len(keys))
        for h in result.history:
            w.writerow([h.iteration, f"{h.residual:.6e}", f"{h.cfl:.4e}", f"{h.relaxation:.4f}",
                        h.linear.iterations, f"{h.linear.residual:.4e}", f"{h.seconds:.3f}",
                        h.operator, f"{h.limit:.4g}", h.rejections]
                       + [f"{h.extra[k]:.8e}" if k in h.extra else "" for k in keys])
    return path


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

    result = solve_ptc(disc, disc.freestream_state(), solver, callback=monitor)

    out = case.output.directory
    out.mkdir(parents=True, exist_ok=True)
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
    files["history"] = write_history(out / f"{case.output.name}_history.csv", result)
    seconds = time.perf_counter() - t0
    summary = {
        "converged": bool(result.converged), "steps": len(result.history),
        "initial_residual": result.initial_residual, "residual": result.residual, "seconds": seconds,
        "nodes": mesh.n_nodes, "equations": case.flow.equations,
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
