"""Run a case: read the mesh, build the discretization, solve, write the output."""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from pathlib import Path

from rans_warp.config.case import CaseConfig
import numpy as np

from rans_warp.discretization.euler import BCKind, EulerDiscretization
from rans_warp.discretization.navier_stokes import NavierStokesDiscretization
from rans_warp.io.mesh_io import read_mesh
from rans_warp.io.pyvista_io import write_boundary, write_volume
from rans_warp.mesh.mesh import UnstructuredMesh
from rans_warp.post.fields import flow_fields
from rans_warp.runtime import initialize
from rans_warp.solver.ptc import PTCResult, solve_ptc

__all__ = ["RunResult", "run_case", "write_history"]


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
        Written files: ``volume`` (.vtu), ``walls`` (.vtp, if any) and ``history`` (.csv).
    seconds : float
        Total wall time.
    """

    mesh: UnstructuredMesh
    discretization: EulerDiscretization
    solution: PTCResult
    files: dict[str, Path]
    seconds: float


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
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["iteration", "residual", "cfl", "relaxation", "linear_iterations", "linear_residual", "seconds"])
        w.writerow([0, f"{result.initial_residual:.6e}", "", "", "", "", ""])
        for h in result.history:
            w.writerow([h.iteration, f"{h.residual:.6e}", f"{h.cfl:.4e}", f"{h.relaxation:.4f}",
                        h.linear.iterations, f"{h.linear.residual:.4e}", f"{h.seconds:.3f}"])
    return path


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
    if verbose:
        print(mesh.summary(), flush=True)
    fs = case.flow.freestream()
    if case.flow.viscous:
        disc = NavierStokesDiscretization(
            mesh, fs, case.flow.gas(), case.boundaries, case.discretization,
            wall_temperature={k: w.temperature for k, w in case.walls.items()},
            wall_velocity={k: w.velocity for k, w in case.walls.items()}, device=case.device)
    else:
        disc = EulerDiscretization(mesh, fs, case.boundaries, case.discretization, case.device)
    if verbose:
        for name, kind in disc.bc_kinds.items():
            print(f"  {name:24s} {kind.name.lower()}")
    solver = case.solver
    if verbose and not solver.verbose:
        from dataclasses import replace

        solver = replace(solver, verbose=True)
    result = solve_ptc(disc, disc.freestream_state(), solver)

    out = case.output.directory
    out.mkdir(parents=True, exist_ok=True)
    fields = flow_fields(result.U.numpy(), fs)
    files = {"volume": write_volume(out / f"{case.output.name}.vtu", mesh, point_data=fields)}
    wall_kinds = (BCKind.SLIP_WALL, BCKind.NO_SLIP_ADIABATIC, BCKind.NO_SLIP_ISOTHERMAL)
    walls = [n for n, k in disc.bc_kinds.items() if k in wall_kinds and mesh.marker_face_counts().get(n, 0)]
    if case.flow.viscous and len(disc.wall_nodes):
        _, viscous, area = disc.wall_forces(result.U)
        q = fs.dynamic_pressure if fs.dynamic_pressure > 0 else 1.0
        cf = np.zeros((mesh.n_nodes, 3))
        cf[disc.wall_nodes] = viscous / area[:, None] / q  # viscous traction on the wall / q_inf
        fields["skin_friction"] = cf
    if walls:
        files["walls"] = write_boundary(out / f"{case.output.name}_walls.vtp", mesh, point_data=fields, markers=walls)
    files["history"] = write_history(out / f"{case.output.name}_history.csv", result)
    seconds = time.perf_counter() - t0
    if verbose:
        state = "converged" if result.converged else "NOT converged"
        print(f"{state} in {len(result.history)} steps, residual {result.residual:.3e}, {seconds:.1f} s")
        for k, v in files.items():
            print(f"  {k}: {v}")
    return RunResult(mesh, disc, result, files, seconds)
