"""``rans-warp adapt``: the loop solve, metric from the Mach number, remesh, interpolate.

The first mesh is the one of the case, the others have the sizes of ``[adaptation] cells``. The flow starts from the free
stream on the first mesh and from the interpolated solution on the others; a run that does not converge is repeated from the
same start with a tenth of the CFL number (``retries``). Files, in the output directory of the case:

* ``cycle_00``, ``cycle_01``, ...: one directory per mesh with the mesh (``<name>.lb8.ugrid``), the files of
  :func:`rans_warp.solver.driver.run_case` and, from the second on, the interpolated state (``<name>_start.npz``);
* ``<name>_adaptation.csv``: one line per mesh with its size, the convergence and the forces;
* ``<name>_adaptation.json``: the same and the settings, from which ``--resume`` continues.

A cycle enters the ``.json`` file when its run is finished, and a new mesh when its files are complete. An interrupted loop
continues with the run it was in, from its start. Values pass from one cycle to the next through the files, so an interrupted
loop and an uninterrupted one do the same.

A loop can also start from the last mesh and solution of another one, for example at the next angle of attack
(``--start``): both are copied to its ``cycle_00``. The mesh of the case then only gives the markers and, without ``surface``,
the geometry.
"""

from __future__ import annotations

import csv
import json
import os
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from rans_warp.adaptation.remesher import AdaptationError, TucanosRemesher, mach_number, make_remesher, wall_cells
from rans_warp.config.adaptation import AdaptationConfig
from rans_warp.config.case import CaseConfig
from rans_warp.discretization.euler import BCKind, EulerDiscretization
from rans_warp.discretization.navier_stokes import NavierStokesDiscretization
from rans_warp.io.mesh_io import read_mesh, write_mesh
from rans_warp.io.restart import read_restart
from rans_warp.mesh.mesh import UnstructuredMesh
from rans_warp.mesh.ordering import rcm_order, renumber_nodes
from rans_warp.physics.gas import GAMMA, conservative_to_primitive
from rans_warp.physics.variables import to_conservative
from rans_warp.solver.driver import StartState, run_case

__all__ = ["AdaptationResult", "Cycle", "forces_settled", "run_adaptation"]

#: Forces in the table and in the stopping test.
_FORCES = ("CL", "CD", "CM")


@dataclass
class Cycle:
    """One mesh of the loop and the run on it.

    Attributes
    ----------
    index : int
        Number of the cycle; 0 is the mesh of the case.
    nodes, cells : int
        Size of the mesh.
    wanted : int or None
        Cells asked for (``None`` for the first mesh).
    converged : bool
        Whether the run met the tolerance or its forces settled.
    settled : bool
        Whether the forces ended the run (``force_tol``).
    steps : int
        Nonlinear steps of the last attempt.
    attempts : int
        Runs made on this mesh.
    residual : float
        Final residual relative to the free stream on this mesh.
    CL, CD, CM : float or None
        Force coefficients (``None`` without walls).
    seconds : float
        Wall time of the runs.
    remesh_seconds : float
        Wall time of the remeshing that made the mesh (0 for the first).
    wall_nodes, wall_faces : float or None
        Largest distance of the nodes and of the face centers of the walls that are not flat from the geometry (``None`` with
        refine).
    wall_height, y_plus : float or None
        Medians of the height of the cells at the no-slip walls and of this height in wall units (``None`` without such walls).
    """

    index: int
    nodes: int
    cells: int
    wanted: int | None
    converged: bool
    settled: bool
    steps: int
    attempts: int
    residual: float
    CL: float | None
    CD: float | None
    CM: float | None
    seconds: float
    remesh_seconds: float
    wall_nodes: float | None = None
    wall_faces: float | None = None
    wall_height: float | None = None
    y_plus: float | None = None


@dataclass
class AdaptationResult:
    """Outcome of :func:`run_adaptation`.

    Attributes
    ----------
    cycles : list of Cycle
        The finished cycles, including those of an earlier run that was continued.
    finished : bool
        Whether every mesh was made and every run converged.
    directory : pathlib.Path
        Output directory.
    files : dict of str to pathlib.Path
        ``table`` (.csv) and ``state`` (.json).
    """

    cycles: list[Cycle]
    finished: bool
    directory: Path
    files: dict[str, Path] = field(default_factory=dict)


def forces_settled(result, settings: AdaptationConfig) -> bool:
    """Whether the forces of a run no longer change (``force_tol``).

    Parameters
    ----------
    result : PTCResult
        The run so far, with the forces of every step in :attr:`~rans_warp.solver.ptc.PTCStep.extra`.
    settings : AdaptationConfig
        ``force_tol``, ``force_window`` and ``force_residual``.

    Returns
    -------
    bool
        ``True`` if the residual is below ``force_residual`` times its reference and each of CL, CD and CM varied by at
        most ``force_tol`` over the last ``force_window`` steps, all of them accepted.
    """
    last = result.history[-settings.force_window:]
    if settings.force_tol is None or len(last) < settings.force_window:
        return False
    if last[-1].residual > settings.force_residual * result.initial_residual or any(s.relaxation <= 0.0 for s in last):
        return False
    if any(k not in s.extra for s in last for k in _FORCES):
        return False
    return all(max(s.extra[k] for s in last) - min(s.extra[k] for s in last) <= settings.force_tol for k in _FORCES)


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)


def _wall_markers(case: CaseConfig, mesh: UnstructuredMesh) -> tuple[list[str], list[str]]:
    """All walls of a case (symmetry planes are slip walls) and its no-slip walls."""
    viscous = case.flow.equations != "euler"
    kind = NavierStokesDiscretization if viscous else EulerDiscretization
    probe = SimpleNamespace(mesh=mesh, cgns_bc_kinds=kind.cgns_bc_kinds, viscous=viscous)
    no_slip = (BCKind.NO_SLIP_ADIABATIC, BCKind.NO_SLIP_ISOTHERMAL)
    try:
        kinds = kind._resolve_bcs(probe, case.boundaries)
        return tuple([name for name, k in kinds.items() if k in some] for some in ((BCKind.SLIP_WALL, *no_slip), no_slip))
    except ValueError as exc:
        raise AdaptationError(f"{case.mesh.file}: {exc}") from exc


def _wall_units(case: CaseConfig, markers: list[str], run) -> dict[str, float]:
    """Medians of the height of the cells at the no-slip walls and of :math:`y^+` there."""
    mesh, disc = run.mesh, run.discretization
    parts = [wall_cells(mesh, i) for i, m in enumerate(mesh.markers) if m.name in markers]
    if not sum(len(h) for _, h in parts):
        return {}
    faces, height = (np.concatenate(k) for k in zip(*parts))
    _, viscous, area = disc.wall_forces(run.solution.U)
    rho, _, p, _ = conservative_to_primitive(disc.conservative(run.solution.U)[disc.wall_nodes])
    scale = np.zeros(mesh.n_nodes)  # of a height to wall units: sqrt(rho tau) / mu
    mu = case.flow.mach / case.flow.reynolds * case.flow.gas().viscosity(GAMMA * p / rho)
    scale[disc.wall_nodes] = np.sqrt(rho * np.linalg.norm(viscous, axis=1) / area) / mu
    return {"wall_height": float(np.median(height)), "y_plus": float(np.median(height * scale[faces].mean(axis=1)))}


class _Loop:
    """Files and state of one adaptation run."""

    def __init__(self, case: CaseConfig, verbose: bool):
        self.case, self.settings, self.verbose = case, case.adaptation, verbose
        self.directory, self.name = case.output.directory, case.output.name
        self.table = self.directory / f"{self.name}_adaptation.csv"
        self.state = self.directory / f"{self.name}_adaptation.json"
        self.cycles: list[Cycle] = []
        self.ready: dict | None = None  # {"index", "remesh_seconds"}: mesh written, run not finished
        self.start: str | None = None  # state file of the loop whose last mesh and solution are the first here
        self.first = self._ordered(read_mesh(case.mesh.file, fix=case.mesh.fix, device=case.device))[0]
        walls, self.no_slip = _wall_markers(case, self.first)
        self.remesh = make_remesher(self.first, self.settings, walls, self.no_slip)
        for text in getattr(self.remesh, "warnings", ()):
            print(f"warning: {text}", flush=True)

    def _ordered(self, mesh: UnstructuredMesh, values: np.ndarray | None = None):
        if self.case.mesh.reorder != "rcm":
            return mesh, values
        order = rcm_order(mesh)
        return renumber_nodes(mesh, order), None if values is None else values[order]

    def folder(self, index: int) -> Path:
        return self.directory / f"cycle_{index:02d}"

    def grid(self, index: int) -> Path:
        return self.folder(index) / f"{self.name}.lb8.ugrid"

    # -- progress on disk -----------------------------------------------------
    def _flow(self) -> dict:
        return json.loads(json.dumps(asdict(self.case.flow)))  # as it reads back

    def save(self) -> None:
        rows = [asdict(c) for c in self.cycles]
        _write_json(self.state, {"case": str(self.case.mesh.file), "flow": self._flow(),
                                 "start": self.start, "cells": list(self.settings.cells), "ready": self.ready, "cycles": rows})
        with open(self.table, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(Cycle.__dataclass_fields__))
            w.writeheader()
            w.writerows(rows)

    def resume(self) -> None:
        """Read the progress of an earlier run and check that it belongs to this case."""
        if not self.state.is_file():
            raise AdaptationError(f"nothing to resume: {self.state} not found")
        data = json.loads(self.state.read_text())
        if data["flow"] != self._flow() or data["case"] != str(self.case.mesh.file):
            raise AdaptationError(f"{self.state} belongs to another mesh or flow condition")
        self.cycles, self.ready, self.start = [Cycle(**c) for c in data["cycles"]], data["ready"], data.get("start")
        done = len(self.cycles) + (self.ready is not None) - 1
        if list(self.settings.cells[:done]) != data["cells"][:done]:
            raise AdaptationError(f"[adaptation] cells differ from those of the {done} meshes already made: "
                                  f"{data['cells'][:done]}")

    def start_mesh(self) -> tuple[UnstructuredMesh, np.ndarray]:
        """Last mesh and conservative state of the loop to start from."""
        path = Path(self.start)
        if not path.is_file() or not path.name.endswith("_adaptation.json"):
            raise AdaptationError(f"cannot start from {path}: not the <name>_adaptation.json of a loop")
        if path.parent.resolve() == self.directory.resolve():
            raise AdaptationError(f"{path} is in the output directory of this case, whose files would be overwritten")
        cycles, name = json.loads(path.read_text())["cycles"], path.name.removesuffix("_adaptation.json")
        if not cycles:
            raise AdaptationError(f"cannot start from {path}: the loop has no finished mesh")
        folder = path.parent / f"cycle_{cycles[-1]['index']:02d}"
        mesh, data = read_mesh(folder / f"{name}.lb8.ugrid", fix=False), read_restart(folder / f"{name}_restart.h5")
        data.check_mesh(mesh.coords)
        if {m.name for m in mesh.markers} != {m.name for m in self.first.markers}:
            raise AdaptationError(f"the markers of {folder / name}.lb8.ugrid are not those of {self.case.mesh.file}")
        return mesh, to_conservative(data.state, data.variables)

    # -- the steps of a cycle -------------------------------------------------
    def make_mesh(self, index: int) -> None:
        """Write the mesh of a cycle and the state its run starts from."""
        t0 = time.perf_counter()
        folder = self.folder(index)
        folder.mkdir(parents=True, exist_ok=True)
        if index == 0 and self.start is None:
            write_mesh(self.grid(0), self.first)
        elif index == 0:
            mesh, U = self.start_mesh()
            write_mesh(self.grid(0), mesh)
            np.savez(folder / f"{self.name}_start.npz", conservative=U)
        else:
            old = read_mesh(self.grid(index - 1), fix=False)
            data = read_restart(self.folder(index - 1) / f"{self.name}_restart.h5")
            data.check_mesh(old.coords)
            U = to_conservative(data.state, data.variables)
            wanted = self.settings.cells[index - 1]
            if self.verbose:
                print(f"\nremeshing with {self.settings.remesher} to about {wanted} cells", flush=True)
            mesh, U = self._ordered(*self.remesh(old, U, mach_number(U), wanted))
            low = getattr(self.remesh, "spacing", None)
            if self.verbose and low and low > self.settings.wall_spacing:
                print(f"wall_spacing raised to {low:.2g}, which half of the cells allow", flush=True)
            write_mesh(self.grid(index), mesh)
            np.savez(folder / f"{self.name}_start.npz", conservative=U)
        self.ready = {"index": index, "remesh_seconds": time.perf_counter() - t0 if index else 0.0}
        self.save()

    def run(self, index: int) -> Cycle:
        """Converge the flow on the mesh of a cycle."""
        s, case, folder = self.settings, self.case, self.folder(index)
        mesh = read_mesh(self.grid(index), fix=False)
        output = replace(case.output, directory=folder, force_interval=case.output.force_interval if s.force_tol is None else 1)
        U = None
        if index or self.start is not None:
            with np.load(folder / f"{self.name}_start.npz") as f:
                U = f["conservative"]
        t0 = time.perf_counter()
        for attempt in range(s.retries + 1):
            factor = 0.1**attempt
            solver, start = case.solver, None
            if U is not None:
                start = StartState(U, s.restart_cfl * factor)
            elif attempt:
                solver = replace(solver, cfl_initial=solver.cfl_initial * factor)
            if self.verbose:
                print(f"\n=== cycle {index}, attempt {attempt + 1}: {mesh.n_nodes} nodes ===", flush=True)
            r = run_case(replace(case, solver=solver, output=output, restart=None if index or attempt else case.restart),
                         mesh, self.verbose, start, stop=lambda res: forces_settled(res, s))
            sol = r.solution
            if sol.converged or sol.stopped:
                break
        forces = r.forces.as_dict() if r.forces else {}
        return Cycle(index, mesh.n_nodes, mesh.n_cells, self.settings.cells[index - 1] if index else None,
                     bool(sol.converged or sol.stopped), bool(sol.stopped), len(sol.history), attempt + 1,
                     float(sol.residual / sol.initial_residual), *(forces.get(k) for k in _FORCES),
                     time.perf_counter() - t0, self.ready["remesh_seconds"],
                     *(self.remesh.distance(mesh) if isinstance(self.remesh, TucanosRemesher) else (None, None)),
                     **_wall_units(case, self.no_slip, r))

    def print_table(self) -> None:
        print(f"\n{'cycle':>5} {'nodes':>9} {'cells':>10} {'steps':>5} {'residual':>9} {'CL':>10} {'CD':>10} {'CM':>10} "
              f"{'to wall':>8} {'y+':>7} {'run s':>8} {'mesh s':>7}")
        for c in self.cycles:
            f = " ".join(f"{'-' if v is None else format(v, '.6f'):>10}" for v in (c.CL, c.CD, c.CM))
            note = "  forces settled" if c.settled else "" if c.converged else "  NOT converged"
            off = "-" if c.wall_faces is None else f"{c.wall_faces:.1e}"
            y = "-" if c.y_plus is None else f"{c.y_plus:.3g}"
            print(f"{c.index:5d} {c.nodes:9d} {c.cells:10d} {c.steps:5d} {c.residual:9.1e} {f} {off:>8} {y:>7} {c.seconds:8.1f} "
                  f"{c.remesh_seconds:7.1f}{note}", flush=True)


def run_adaptation(case: CaseConfig, resume: bool = False, verbose: bool = True, start: str | Path | None = None) -> AdaptationResult:
    """Run the adaptation loop of a case.

    Parameters
    ----------
    case : CaseConfig
        The configuration, with an ``[adaptation]`` section.
    resume : bool, optional
        Continue the loop whose files are in the output directory: with the cycle it was in, or with further sizes added to
        the end of ``cells``. Settings of the solver may differ.
    verbose : bool, optional
        Print progress.
    start : str or pathlib.Path, optional
        The ``<name>_adaptation.json`` of another loop, in another directory. Its last mesh and solution are the first here,
        in place of the mesh of the case and the free stream.

    Returns
    -------
    AdaptationResult
        The cycles and the files. The loop ends early, with ``finished = False``, at a run that does not converge
        (unless ``require_convergence = false``).

    Raises
    ------
    AdaptationError
        Without an ``[adaptation]`` section, for a mesh with other cells than tetrahedra, if the remesher is missing or fails,
        or if there is nothing to resume or to start from, or it belongs to another case.
    """
    if case.adaptation is None:
        raise AdaptationError("the case has no [adaptation] section")
    if resume and start is not None:
        raise AdaptationError("a loop is resumed or started from another one, not both")
    loop = _Loop(case, verbose)
    loop.directory.mkdir(parents=True, exist_ok=True)
    if resume:
        loop.resume()
    elif start is not None:
        loop.start = str(Path(start).resolve())
    n, stuck = len(case.adaptation.cells) + 1, False
    while len(loop.cycles) < n and not stuck:
        index = len(loop.cycles)
        if loop.ready is None:
            loop.make_mesh(index)
        cycle = loop.run(index)
        stuck = not cycle.converged and case.adaptation.require_convergence
        if not stuck:  # otherwise --resume repeats this run, e.g. with other solver settings
            loop.cycles.append(cycle)
            loop.ready = None
        loop.save()
        if verbose:
            loop.print_table()
            if stuck:
                print(f"cycle {index} did not converge (residual {cycle.residual:.1e} of the free stream after {cycle.steps} "
                      "steps); change [solver] and continue with --resume, or set require_convergence = false", flush=True)
    return AdaptationResult(loop.cycles, len(loop.cycles) == n and all(c.converged for c in loop.cycles), loop.directory,
                            {"table": loop.table, "state": loop.state})
