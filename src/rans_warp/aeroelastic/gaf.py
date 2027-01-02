"""Generalized aerodynamic forces over frequency from the linearized solver (milestone M16).

For every motion :math:`\\boldsymbol\\varphi_j` of a structure, the walls oscillate as
:math:`\\operatorname{Re}(\\boldsymbol\\varphi_j e^{i\\omega t})` in a far field at rest. The mesh deforms with them
(:class:`rans_warp.mesh.motion.MeshMotion`), and the response of the flow is one linear solve (:mod:`rans_warp.solver.lfd`). The generalized
force on motion :math:`i` is the virtual work of the linearized wall forces,

.. math:: Q_{ij}(k) = \\frac{1}{q_\\infty}\\sum_a\\boldsymbol\\varphi_i(\\mathbf x_a)\\cdot\\hat{\\mathbf F}_a^{(j)},

with pressure and friction, including the change of the steady pressure forces by the rotation and stretching of the wall. The forces on
the steady shape, :math:`Q_{i0}`, are part of the output but do not enter a linear stability analysis.

One linear solve per motion and frequency gives a column of the matrix; the number of rows costs nothing.
:func:`run_gaf` is the command ``rans-warp gaf`` and :func:`run_flutter` the command ``rans-warp flutter``.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rans_warp.aeroelastic.flutter import FlutterSweep, flutter_sweep
from rans_warp.aeroelastic.structure import RigidMotion, StructuralModel, load_structure
from rans_warp.aeroelastic.transfer import Transfer
from rans_warp.config.case import CaseConfig, CaseError
from rans_warp.io.pyvista_io import write_boundary
from rans_warp.mesh.mesh import UnstructuredMesh
from rans_warp.physics.gas import GAMMA
from rans_warp.post.forces import ReferenceValues, force_markers, generalized_forces
from rans_warp.solver.lfd import HarmonicFlow, Mode, angular_frequency, open_state, solver_settings
from rans_warp.solver.shape import build_motion

__all__ = ["STEADY_TOLERANCE", "GeneralizedForces", "load_gaf", "run_flutter", "run_gaf", "structural_modes"]

#: Relative residual of the steady flow above which its linearization is not to be trusted.
STEADY_TOLERANCE = 1.0e-3


@dataclass
class GeneralizedForces:
    """Generalized aerodynamic forces at one Mach number, per unit dynamic pressure, in the units of the structure.

    Attributes
    ----------
    modes : tuple of str
        Names of the motions.
    mach : float
        Free-stream Mach number.
    length : float
        :math:`c` of the reduced frequencies :math:`k=\\omega c/(2V)`.
    reduced_frequencies : numpy.ndarray
        ``(m,)``.
    matrices : numpy.ndarray
        :math:`Q_{ij}(k)`, complex ``(m, n, n)``: force on motion ``i`` by motion ``j``.
    steady : numpy.ndarray
        Forces of the steady flow on the undeformed shape, ``(n,)``.
    converged : bool
        Whether every linear solve met its tolerance.
    seconds : float
        Time of the computation.
    steady_residual : float
        Residual of the steady flow, relative to its initial one (see :data:`STEADY_TOLERANCE`).
    gamma : float
        Ratio of specific heats of the gas.
    """

    modes: tuple[str, ...]
    mach: float
    length: float
    reduced_frequencies: np.ndarray
    matrices: np.ndarray
    steady: np.ndarray
    converged: bool = True
    seconds: float = 0.0
    steady_residual: float = 0.0
    gamma: float = GAMMA

    def save(self, path: str | Path) -> Path:
        """Write a JSON file that :func:`load_gaf` reads."""
        path = Path(path)
        path.write_text(json.dumps({
            "modes": list(self.modes), "mach": self.mach, "gamma": self.gamma, "length": self.length, "converged": bool(self.converged),
            "seconds": self.seconds, "steady_residual": self.steady_residual, "steady": self.steady.tolist(), "reduced_frequencies": self.reduced_frequencies.tolist(),
            "real": self.matrices.real.tolist(), "imag": self.matrices.imag.tolist()}, indent=1))
        return path


def load_gaf(path: str | Path) -> GeneralizedForces:
    """Read a file of :meth:`GeneralizedForces.save`.

    Parameters
    ----------
    path : str or pathlib.Path
        JSON file.

    Returns
    -------
    GeneralizedForces
        The forces.

    Raises
    ------
    ValueError
        If the file is missing or not of this kind.
    """
    try:
        d = json.loads(Path(path).read_text())
        return GeneralizedForces(tuple(d["modes"]), d["mach"], d["length"], np.array(d["reduced_frequencies"]),
                                 np.array(d["real"]) + 1j * np.array(d["imag"]), np.array(d["steady"]), d["converged"], d["seconds"],
                                 d.get("steady_residual", 0.0), d.get("gamma", GAMMA))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"cannot read generalized forces from {path}: {exc}") from exc


def structural_modes(disc, structure: StructuralModel, reference: ReferenceValues | None = None, grid_unit: float = 1.0,
                     origin=(0.0, 0.0, 0.0), transfer: str = "plate") -> tuple[list[Mode], np.ndarray]:
    """Motions of a structure as motions of the mesh.

    Parameters
    ----------
    disc : EulerDiscretization or DistributedDiscretization
        The discretization.
    structure : StructuralModel
        The structure.
    reference : ReferenceValues, optional
        Its markers are the moving walls.
    grid_unit, origin, transfer
        As in :class:`rans_warp.config.aeroelastic.AeroelasticConfig`.

    Returns
    -------
    modes : list of Mode
        Displacements of all nodes in grid units, per unit amplitude of the motions.
    nodes : numpy.ndarray
        The moving wall nodes. On a symmetry plane they stay in the plane.
    """
    motion = build_motion(disc, reference=reference)
    wall = (disc.mesh.coords[motion.nodes] - np.asarray(origin)) * grid_unit
    spline = None
    if any(not isinstance(s, RigidMotion) for s in structure.shapes):
        spline = Transfer(structure.points, wall, transfer)
    modes = []
    for name, shape in zip(structure.names, structure.shapes):
        u = shape(wall) if isinstance(shape, RigidMotion) else spline.displacement(shape)
        modes.append(Mode(name, motion.displacement(u / grid_unit)))
    return modes, motion.nodes


def _structure(case: CaseConfig) -> StructuralModel:
    if case.aeroelastic is None:
        raise CaseError("the case has no [aeroelastic] section")
    try:
        return load_structure(case.aeroelastic.structure)
    except ValueError as exc:
        raise CaseError(str(exc)) from exc


def run_gaf(case: CaseConfig, state: str | Path | None = None, mesh: UnstructuredMesh | None = None,
            verbose: bool = True) -> tuple[GeneralizedForces, dict[str, Path]]:
    """Generalized forces of ``[aeroelastic]`` about the converged state of a case, with output files.

    Parameters
    ----------
    case : CaseConfig
        The case.
    state : str or pathlib.Path, optional
        Restart file of the converged run (default: the one the case writes).
    mesh : UnstructuredMesh, optional
        Use this mesh instead of reading ``case.mesh.file``.
    verbose : bool, optional
        Print progress.

    Returns
    -------
    forces : GeneralizedForces
        The forces.
    files : dict of str to pathlib.Path
        ``<name>_gaf.json``, rewritten after every frequency, and ``<name>_modes.vtp`` with the motions of the walls.

    Raises
    ------
    CaseError
        If the case has no ``[aeroelastic]`` section or the structure does not suit it.
    rans_warp.io.restart.RestartError
        If the state file is missing or does not match the case.
    """
    t0 = time.perf_counter()
    say = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    structure, cfg = _structure(case), case.aeroelastic
    disc, X, _, drop = open_state(case, state, mesh, say)
    if drop > STEADY_TOLERANCE:
        say(f"warning: the steady flow is not converged (residual {drop:.1e} of the initial one): the forces are not reliable")
    # unit area: the coefficients are virtual work over the dynamic pressure, in grid units
    ref = ReferenceValues(area=1.0, length=case.reference.length, markers=case.reference.markers)
    try:
        modes, nodes = structural_modes(disc, structure, ref, cfg.grid_unit, cfg.origin, cfg.transfer)
    except ValueError as exc:
        raise CaseError(str(exc)) from exc
    weights = {}
    for m in modes:
        weights[m.name] = np.zeros_like(m.displacement)
        weights[m.name][nodes] = m.displacement[nodes]
    out, name = case.output.directory, case.output.name
    out.mkdir(parents=True, exist_ok=True)
    files = {"modes": write_boundary(out / f"{name}_modes.vtp", disc.mesh, point_data={f"mode_{k}": w for k, w in weights.items()},
                                     markers=force_markers(disc, ref))}
    scale = cfg.grid_unit**3  # area times displacement
    steady = generalized_forces(disc, X, weights, ref)
    flow = HarmonicFlow(disc, X, weights, ref, solver_settings(case), case.lfd.shift)
    say(f"{structure.n_modes} motions of {len(nodes)} wall nodes; linearization: {time.perf_counter() - t0:.1f} s")
    k, n = np.array(cfg.reduced_frequencies), structure.n_modes
    Q, converged, guess = np.zeros((len(k), n, n), dtype=np.complex128), True, [None] * n
    result = None
    for m, km in enumerate(k):
        s = 1j * angular_frequency(km, case.flow.mach, case.reference.length)
        for j, mode in enumerate(modes):
            r = flow.response(mode, s, guess[j])
            guess[j], converged = r.field, converged and bool(r.linear.converged)
            Q[m, :, j] = [scale * r.coefficients[i] for i in structure.names]
            say(f"k = {km:g}, {mode.name}: {'converged' if r.linear.converged else 'NOT converged'}, {r.linear.iterations} Krylov "
                f"vectors, {r.seconds:.1f} s")
        result = GeneralizedForces(structure.names, case.flow.mach, case.reference.length * cfg.grid_unit, k[:m + 1], Q[:m + 1],
                                   scale * np.array([steady[i] for i in structure.names]), converged, time.perf_counter() - t0, drop, case.flow.gamma)
        files["forces"] = result.save(out / f"{name}_gaf.json")
    for key, path in files.items():
        say(f"  {key}: {path}")
    return result, files


def run_flutter(case: CaseConfig, forces: str | Path | None = None, verbose: bool = True) -> tuple[FlutterSweep, dict[str, Path]]:
    """Flutter solution of ``[flutter]`` with the generalized forces of a finished :func:`run_gaf`.

    Parameters
    ----------
    case : CaseConfig
        The case.
    forces : str or pathlib.Path, optional
        File of the generalized forces (default: the one ``rans-warp gaf`` writes for the case).
    verbose : bool, optional
        Print the results.

    Returns
    -------
    sweep : FlutterSweep
        The roots and the critical points.
    files : dict of str to pathlib.Path
        ``<name>_flutter.json`` and ``<name>_flutter.csv`` with frequency (cycles per unit time) and damping of every root.

    Raises
    ------
    CaseError
        If a section is missing, or the forces belong to another structure, Mach number or gas.
    """
    say = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    structure, cfg = _structure(case), case.flutter
    if cfg is None:
        raise CaseError("the case has no [flutter] section")
    out, name = case.output.directory, case.output.name
    path = Path(forces) if forces is not None else out / f"{name}_gaf.json"
    try:
        gaf = load_gaf(path)
        if gaf.modes != structure.names:
            raise ValueError(f"{path} has the modes {list(gaf.modes)}, the structure {list(structure.names)}")
        if abs(gaf.mach - case.flow.mach) > 1e-12 * case.flow.mach:
            raise ValueError(f"{path} is for Mach {gaf.mach:g}, the case for {case.flow.mach:g}")
        if abs(gaf.gamma - case.flow.gamma) > 1e-12:
            raise ValueError(f"{path} is for a gas with gamma = {gaf.gamma:g}, the case has {case.flow.gamma:g}: run gaf again for this gas")
        sweep = flutter_sweep(structure, gaf.reduced_frequencies, gaf.matrices, gaf.length,
                              np.linspace(*cfg.dynamic_pressures, cfg.points), cfg.density, cfg.velocity)
    except ValueError as exc:
        raise CaseError(str(exc)) from exc
    if not gaf.converged:
        sweep.warnings.append("some linear solves of the generalized forces did not converge")
    if gaf.steady_residual > STEADY_TOLERANCE:
        sweep.warnings.append(f"the generalized forces are about a flow that is not steady (residual {gaf.steady_residual:.1e} of the "
                              "initial one)")
    out.mkdir(parents=True, exist_ok=True)
    f, g = sweep.frequencies / (2.0 * np.pi), sweep.damping
    rows = np.column_stack([sweep.dynamic_pressure, sweep.velocity, sweep.density] + [c[:, j] for j in range(len(sweep.modes)) for c in (f, g)])
    files = {"sweep": out / f"{name}_flutter.csv", "summary": out / f"{name}_flutter.json"}
    header = ["dynamic_pressure", "velocity", "density"] + [f"{q}_{m}" for m in sweep.modes for q in ("frequency", "damping")]
    np.savetxt(files["sweep"], rows, delimiter=",", header=",".join(header), comments="", fmt="%.10g")
    points = [{"kind": kind, "mode": c.mode, "dynamic_pressure": c.dynamic_pressure, "velocity": c.velocity, "density": c.density,
               "frequency": c.omega / (2.0 * np.pi), "reduced_frequency": c.reduced_frequency,
               "shape": {m: [v.real, v.imag] for m, v in zip(structure.names, np.asarray(c.shape, dtype=complex))}}
              for kind, cs in (("flutter", sweep.flutter), ("divergence", sweep.divergence)) for c in cs]
    files["summary"].write_text(json.dumps({"mach": case.flow.mach, "forces": str(path), "points": points,
                                            "warnings": sweep.warnings}, indent=1))
    for c in points:
        say(f"{c['kind']}{' of root ' + repr(c['mode']) if c['kind'] == 'flutter' else ''}: q = {c['dynamic_pressure']:.6g}, "
            f"V = {c['velocity']:.6g}, density = {c['density']:.6g}, f = {c['frequency']:.6g}, k = {c['reduced_frequency']:.4g}")
    if not points:
        say(f"stable up to q = {cfg.dynamic_pressures[1]:g}")
    for w in sweep.warnings:
        say(f"warning: {w}")
    for key, p in files.items():
        say(f"  {key}: {p}")
    return sweep, files
