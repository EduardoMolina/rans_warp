"""Linearized frequency domain: forced oscillations of small amplitude (milestone M15).

The unsteady equations :math:`R(X, \\dot X, \\mathbf x, \\mathbf w) = 0` of :mod:`rans_warp.discretization.unsteady` are linearized
about a steady flow. For a mesh that oscillates with the displacement
:math:`\\operatorname{Re}(\\hat{\\mathbf x}\\,e^{st})`, :math:`s = i\\omega`, the flow responds with
:math:`\\operatorname{Re}(\\hat X e^{st})`,

.. math::

   (J + sM)\\,\\hat X = -\\Big(\\frac{\\partial R}{\\partial\\mathbf x} + s\\,\\frac{\\partial R}{\\partial\\mathbf w}\\Big)\\hat{\\mathbf x},
   \\qquad
   \\hat C = \\Big(\\frac{\\partial C}{\\partial X} + s\\,\\frac{\\partial C}{\\partial\\dot X}\\Big)\\hat X
   + \\Big(\\frac{\\partial C}{\\partial\\mathbf x} + s\\,\\frac{\\partial C}{\\partial\\mathbf w}\\Big)\\hat{\\mathbf x} .

This is one complex linear solve per mode and frequency instead of a time integration over several periods. All derivatives are those of
the discrete scheme, so the result is the small-amplitude limit of the time-dependent code: at :math:`s = 0` the derivative of the steady
coefficients, and otherwise that of the periodic solution (:mod:`rans_warp.solver.bdf2`).

:class:`HarmonicFlow` holds what does not depend on the frequency; :func:`run_lfd` is the command ``rans-warp lfd``.

Conventions
-----------
* The reduced frequency is :math:`k = \\omega c/(2U_\\infty)` with :math:`c` the reference length.
* ``pitch`` is a rotation about the :math:`y` axis through the pitch center, nose up, per radian. ``plunge`` is a
  translation along :math:`+z`, per reference length.
* Lift and drag are normal and parallel to the free stream, which does not move. The moment center moves with the body.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import warp as wp

from rans_warp.config.case import CaseConfig
from rans_warp.discretization.mesh_derivatives import residual_mesh_product
from rans_warp.discretization.unsteady import mass_matrix, residual_velocity_product
from rans_warp.io.mesh_io import read_mesh
from rans_warp.io.pyvista_io import write_boundary
from rans_warp.linalg.krylov import KrylovResult
from rans_warp.mesh.mesh import UnstructuredMesh
from rans_warp.mesh.ordering import rcm_order, renumber_nodes
from rans_warp.physics.gas import GAMMA
from rans_warp.post.forces import (
    ReferenceValues, force_coefficients, force_derivatives, force_markers, force_mesh_derivatives, reaction_weights,
)
from rans_warp.runtime import initialize
from rans_warp.solver.driver import build_discretization, build_distributed_discretization, load_restart
from rans_warp.solver.frequency import FrequencySolver
from rans_warp.solver.linearized import LinearizedSettings
from rans_warp.solver.newton import residual_norm
from rans_warp.solver.shape import build_motion
from rans_warp.types import mat66d, vec6d

__all__ = ["HarmonicFlow", "HarmonicResponse", "LFDRun", "Mode", "angular_frequency", "mesh_mode", "open_state",
           "pressure_perturbation", "rigid_mode", "run_lfd", "solver_settings"]


@dataclass(frozen=True)
class Mode:
    """A motion of the mesh.

    Attributes
    ----------
    name : str
        Name in the output.
    displacement : numpy.ndarray
        :math:`\\hat{\\mathbf x}`, ``(n_nodes, 3)``, real or complex, per unit amplitude.
    center : numpy.ndarray
        Displacement of the moment center (default: none).
    """

    name: str
    displacement: np.ndarray
    center: np.ndarray = field(default_factory=lambda: np.zeros(3))


@dataclass
class HarmonicResponse:
    """Response to one mode at one frequency.

    Attributes
    ----------
    mode : str
        Name of the mode.
    s : complex
        The factor :math:`s` of the time derivatives.
    coefficients : dict of str to complex
        :math:`\\hat C` per unit amplitude: real part in phase with the displacement, positive imaginary part ahead of it.
    field : numpy.ndarray
        :math:`\\hat X`, ``(n_nodes, 6)``, at the moving nodes, in the unknowns of the case.
    linear : KrylovResult
        Result of the linear solve.
    seconds : float
        Its time.
    """

    mode: str
    s: complex
    coefficients: dict[str, complex]
    field: np.ndarray
    linear: KrylovResult
    seconds: float


@dataclass
class LFDRun:
    """Outcome of :func:`run_lfd`.

    Attributes
    ----------
    mesh : UnstructuredMesh
        The mesh.
    coefficients : dict of str to float
        Coefficients of the steady flow.
    reduced_frequencies : tuple of float
        The frequencies :math:`k`.
    responses : dict of str to list of HarmonicResponse
        Per mode, one entry per frequency.
    converged : bool
        Whether every linear solve met its tolerance.
    files : dict of str to pathlib.Path
        Written files.
    """

    mesh: UnstructuredMesh
    coefficients: dict[str, float]
    reduced_frequencies: tuple[float, ...]
    responses: dict[str, list[HarmonicResponse]]
    converged: bool
    files: dict[str, Path] = field(default_factory=dict)


def angular_frequency(k: float, mach: float, length: float) -> float:
    """Angular frequency of a reduced frequency.

    Parameters
    ----------
    k : float
        :math:`k = \\omega c/(2U_\\infty)`.
    mach : float
        Free-stream Mach number.
    length : float
        Reference length :math:`c` in grid units.

    Returns
    -------
    float
        :math:`\\omega` in units of the free-stream speed of sound per grid unit.
    """
    return 2.0 * k * mach / length


def rigid_mode(name: str, coords: np.ndarray, reference: ReferenceValues, center: Sequence[float] | None = None) -> Mode:
    """Rigid motion of a set of points.

    Parameters
    ----------
    name : str
        ``"pitch"`` or ``"plunge"`` (conventions in the module description).
    coords : numpy.ndarray
        The points ``(n, 3)``.
    reference : ReferenceValues
        Reference length and moment center.
    center : sequence of float, optional
        A point of the pitch axis (default: the moment center).

    Returns
    -------
    Mode
        Displacement of the points and of the moment center.
    """
    ref = np.asarray(reference.moment_center)
    if name == "plunge":
        z = np.array([0.0, 0.0, reference.length])
        return Mode(name, np.tile(z, (len(coords), 1)), z)
    if name != "pitch":
        raise ValueError(f"unknown mode {name!r}; choose from ['pitch', 'plunge']")
    c = ref if center is None else np.asarray(center, dtype=np.float64)
    axis = np.array([0.0, 1.0, 0.0])
    return Mode(name, np.cross(axis, np.asarray(coords) - c), np.cross(axis, ref - c))


@wp.kernel
def _transposed_rows_kernel(nodes: wp.array(dtype=wp.int32), weights: wp.array(dtype=wp.vec3d),
                            offsets: wp.array(dtype=wp.int32), columns: wp.array(dtype=wp.int32),
                            values: wp.array(dtype=mat66d), out: wp.array(dtype=vec6d)):
    k = wp.tid()
    i = nodes[k]
    w = vec6d(wp.float64(0.0), weights[k][0], weights[k][1], weights[k][2], wp.float64(0.0), wp.float64(0.0))
    for p in range(offsets[i], offsets[i + 1]):
        wp.atomic_add(out, columns[p], w * values[p])


class HarmonicFlow:
    """Small harmonic oscillations about one steady flow.

    Parameters
    ----------
    disc : EulerDiscretization or DistributedDiscretization
        The discretization.
    U : warp.array or DistributedVector
        Converged steady state.
    coefficients : sequence of str or mapping of str to numpy.ndarray, optional
        Force coefficients (:data:`rans_warp.post.forces.COEFFICIENTS`), or generalized forces with their nodal weights
        (:func:`rans_warp.post.forces.force_derivatives`).
    reference : ReferenceValues, optional
        Reference values and markers of the coefficients.
    settings : LinearizedSettings, optional
        Controls of the linear solver.
    shift : float, optional
        Of the preconditioner (:class:`~rans_warp.solver.frequency.FrequencySolver`).

    Attributes
    ----------
    solver : FrequencySolver
        The linear solver.
    state_derivatives : dict of str to numpy.ndarray
        :math:`\\partial C/\\partial X`, ``(n_nodes, 6)`` per coefficient.

    Raises
    ------
    ValueError
        If the exact Jacobian does not fit on the sparsity pattern (reconstructed viscous flux, SA rotation correction).
    """

    def __init__(self, disc, U, coefficients: Sequence[str] | Mapping[str, np.ndarray] = ("CL", "CD", "CM"),
                 reference: ReferenceValues | None = None, settings: LinearizedSettings | None = None, shift: float = 1.0):
        self.disc, self.U = disc, U
        self.reference = reference or ReferenceValues()
        self.coefficients = tuple(coefficients)
        generalized = coefficients if isinstance(coefficients, Mapping) else None
        self._moment = generalized is None  # the moment center of "CM" moves with the body
        self.state_derivatives = force_derivatives(disc, U, self.reference, coefficients=generalized or self.coefficients)
        self._dx = force_mesh_derivatives(disc, U, self.reference, coefficients=generalized or self.coefficients)
        self._reaction = {k: reaction_weights(disc, k, self.reference, coefficients=generalized) for k in self.coefficients}
        self._dUdot = self._rate_derivatives()
        self._force = force_coefficients(disc, U, self.reference).force
        self.solver = FrequencySolver(disc, U, settings, shift)
        self._modes: dict[int, tuple] = {}

    def _rate_derivatives(self) -> dict[str, np.ndarray]:
        """:math:`\\partial C/\\partial\\dot X`: the forces are minus the reactions, which contain the mass matrix."""
        disc, n = self.disc, self.disc.mesh.n_nodes
        out = {k: np.zeros((n, 6)) for k in self.coefficients}
        if not any(len(nodes) for nodes, _ in self._reaction.values()):
            return out
        if hasattr(disc, "parts"):
            pieces = [(d, x, p.global_nodes, p.n_owned) for p, d, x in zip(disc.pmesh.parts, disc.parts, self.U.parts)]
        else:
            pieces = [(disc, self.U, np.arange(n), n)]
        for d, x, global_nodes, n_owned in pieces:
            M = mass_matrix(d, x, strong=False)
            for k, (nodes, weights) in self._reaction.items():
                local = np.nonzero(np.isin(global_nodes[:n_owned], nodes))[0]
                if len(local) == 0:
                    continue
                w = weights[np.searchsorted(nodes, global_nodes[local])]
                t = wp.zeros(len(global_nodes), dtype=vec6d, device=d.device)
                wp.launch(_transposed_rows_kernel, dim=len(local),
                          inputs=[wp.array(local.astype(np.int32), dtype=wp.int32, device=d.device),
                                  wp.array(-w, dtype=wp.vec3d, device=d.device), M.offsets, M.columns, M.values],
                          outputs=[t], device=d.device)
                np.add.at(out[k], global_nodes, t.numpy())
        return out

    def _excitation(self, mode: Mode) -> tuple:
        """Derivatives of the residual and of the coefficients along a mode: at rest, and per unit :math:`s`."""
        found = self._modes.get(id(mode))
        if found is not None and found[0] is mode:
            return found[1:]
        disc, U = self.disc, self.U
        x = np.asarray(mode.displacement)
        n = disc.mesh.n_nodes
        if x.shape != (n, 3):
            raise ValueError(f"mode {mode.name!r} needs a displacement of shape {(n, 3)}, got {x.shape}")
        parts = [(1.0, x.real)] + ([(1j, x.imag)] if np.iscomplexobj(x) and np.any(x.imag) else [])
        viscous = any(len(nodes) for nodes, _ in self._reaction.values())
        Rx, Rw = (sum(f * p(disc, U, v) for f, v in parts) for p in (residual_mesh_product, residual_velocity_product))
        Ww = sum(f * residual_velocity_product(disc, U, v, strong=False) for f, v in parts) if viscous else None
        qs = disc.freestream.dynamic_pressure * self.reference.area * self.reference.length
        F, c = self._force, np.asarray(mode.center)
        Cx, Cw = {}, {}
        for k in self.coefficients:
            Cx[k] = np.sum(self._dx[k] * x)
            if k == "CM" and self._moment:
                Cx[k] -= (c[2] * F[0] - c[0] * F[2]) / qs
            nodes, w = self._reaction[k]
            Cw[k] = -np.sum(w * Ww[nodes, 1:4]) if len(nodes) else 0.0
        self._modes[id(mode)] = (mode, Rx, Rw, Cx, Cw)
        return Rx, Rw, Cx, Cw

    def response(self, mode: Mode, s: complex, guess: np.ndarray | None = None) -> HarmonicResponse:
        """Response to one mode.

        Parameters
        ----------
        mode : Mode
            The motion of the mesh. Its derivatives are kept for further frequencies.
        s : complex
            :math:`i\\omega` for harmonic motion, zero for the steady derivative, or any other factor of the time derivatives.
        guess : numpy.ndarray, optional
            First guess of the field, for example at a nearby frequency.

        Returns
        -------
        HarmonicResponse
            Coefficients and field per unit amplitude. Check ``linear.converged``.
        """
        Rx, Rw, Cx, Cw = self._excitation(mode)
        t0 = time.perf_counter()
        X, res = self.solver.solve(s, -(Rx + s * Rw), guess)
        C = {k: complex(np.sum((self.state_derivatives[k] + s * self._dUdot[k]) * X) + Cx[k] + s * Cw[k]) for k in self.coefficients}
        return HarmonicResponse(mode.name, complex(s), C, X, res, time.perf_counter() - t0)


def pressure_perturbation(disc, U, field: np.ndarray) -> np.ndarray:
    """Pressure coefficient of a linearized field.

    Parameters
    ----------
    disc : EulerDiscretization or DistributedDiscretization
        The discretization.
    U : warp.array or DistributedVector
        Steady state.
    field : numpy.ndarray
        :math:`\\hat X`, ``(n_nodes, 6)``.

    Returns
    -------
    numpy.ndarray
        :math:`\\hat c_p`, one complex value per node, at the moving nodes.
    """
    if disc.variables == "primitive":
        p = field[:, 0]
    else:
        X = U.numpy()
        u = X[:, 1:4] / X[:, :1]
        p = (GAMMA - 1.0) * (field[:, 4] - np.sum(u * field[:, 1:4], axis=1) + 0.5 * np.sum(u * u, axis=1) * field[:, 0])
    return p / disc.freestream.dynamic_pressure


def mesh_mode(name: str, disc, reference: ReferenceValues, center: Sequence[float] | None = None,
              mesh_motion: str = "rigid") -> Mode:
    """Motion of all nodes for a rigid motion of the walls.

    Parameters
    ----------
    name, reference, center
        As in :func:`rigid_mode`.
    disc : EulerDiscretization or DistributedDiscretization
        The discretization.
    mesh_motion : str, optional
        ``"rigid"``: the whole mesh moves; ``"deforming"``: the mesh deforms between the walls and a far field at rest
        (:class:`rans_warp.mesh.motion.MeshMotion`).

    Returns
    -------
    Mode
        The mode.
    """
    mode = rigid_mode(name, disc.mesh.coords, reference, center)
    if mesh_motion == "rigid":
        return mode
    motion = build_motion(disc, reference=reference)
    return Mode(name, motion.displacement(mode.displacement[motion.nodes]), mode.center)


def open_state(case: CaseConfig, state: str | Path | None = None, mesh: UnstructuredMesh | None = None,
               say: Callable[[str], None] = print) -> tuple:
    """The discretization of a case and its converged state.

    Parameters
    ----------
    case, state, mesh
        As in :func:`run_lfd`.
    say : callable, optional
        Receives a line about the state.

    Returns
    -------
    disc : EulerDiscretization or DistributedDiscretization
        The discretization.
    U : warp.array or DistributedVector
        The state.
    start : rans_warp.solver.ptc.RestartState
        Its place in the history of the run.
    drop : float
        Its residual, relative to the initial one.
    """
    initialize()
    if mesh is None:
        mesh = read_mesh(case.mesh.file, fix=case.mesh.fix, device=case.device)
        if case.mesh.reorder == "rcm":
            mesh = renumber_nodes(mesh, rcm_order(mesh))
    build = build_distributed_discretization if case.parallel.partitions > 1 else build_discretization
    disc = build(case, mesh)
    path = Path(state) if state is not None else case.output.restart_file
    X, start, _ = load_restart(path, disc, case.flow.equations)
    residual = residual_norm(disc.residual(X).numpy(), case.solver.turbulence_scale)
    drop = residual / start.initial_residual if start.initial_residual > 0 else 0.0
    say(f"state {path}: step {start.iteration}, {mesh.n_nodes} nodes, residual {residual:.3e} ({drop:.1e} of the initial one)")
    return disc, X, start, drop


def solver_settings(case: CaseConfig) -> LinearizedSettings:
    """Options of the complex linear solver from ``[lfd]`` and ``[solver]``.

    Parameters
    ----------
    case : CaseConfig
        The case.

    Returns
    -------
    LinearizedSettings
        The options.
    """
    cfg = case.lfd
    return LinearizedSettings(
        linear_tol=cfg.linear_tol, linear_restart=cfg.linear_restart, linear_maxiter=cfg.linear_maxiter,
        preconditioner=cfg.preconditioner, ilu_fill=cfg.ilu_fill, ilu_precision=cfg.ilu_precision,
        turbulence_scale=case.solver.turbulence_scale, schwarz_overlap=case.solver.schwarz_overlap)


def run_lfd(case: CaseConfig, state: str | Path | None = None, mesh: UnstructuredMesh | None = None, verbose: bool = True,
            callback: Callable[[HarmonicResponse], None] | None = None) -> LFDRun:
    """Responses to the modes and frequencies of ``[lfd]`` about the converged state of a case, with output files.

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
    callback : callable, optional
        Called with every response as soon as it is available.

    Returns
    -------
    LFDRun
        Responses and the files ``<name>_lfd.json`` and ``<name>_lfd_walls.vtp``. The latter has the complex
        pressure coefficient at the walls as ``cp_<mode>_<number of the frequency>`` with ``_re`` and ``_im``.

    Raises
    ------
    rans_warp.io.restart.RestartError
        If the state file is missing or does not match the case.
    ValueError
        If the discretization has no exact assembled Jacobian.
    """
    t0 = time.perf_counter()
    say = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    cfg, ref = case.lfd, case.reference
    disc, X, start, drop = open_state(case, state, mesh, say)
    path, mesh = Path(state) if state is not None else case.output.restart_file, disc.mesh
    steady = force_coefficients(disc, X, ref).as_dict()
    flow = HarmonicFlow(disc, X, cfg.coefficients, ref, solver_settings(case), cfg.shift)
    modes = {name: mesh_mode(name, disc, ref, cfg.pitch_center, cfg.mesh_motion) for name in cfg.modes}
    say(f"linearization: {time.perf_counter() - t0:.1f} s")
    responses: dict[str, list[HarmonicResponse]] = {name: [] for name in modes}
    walls = {}
    # all modes of a frequency in turn: they share the factorization
    for j, k in enumerate(cfg.reduced_frequencies):
        s = 1j * angular_frequency(k, case.flow.mach, ref.length)
        for name, mode in modes.items():
            r = flow.response(mode, s, responses[name][-1].field if responses[name] else None)
            responses[name].append(r)
            say(f"{name}, k = {k:g}: {'converged' if r.linear.converged else 'NOT converged'}, {r.linear.iterations} Krylov "
                f"vectors, {r.seconds:.1f} s")
            cp = pressure_perturbation(disc, X, r.field)
            walls[f"cp_{name}_{j}_re"], walls[f"cp_{name}_{j}_im"] = cp.real, cp.imag
            if callback is not None:
                callback(r)
    converged = all(r.linear.converged for rs in responses.values() for r in rs)
    out, name = case.output.directory, case.output.name
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    markers = force_markers(disc, ref)
    if markers:
        files["walls"] = write_boundary(out / f"{name}_lfd_walls.vtp", mesh, point_data=walls, markers=markers)
    files["summary"] = out / f"{name}_lfd.json"
    files["summary"].write_text(json.dumps(_summary(case, path, start.iteration, drop, steady, responses, converged,
                                                    time.perf_counter() - t0), indent=2))
    unit = {"pitch": "per radian", "plunge": "per reference length"}
    say(f"\n| mode | k | " + " | ".join(f"{c} real | {c} imag" for c in cfg.coefficients) + " |")
    say("|" + " --- |" * (2 + 2 * len(cfg.coefficients)))
    for m, rs in responses.items():
        for k, r in zip(cfg.reduced_frequencies, rs):
            say(f"| {m} ({unit[m]}) | {k:g} | "
                + " | ".join(f"{r.coefficients[c].real:.6g} | {r.coefficients[c].imag:.6g}" for c in cfg.coefficients) + " |")
    say("")
    for key, v in files.items():
        say(f"  {key}: {v}")
    return LFDRun(mesh, steady, cfg.reduced_frequencies, responses, converged, files)


def _summary(case: CaseConfig, path: Path, iteration: int, drop: float, steady: Mapping[str, float],
             responses: Mapping[str, list[HarmonicResponse]], converged: bool, seconds: float) -> dict:
    cfg = case.lfd
    return {
        "state": str(path), "iteration": iteration, "relative_residual": drop, "converged": converged, "seconds": seconds,
        "coefficients": {k: steady[k] for k in cfg.coefficients},
        "reduced_frequencies": list(cfg.reduced_frequencies),
        "angular_frequencies": [angular_frequency(k, case.flow.mach, case.reference.length)
                                for k in cfg.reduced_frequencies],
        "mesh_motion": cfg.mesh_motion,
        "pitch_center": list(cfg.pitch_center or case.reference.moment_center),
        "responses": {m: [{**{c: [v.real, v.imag] for c, v in r.coefficients.items()}, "iterations": r.linear.iterations,
                           "converged": bool(r.linear.converged), "seconds": r.seconds} for r in rs]
                      for m, rs in responses.items()},
    }
