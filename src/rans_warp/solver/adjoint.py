"""Discrete steady adjoint: gradients of force coefficients at the cost of one linear solve each.

At a converged state, :math:`R(U, D) = 0` makes the state a function of the
design parameters :math:`D`. The adjoint field of a coefficient :math:`C(U, D)`
solves

.. math::

   J^T\\lambda = \\Big(\\frac{\\partial C}{\\partial U}\\Big)^T, \\qquad
   \\frac{dC}{dD} = \\frac{\\partial C}{\\partial D} - \\lambda^T\\frac{\\partial R}{\\partial D},

with the exact Jacobian :math:`J` (:class:`~rans_warp.solver.linearized.LinearizedSolver`) and the
derivative of the discrete coefficient (:func:`~rans_warp.post.forces.force_derivatives`), so the gradient
is the one of the computed coefficient. Each coefficient takes one linear solve for any number of
parameters.

This module covers the parameters of the free stream (:data:`PARAMETERS`). Their partial derivatives
:math:`\\partial R/\\partial D` and :math:`\\partial C/\\partial D` are central differences at the fixed state
(:func:`flow_partials`): two residual evaluations per parameter and no flow solve.

If the state is not fully converged, :math:`-\\lambda^T R` is the first-order estimate of the change of
the coefficient up to convergence (:attr:`AdjointSolution.correction`).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from rans_warp.config.case import FLOW_PARAMETERS, CaseConfig
from rans_warp.io.mesh_io import read_mesh
from rans_warp.io.pyvista_io import write_boundary, write_volume
from rans_warp.linalg.krylov import KrylovResult
from rans_warp.mesh.mesh import UnstructuredMesh
from rans_warp.mesh.motion import MeshMotion
from rans_warp.mesh.ordering import rcm_order, renumber_nodes
from rans_warp.post.forces import (
    ReferenceValues, force_coefficients, force_derivatives, force_markers, reaction_weights,
)
from rans_warp.runtime import initialize
from rans_warp.solver.driver import build_discretization, build_distributed_discretization, load_restart
from rans_warp.solver.linearized import LinearizedSettings, LinearizedSolver
from rans_warp.solver.newton import nodal_vector, residual_norm

__all__ = ["PARAMETERS", "AdjointRun", "AdjointSolution", "adjoint_fields", "flow_partials", "run_adjoint",
           "solve_adjoint", "weak_multipliers"]

#: Design parameters of the free stream (keys of ``[flow]``): gradients are per degree for the angles.
PARAMETERS = FLOW_PARAMETERS

#: Steps of the central differences at the fixed state; ``reynolds``: relative.
_STEPS = {"alpha": 1e-3, "beta": 1e-3, "mach": 2e-5, "reynolds": 1e-5}


@dataclass
class AdjointSolution:
    """Adjoint of one coefficient.

    Attributes
    ----------
    coefficient : str
        Name of the coefficient (:data:`rans_warp.post.forces.COEFFICIENTS`).
    field : numpy.ndarray
        :math:`\\lambda`, ``(n_nodes, 6)``, conjugate to the rows of the residual (strong rows
        included), global numbering.
    linear : KrylovResult
        Result of the linear solve.
    correction : float
        :math:`-\\lambda^T R`, the estimated change of the coefficient up to convergence of the flow.
    seconds : float
        Time of the linear solve.
    """

    coefficient: str
    field: np.ndarray
    linear: KrylovResult
    correction: float
    seconds: float


@dataclass
class AdjointRun:
    """Outcome of :func:`run_adjoint`.

    Attributes
    ----------
    mesh : UnstructuredMesh
        The mesh.
    coefficients : dict of str to float
        Force coefficients of the state.
    adjoints : dict of str to AdjointSolution
        Adjoint of every requested coefficient.
    gradients : dict of str to dict of str to float
        ``gradients[coefficient][parameter]``: total derivatives.
    converged : bool
        Whether every linear solve met its tolerance.
    files : dict of str to pathlib.Path
        Written files: ``volume`` (.vtu), ``walls`` (.vtp, if any) and ``summary`` (.json).
    shape : dict of str to numpy.ndarray
        With ``[adjoint] shape``: gradient in the displacements of the wall nodes, ``(n_wall, 3)`` per coefficient.
    motion : MeshMotion or None
        The mesh motion behind :attr:`shape`; ``motion.nodes`` numbers its rows.
    """

    mesh: UnstructuredMesh
    coefficients: dict[str, float]
    adjoints: dict[str, AdjointSolution]
    gradients: dict[str, dict[str, float]]
    converged: bool
    files: dict[str, Path] = field(default_factory=dict)
    shape: dict[str, np.ndarray] = field(default_factory=dict)
    motion: MeshMotion | None = None


def solve_adjoint(disc, U, coefficients: Sequence[str] = ("CL", "CD", "CM"), reference: ReferenceValues | None = None,
                  settings: LinearizedSettings | None = None,
                  callback: Callable[[AdjointSolution], None] | None = None,
                  guess: Mapping[str, np.ndarray] | None = None) -> dict[str, AdjointSolution]:
    """Adjoint fields of force coefficients at one state.

    Parameters
    ----------
    disc : EulerDiscretization or DistributedDiscretization
        The flow discretization.
    U : warp.array or DistributedVector
        Converged state.
    coefficients : sequence of str, optional
        Names from :data:`rans_warp.post.forces.COEFFICIENTS`.
    reference : ReferenceValues, optional
        Reference values and markers of the coefficients.
    settings : LinearizedSettings, optional
        Controls of the linear solver.
    callback : callable, optional
        Called with every :class:`AdjointSolution` as soon as it is available.
    guess : mapping of str to numpy.ndarray, optional
        First guess of :attr:`AdjointSolution.field` per coefficient, e.g. from a nearby design.

    Returns
    -------
    dict of str to AdjointSolution
        One solution per coefficient. Check ``linear.converged``.
    """
    rhs = force_derivatives(disc, U, reference, coefficients=coefficients)
    R = disc.residual(U).numpy()
    solver = LinearizedSolver(disc, U, settings)
    solver.prepare(transposed=True)
    solver.release_forward()
    out = {}
    for name, c in rhs.items():
        t0 = time.perf_counter()
        first = None if guess is None or name not in guess else nodal_vector(disc, guess[name])
        y, res = solver.solve_transpose(nodal_vector(disc, c), first)
        lam = y.numpy()
        out[name] = AdjointSolution(name, lam, res, -float(np.sum(lam * R)), time.perf_counter() - t0)
        if callback is not None:
            callback(out[name])
    return out


def flow_partials(case: CaseConfig, mesh: UnstructuredMesh, U: np.ndarray, parameters: Sequence[str] = ("alpha", "mach"),
                  coefficients: Sequence[str] = ("CL", "CD", "CM"), wall_distance: np.ndarray | None = None
                  ) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float]]]:
    """Partial derivatives with respect to free-stream parameters at a fixed state.

    The parameter changes the boundary states, the viscosity scaling, the free-stream turbulence, the
    reference values of the discretization, the dynamic pressure and the force directions. The
    Reynolds number is held fixed when the Mach number changes, and the other way round.

    Parameters
    ----------
    case : CaseConfig
        The case.
    mesh : UnstructuredMesh
        The mesh.
    U : numpy.ndarray
        Nodal unknowns ``(n_nodes, 6)`` in the variables of the case.
    parameters : sequence of str, optional
        Names from :data:`PARAMETERS`.
    coefficients : sequence of str, optional
        Force coefficients.
    wall_distance : numpy.ndarray, optional
        Nodal wall distance (RANS; default: computed again).

    Returns
    -------
    residual : dict of str to numpy.ndarray
        :math:`\\partial R/\\partial D`, ``(n_nodes, 6)``, per parameter (angles: per degree).
    forces : dict of str to dict of str to float
        ``forces[coefficient][parameter]`` = :math:`\\partial C/\\partial D`.
    """
    dR, dC = {}, {k: {} for k in coefficients}
    for name in parameters:
        if name not in PARAMETERS:
            raise ValueError(f"unknown parameter {name!r}; choose from {list(PARAMETERS)}")
        value = getattr(case.flow, name)
        if value is None:
            raise ValueError(f"parameter {name!r} is not used by equations = {case.flow.equations!r}")
        step = _STEPS[name] * (value if name == "reynolds" else 1.0)
        R, C = [], []
        for s in (step, -step):
            c = replace(case, flow=replace(case.flow, **{name: value + s}))
            if case.parallel.partitions > 1:
                d = build_distributed_discretization(c, mesh, wall_distance)
            else:
                d = build_discretization(c, mesh, wall_distance=wall_distance)
            X = nodal_vector(d, U)
            R.append(d.residual(X).numpy())
            C.append(force_coefficients(d, X, case.reference).as_dict())
        dR[name] = (R[0] - R[1]) / (2.0 * step)
        for k in coefficients:
            dC[k][name] = (C[0][k] - C[1][k]) / (2.0 * step)
    return dR, dC


def weak_multipliers(disc, solution: AdjointSolution, reference: ReferenceValues | None = None) -> np.ndarray:
    """Adjoint field conjugate to the rows of the weak form (see :func:`adjoint_fields`).

    Parameters
    ----------
    disc : EulerDiscretization or DistributedDiscretization
        The discretization.
    solution : AdjointSolution
        The adjoint.
    reference : ReferenceValues, optional
        Reference values the adjoint was computed with.

    Returns
    -------
    numpy.ndarray
        ``(n_nodes, 6)``.
    """
    lam = solution.field.copy()
    mask = getattr(disc, "pseudo_time_mask", None)
    if mask is not None:
        lam *= disc.pmesh.gather([m.numpy() for m in mask]) if isinstance(mask, list) else mask.numpy()
    nodes, weights = reaction_weights(disc, solution.coefficient, reference)
    lam[nodes, 1:4] += weights
    return lam


def adjoint_fields(disc, solution: AdjointSolution, reference: ReferenceValues | None = None) -> dict[str, np.ndarray]:
    """Adjoint field for plots: the multipliers of the conservation laws.

    :attr:`AdjointSolution.field` is conjugate to the rows of the solver, and at viscous walls and Dirichlet nodes
    some of these are boundary conditions instead of conservation laws. Here those entries are replaced
    by the multiplier of the weak-form row they stand for: zero, and for the momentum
    rows of the walls that enter the coefficient the weight :math:`\\boldsymbol\\ell_i` of the
    wall reaction. The result is the change of the coefficient per unit source of mass, momentum,
    energy and SA variable, and is continuous up to the wall.

    Parameters
    ----------
    disc : EulerDiscretization or DistributedDiscretization
        The discretization.
    solution : AdjointSolution
        The adjoint.
    reference : ReferenceValues, optional
        Reference values the adjoint was computed with.

    Returns
    -------
    dict of str to numpy.ndarray
        ``adjoint_<C>_mass``, ``_momentum`` (three components), ``_energy`` and, for RANS, ``_sa``.
    """
    lam = weak_multipliers(disc, solution, reference)
    base = f"adjoint_{solution.coefficient}_"
    out = {base + "mass": lam[:, 0], base + "momentum": lam[:, 1:4], base + "energy": lam[:, 4]}
    if getattr(disc, "turbulent", False):
        out[base + "sa"] = lam[:, 5]
    return out


def run_adjoint(case: CaseConfig, state: str | Path | None = None, mesh: UnstructuredMesh | None = None,
                verbose: bool = True) -> AdjointRun:
    """Adjoint solves and gradients of a finished run, with output files.

    Parameters
    ----------
    case : CaseConfig
        The case; ``[adjoint]`` holds the coefficients, parameters and linear-solver controls.
    state : str or pathlib.Path, optional
        Restart file of the converged run (default: the one the case writes).
    mesh : UnstructuredMesh, optional
        Use this mesh instead of reading ``case.mesh.file``.
    verbose : bool, optional
        Print progress.

    Returns
    -------
    AdjointRun
        Adjoint fields, gradients and the files ``<name>_adjoint.vtu``, ``<name>_adjoint_walls.vtp`` and
        ``<name>_adjoint.json``. With ``[adjoint] shape`` the wall file also has ``shape_<C>``, the gradient in the
        node displacements, and ``sensitivity_<C>``, the change of the coefficient per wall area and unit outward displacement.

    Raises
    ------
    rans_warp.io.restart.RestartError
        If the state file is missing or does not match the case.
    ValueError
        If the partitions have a single cell layer.
    """
    t0 = time.perf_counter()
    initialize()
    say = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    adj = case.adjoint
    if mesh is None:
        mesh = read_mesh(case.mesh.file, fix=case.mesh.fix, device=case.device)
        if case.mesh.reorder == "rcm":
            mesh = renumber_nodes(mesh, rcm_order(mesh))
    build = build_distributed_discretization if case.parallel.partitions > 1 else build_discretization
    disc = build(case, mesh)
    path = Path(state) if state is not None else case.output.restart_file
    X, start, _ = load_restart(path, disc, case.flow.equations)
    U = X.numpy()
    residual = residual_norm(disc.residual(X).numpy(), case.solver.turbulence_scale)
    drop = residual / start.initial_residual if start.initial_residual > 0 else 0.0
    values = force_coefficients(disc, X, case.reference).as_dict()
    say(f"state {path}: step {start.iteration}, {mesh.n_nodes} nodes, residual {residual:.3e} "
        f"({drop:.1e} of the initial one)")

    # before the solver: the perturbed discretizations are then freed when the matrices are allocated
    wd = disc.wall_distance if getattr(disc, "turbulent", False) else None
    dR, dC = flow_partials(case, mesh, U, adj.parameters, adj.coefficients, wd)

    def report(a):
        r = a.linear
        rel = r.residual * adj.linear_tol / r.target if r.target > 0 else 0.0
        say(f"adjoint of {a.coefficient}: {'converged' if r.converged else 'NOT converged'}, {r.iterations} Krylov "
            f"vectors, relative residual {rel:.1e}, {a.seconds:.1f} s")

    settings = LinearizedSettings(
        linear_tol=adj.linear_tol, linear_restart=adj.linear_restart, linear_maxiter=adj.linear_maxiter,
        preconditioner=adj.preconditioner, ilu_fill=adj.ilu_fill, ilu_precision=adj.ilu_precision,
        turbulence_scale=case.solver.turbulence_scale, schwarz_overlap=case.solver.schwarz_overlap)
    adjoints = solve_adjoint(disc, X, adj.coefficients, case.reference, settings, report)
    gradients = {k: {p: float(dC[k][p] - np.sum(a.field * dR[p])) for p in adj.parameters} for k, a in adjoints.items()}
    converged = all(a.linear.converged for a in adjoints.values())

    fields = {}
    for a in adjoints.values():
        fields.update(adjoint_fields(disc, a, case.reference))
    shape, motion, surface = {}, None, {}
    if adj.shape:
        from rans_warp.solver.shape import build_motion, shape_gradients, surface_sensitivity  # noqa: PLC0415

        t1 = time.perf_counter()
        motion = build_motion(disc, reference=case.reference)
        for k, g in shape_gradients(disc, X, adjoints, case.reference).items():
            shape[k] = motion.transpose(g)
            for key, v in ((f"shape_{k}", shape[k]), (f"sensitivity_{k}", surface_sensitivity(motion, shape[k]))):
                surface[key] = np.zeros((mesh.n_nodes, *v.shape[1:]))
                surface[key][motion.nodes] = v
        say(f"gradients in the shape of {', '.join(motion.moving)}: {len(motion.nodes)} nodes, "
            f"{time.perf_counter() - t1:.1f} s")
    out, name = case.output.directory, case.output.name
    out.mkdir(parents=True, exist_ok=True)
    files = {"volume": write_volume(out / f"{name}_adjoint.vtu", mesh, point_data=fields)}
    walls = force_markers(disc, case.reference)
    if walls:
        files["walls"] = write_boundary(out / f"{name}_adjoint_walls.vtp", mesh, point_data={**fields, **surface}, markers=walls)
    files["summary"] = out / f"{name}_adjoint.json"
    files["summary"].write_text(json.dumps({
        "state": str(path), "iteration": start.iteration, "residual": residual, "relative_residual": drop,
        "converged": converged, "seconds": time.perf_counter() - t0,
        "coefficients": {k: values[k] for k in adjoints},
        "corrections": {k: a.correction for k, a in adjoints.items()},
        "gradients": gradients,
        "linear": {k: {"iterations": a.linear.iterations, "converged": bool(a.linear.converged), "seconds": a.seconds}
                   for k, a in adjoints.items()},
    }, indent=2))
    units = {"alpha": "per degree", "beta": "per degree", "mach": "per unit Mach", "reynolds": "per unit [flow] reynolds"}
    say("\n| coefficient | value | to convergence | " + " | ".join(f"d/d{p} ({units[p]})" for p in adj.parameters) + " |")
    say("|" + " --- |" * (3 + len(adj.parameters)))
    for k, a in adjoints.items():
        say(f"| {k} | {values[k]:.8g} | {a.correction:+.1e} | "
            + " | ".join(f"{gradients[k][p]:.8g}" for p in adj.parameters) + " |")
    say("")
    for k, v in files.items():
        say(f"  {k}: {v}")
    return AdjointRun(mesh, values, adjoints, gradients, converged, files, shape, motion)
