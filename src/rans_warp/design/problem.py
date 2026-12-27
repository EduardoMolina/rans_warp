"""Flow solutions and total gradients of a design (milestone M14).

The design variables :math:`\\mathbf d` move the wall nodes linearly (:mod:`rans_warp.design.ffd`), the wall moves the
mesh linearly (:class:`~rans_warp.mesh.motion.MeshMotion`), and every design starts from the undeformed mesh:

.. math::

   \\mathbf x(\\mathbf d) = \\mathbf x_0 + W D\\,\\mathbf d, \\qquad
   \\frac{dC}{d\\mathbf d} = D^T W^T\\,\\frac{dC}{d\\mathbf x}\\Big|_{\\mathbf x(\\mathbf d)} ,

with the adjoint shape gradient :math:`dC/d\\mathbf x` of :mod:`rans_warp.solver.shape` at the deformed mesh. :math:`W` and
:math:`D` belong to the undeformed mesh, so the chain is exact at every design, however large the deformation. The angle
of attack can be a further variable.

A design whose cells are inverted or whose flow does not converge raises
:class:`~rans_warp.design.sqp.EvaluationError`.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from rans_warp.config.case import CaseConfig
from rans_warp.config.design import GEOMETRIC, DesignConfig
from rans_warp.design.ffd import BoxSection, FFDBox, ShapeVariables
from rans_warp.design.geometry import thickness_points, volume_weights
from rans_warp.design.sqp import EvaluationError
from rans_warp.mesh.mesh import UnstructuredMesh
from rans_warp.mesh.motion import displace_mesh
from rans_warp.post.forces import force_coefficients
from rans_warp.solver.adjoint import flow_partials, solve_adjoint
from rans_warp.solver.driver import build_discretization, build_distributed_discretization
from rans_warp.solver.linearized import LinearizedSettings
from rans_warp.solver.newton import nodal_vector, solve_newton
from rans_warp.solver.ptc import PTCRestart, solve_ptc
from rans_warp.solver.shape import build_motion, shape_gradients

__all__ = ["DesignPoint", "DesignProblem"]

#: Newton steps through intermediate designs before pseudo-time stepping takes over (it needs 30 to 40 cheaper steps).
_NEWTON_BUDGET = 15
#: Smallest scale of a constraint on a force coefficient.
_MIN_SCALE = 0.1


@dataclass
class DesignPoint:
    """Flow solution of one design.

    Attributes
    ----------
    d : numpy.ndarray
        Design variables in physical units.
    case : CaseConfig
        The case with the angle of attack of the design.
    mesh : UnstructuredMesh
        The deformed mesh.
    disc : EulerDiscretization or DistributedDiscretization or None
        Its discretization (``None`` once released).
    U : numpy.ndarray
        Converged state, global numbering.
    values : dict of str to float
        Force coefficients.
    residual : float
        Residual relative to the first residual of the starting run.
    method : str
        How the flow was solved, for the log.
    seconds : float
        Time of the flow solution.
    adjoints : dict of str to numpy.ndarray
        Adjoint fields, once computed.
    """

    d: np.ndarray
    case: CaseConfig
    mesh: UnstructuredMesh
    disc: object
    U: np.ndarray
    values: dict[str, float]
    residual: float
    method: str
    seconds: float
    adjoints: dict[str, np.ndarray] = field(default_factory=dict)


class DesignProblem:
    """Objective, constraints and gradients of a ``[design]`` section, in physical and in scaled form.

    Parameters
    ----------
    case : CaseConfig
        The case, with :attr:`~rans_warp.config.case.CaseConfig.design`.
    mesh : UnstructuredMesh
        The undeformed mesh, in the numbering of ``U``.
    U : numpy.ndarray
        Flow solution of the undeformed mesh, or a state close to it.
    initial_residual : float
        First residual of the run that produced ``U``: the reference of ``flow_tol``.
    log : callable, optional
        Receives progress lines.

    Attributes
    ----------
    names : list of str
        Design variables: ``alpha`` if it is one, then those of :class:`~rans_warp.design.ffd.ShapeVariables`.
    lower, upper, scale : numpy.ndarray
        Limits and scales of the variables in degrees (angles) and local chords (control points).
    start : numpy.ndarray
        The undeformed design.
    constraint_names : list of str
        One name per constraint value.
    constraint_limits : numpy.ndarray
        ``(m, 2)`` limits in physical units.
    baseline : DesignPoint
        The undeformed design.
    current : DesignPoint
        The last design whose gradients were computed: the first guess of the next flow.
    flow_solutions, adjoint_solutions : int
        Work done so far.
    """

    def __init__(self, case: CaseConfig, mesh: UnstructuredMesh, U: np.ndarray, initial_residual: float,
                 log: Callable[[str], None] | None = None):
        if case.design is None:
            raise ValueError("the case has no [design] section")
        self.case, self.mesh, self.config = case, mesh, case.design
        self.log = log or (lambda s: None)
        self.initial_residual = float(initial_residual)
        self.flow_solutions = self.adjoint_solutions = 0
        cfg: DesignConfig = case.design
        disc = self._build(case, mesh)
        self.motion = build_motion(disc, cfg.markers, case.reference)
        wall = mesh.coords[self.motion.nodes]
        f = cfg.ffd
        self.box = (FFDBox.around(wall, f.points, f.margin) if f.root is None
                    else FFDBox(BoxSection(**f.root), BoxSection(**f.tip), f.points))
        self.variables = ShapeVariables(self.box, f.shape_limit > 0.0, f.twist_limit > 0.0)
        self._D = self.variables.displacement_matrix(wall)

        n = len(self.variables.names)
        limit = np.array([f.shape_limit if k == "shape" else f.twist_limit for k in self.variables.kinds])
        self.names, self.has_alpha = list(self.variables.names), cfg.alpha is not None
        self.lower, self.upper, self.scale, self.start = -limit, limit.copy(), limit.copy(), np.zeros(n)
        if self.has_alpha:
            lo, hi = cfg.alpha
            if not lo <= case.flow.alpha <= hi:
                raise ValueError(f"[design] alpha = [{lo:g}, {hi:g}] does not contain [flow] alpha = {case.flow.alpha:g}")
            self.names.insert(0, "alpha")
            self.lower, self.upper = np.insert(self.lower, 0, lo), np.insert(self.upper, 0, hi)
            self.scale, self.start = np.insert(self.scale, 0, 0.5 * (hi - lo)), np.insert(self.start, 0, case.flow.alpha)

        self._last: DesignPoint | None = None
        first = DesignPoint(self.start, case, mesh, None, np.asarray(U), {}, np.nan, "", 0.0)
        self.baseline = self.current = first
        self.baseline = self.current = self.flow(self.start, disc)
        self._geometry(wall)

    # -- constraints -----------------------------------------------------------
    def _geometry(self, wall: np.ndarray) -> None:
        """Constraint list; the geometric ones as a constant matrix."""
        names, limits, scales, rows, self._forces = [], [], [], [], []
        for name, c in self.config.constraints.items():
            if name in GEOMETRIC:
                continue
            lo_hi = c.limits(self.baseline.values[name])
            names.append(name)
            limits.append(lo_hi)
            scales.append(max(_MIN_SCALE, *(abs(v) for v in lo_hi if np.isfinite(v))))
            self._forces.append(name)
        for name, c in self.config.constraints.items():
            if name == "volume":
                w = volume_weights(self.mesh, self.motion.moving)
                self.volume = float(w @ self.mesh.coords[:, 2])
                if not self.volume > 0.0:
                    raise ValueError("the walls enclose no volume")
                rows.append((w[self.motion.nodes] @ self._D)[None] / self.volume)
                names.append(name)
                new = 1
            elif name == "thickness":
                chord = c.chord or tuple(np.linspace(0.05, 0.95, 10))
                span = c.span or ((0.5,) if self.box.shape[1] == 1 else tuple(np.linspace(0.05, 0.95, 5)))
                up, low = thickness_points(self.mesh, self.motion.moving, chord, span)
                self.thickness = up[:, 2] - low[:, 2]
                # points on faces between box and wall nodes may leave a tight box by round-off
                D = self.variables.displacement_matrix(up, 1e-3) - self.variables.displacement_matrix(low, 1e-3)
                rows.append(D / self.thickness[:, None])
                names += [f"thickness[{x:.3g}, {y:.3g}]" for y in span for x in chord]
                new = len(up)
            else:
                continue
            limits += [c.limits(1.0)] * new
            scales += [1.0] * new
        self._A = np.concatenate(rows) if rows else np.zeros((0, len(self.variables.names)))
        self.constraint_names = names
        self.constraint_limits = np.array(limits, dtype=float).reshape(-1, 2)
        self._constraint_scale = np.array(scales, dtype=float)

    # -- flow ------------------------------------------------------------------
    def _build(self, case, mesh):
        return (build_distributed_discretization if case.parallel.partitions > 1 else build_discretization)(case, mesh)

    def split(self, d: np.ndarray) -> tuple[float, np.ndarray]:
        """Angle of attack and shape variables of a design.

        Parameters
        ----------
        d : numpy.ndarray
            Design variables in physical units.

        Returns
        -------
        alpha : float
            Angle of attack in degrees.
        shape : numpy.ndarray
            Values of :attr:`variables`.
        """
        d = np.asarray(d, dtype=float)
        return (float(d[0]), d[1:]) if self.has_alpha else (self.case.flow.alpha, d)

    def deformed_mesh(self, d: np.ndarray) -> UnstructuredMesh:
        """The mesh of a design.

        Parameters
        ----------
        d : numpy.ndarray
            Design variables in physical units.

        Returns
        -------
        UnstructuredMesh
            The mesh.

        Raises
        ------
        EvaluationError
            If cells are inverted.
        """
        shape = self.split(d)[1]
        if not np.any(shape):
            return self.mesh
        u = np.zeros((len(self.motion.nodes), 3))
        u[:, 2] = self._D @ shape
        try:
            return displace_mesh(self.mesh, self.motion.displacement(u), self.motion.device)
        except ValueError as exc:
            raise EvaluationError(str(exc)) from exc

    def _settings(self, tol: float) -> LinearizedSettings:
        a, s = self.case.adjoint, self.case.solver
        return LinearizedSettings(
            linear_tol=tol, linear_restart=a.linear_restart, linear_maxiter=a.linear_maxiter,
            preconditioner=a.preconditioner, ilu_fill=a.ilu_fill, ilu_precision=a.ilu_precision,
            turbulence_scale=s.turbulence_scale, schwarz_overlap=s.schwarz_overlap)

    def _case(self, d):
        return replace(self.case, flow=replace(self.case.flow, alpha=self.split(d)[0]))

    def _continue(self, d: np.ndarray, disc):
        """Newton's method from the current design, through designs in between where the change is too large for it.

        A transonic flow needs many short Newton steps once a shock has to move by more than its thickness. Several smaller
        changes of the shape with a few full steps each, from linearly extrapolated states, are faster.
        """
        a, b = self.current.d, self.current.U
        settings, first = self._settings(1e-3), self.initial_residual
        t, dt, previous, steps, vectors, designs = 0.0, 1.0, None, 0, 0, 0
        while True:
            last = t + dt > 1.0 - 1e-12
            new = 1.0 if last else t + dt
            if last:
                e = disc
            else:
                e = self._build(self._case(a + new * (d - a)), self.deformed_mesh(a + new * (d - a)))
            guess = b if previous is None else b + (new - t) / (t - previous[0]) * (b - previous[1])
            try:
                r = solve_newton(e, guess, (self.config.flow_tol if last else 1e-4) * first, settings, min_relaxation=0.3)
            except ValueError:  # no exact Jacobian for these options
                return None, np.nan, ""
            steps, vectors, designs = steps + r.steps, vectors + r.vectors, designs + 1
            method = f"Newton {steps} steps, {vectors} vectors" + (f", {designs} designs" if designs > 1 else "")
            if r.converged:
                if last:
                    return r.U, r.residual, method
                previous, t, b = (t, b), new, r.U
                dt *= 1.5
                if steps >= _NEWTON_BUDGET and t < 0.5:  # pseudo-time stepping will be cheaper than the rest
                    return None, r.residual, method
            elif steps >= _NEWTON_BUDGET or dt < 1.0 / 16.0 or np.array_equal(a, d):
                return None, r.residual, method
            else:
                dt *= 0.5

    def flow(self, d: np.ndarray, disc=None) -> DesignPoint:
        """Converged flow of a design, starting from :attr:`current`.

        Newton's method, with intermediate designs if the change is large, then pseudo-time stepping if it fails.

        Parameters
        ----------
        d : numpy.ndarray
            Design variables in physical units.
        disc : EulerDiscretization or DistributedDiscretization, optional
            Discretization of this design, if it exists already.

        Returns
        -------
        DesignPoint
            The solution. The last one is kept and returned again for the same design.

        Raises
        ------
        EvaluationError
            If the mesh or the flow fails.
        """
        d = np.array(d, dtype=float)
        for known in (self._last, self.current):
            if known is not None and known.values and np.allclose(known.d, d, rtol=1e-14, atol=0.0):
                return known
        t0 = time.perf_counter()
        mesh = self.deformed_mesh(d)
        case = self._case(d)
        self._last = None  # frees the discretization of a rejected design first
        if disc is None:
            disc = self._build(case, mesh)
        self.flow_solutions += 1
        U, residual, method = self._continue(d, disc)
        ok = U is not None
        if not ok:
            solver = replace(case.solver, rel_tol=self.config.flow_tol, verbose=False)
            p = solve_ptc(disc, nodal_vector(disc, self.current.U), solver,
                          restart=PTCRestart(0, self.config.restart_cfl, self.initial_residual))
            U, residual, ok = p.U.numpy(), p.residual, p.converged
            method += f"{', then ' if method else ''}{len(p.history)} pseudo-time steps"
        if not ok:
            raise EvaluationError(f"the flow did not converge: residual {residual / self.initial_residual:.1e} of the first "
                                  f"one ({method})")
        values = force_coefficients(disc, nodal_vector(disc, U), case.reference).as_dict()
        self._last = DesignPoint(d, case, mesh, disc, U, values, residual / self.initial_residual, method,
                                 time.perf_counter() - t0)
        return self._last

    def gradients(self, point: DesignPoint, coefficients: Sequence[str]) -> dict[str, np.ndarray]:
        """Total derivatives of force coefficients in the design variables. The design becomes :attr:`current`.

        Parameters
        ----------
        point : DesignPoint
            Result of :meth:`flow`.
        coefficients : sequence of str
            Force coefficients.

        Returns
        -------
        dict of str to numpy.ndarray
            One gradient per coefficient, in physical units.

        Raises
        ------
        RuntimeError
            If an adjoint solve does not converge.
        """
        coefficients = list(coefficients)
        disc = point.disc if point.disc is not None else self._build(point.case, point.mesh)
        X = nodal_vector(disc, point.U)
        ref = self.case.reference
        dR, dC = {}, {k: {} for k in coefficients}
        if self.has_alpha:
            wd = disc.wall_distance if getattr(disc, "turbulent", False) else None
            dR, dC = flow_partials(point.case, point.mesh, point.U, ["alpha"], coefficients, wd)
        lam = solve_adjoint(disc, X, coefficients, ref, self._settings(self.case.adjoint.linear_tol),
                            guess=self.current.adjoints)
        self.adjoint_solutions += len(coefficients)
        failed = [k for k, a in lam.items() if not a.linear.converged]
        if failed:
            raise RuntimeError(f"the adjoint of {', '.join(failed)} did not converge in "
                               f"{self.case.adjoint.linear_maxiter} vectors; see [adjoint]")
        out = {}
        for k, g in shape_gradients(disc, X, lam, ref).items():
            out[k] = self.motion.transpose(g)[:, 2] @ self._D
            if self.has_alpha:
                out[k] = np.insert(out[k], 0, dC[k]["alpha"] - np.sum(lam[k].field * dR["alpha"]))
        point.adjoints = {k: a.field for k, a in lam.items()}
        point.disc = None
        self.current = point
        return out

    # -- scaled problem for the optimizers -------------------------------------
    @property
    def coefficients(self) -> list[str]:
        """list of str: Force coefficients that need an adjoint: the objective and the constrained ones."""
        return [self.config.objective, *self._forces]

    @property
    def scaled_start(self) -> np.ndarray:
        """numpy.ndarray: Scaled variables of the undeformed design."""
        return self.start / self.scale

    @property
    def scaled_bounds(self) -> np.ndarray:
        """numpy.ndarray: ``(n, 2)`` limits of the scaled variables."""
        return np.stack([self.lower / self.scale, self.upper / self.scale], axis=1)

    @property
    def scaled_constraint_bounds(self) -> np.ndarray:
        """numpy.ndarray: ``(m, 2)`` limits of the scaled constraints."""
        return self.constraint_limits / self._constraint_scale[:, None]

    @property
    def objective_scale(self) -> float:
        """float: Magnitude of the objective at the undeformed design."""
        return max(abs(self.baseline.values[self.config.objective]), 1e-12)

    def constraint_values(self, point: DesignPoint) -> np.ndarray:
        """Values of all constraints in physical units (geometric ones relative to the undeformed design).

        Parameters
        ----------
        point : DesignPoint
            The design.

        Returns
        -------
        numpy.ndarray
            One value per entry of :attr:`constraint_names`.
        """
        return np.concatenate([[point.values[k] for k in self._forces], 1.0 + self._A @ self.split(point.d)[1]])

    def scaled_values(self, s: np.ndarray) -> tuple[float, np.ndarray]:
        """Objective and constraints of the scaled problem (solves the flow).

        Parameters
        ----------
        s : numpy.ndarray
            Scaled variables.

        Returns
        -------
        tuple of (float, numpy.ndarray)
            Scaled objective and constraints.
        """
        p = self.flow(np.asarray(s) * self.scale)
        self.log(f"  flow: {p.method}, residual {p.residual:.1e}, {p.seconds:.0f} s")
        return p.values[self.config.objective] / self.objective_scale, self.constraint_values(p) / self._constraint_scale

    def scaled_gradients(self, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Gradients of :meth:`scaled_values` (solves the adjoints).

        Parameters
        ----------
        s : numpy.ndarray
            Scaled variables.

        Returns
        -------
        tuple of (numpy.ndarray, numpy.ndarray)
            Gradient of the objective and Jacobian ``(m, n)`` of the constraints.
        """
        t0 = time.perf_counter()
        g = self.gradients(self.flow(np.asarray(s) * self.scale), self.coefficients)
        A = np.insert(self._A, 0, 0.0, axis=1) if self.has_alpha else self._A
        J = np.concatenate([np.array([g[k] for k in self._forces]).reshape(-1, len(self.names)), A])
        self.log(f"  {len(g)} adjoint{'s' if len(g) > 1 else ''} and gradients, {time.perf_counter() - t0:.0f} s")
        return g[self.config.objective] * self.scale / self.objective_scale, J * self.scale / self._constraint_scale[:, None]
