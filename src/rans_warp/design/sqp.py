"""Trust-region SQP for problems with expensive functions and few constraints.

Minimizes :math:`f(\\mathbf s)` subject to :math:`\\mathbf c_l\\le\\mathbf c(\\mathbf s)\\le\\mathbf c_u` and bounds. Each
iteration solves the quadratic model

.. math::

   \\min_{\\mathbf p}\\; \\mathbf g^T\\mathbf p + \\tfrac12\\mathbf p^TB\\,\\mathbf p,\\qquad
   \\mathbf c_l\\le\\mathbf c + A\\mathbf p\\le\\mathbf c_u,\\quad \\|\\mathbf p\\|_\\infty\\le\\Delta ,

with a damped BFGS matrix :math:`B` of the Lagrangian, and accepts the step if the merit function
:math:`f+\\mu\\sum(\\text{violation})` falls :cite:p:`nocedal2006`. If the constraints cannot be met inside the trust region,
they are first relaxed by the smallest total amount that can. A step that is rejected because the constraints are curved is
repeated once with a second-order correction.

What suits it to flow solutions:

* the trust region limits every change of the shape, so the next flow is close to the last one;
* a design whose flow or mesh fails (:class:`EvaluationError`) only shrinks the trust region;
* gradients are computed at accepted designs only, one per iteration.

The quadratic problem is solved as a least-distance problem with non-negative least squares :cite:p:`lawson1995`, a finite
active-set method. The linear programs use HiGHS through SciPy.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import linprog, nnls

__all__ = ["EvaluationError", "SQPIteration", "SQPResult", "SQPSettings", "minimize_sqp", "solve_qp"]


class EvaluationError(RuntimeError):
    """The functions cannot be evaluated at a point (no converged flow, inverted cells)."""


@dataclass(frozen=True)
class SQPSettings:
    """Controls of :func:`minimize_sqp`.

    Attributes
    ----------
    max_iterations : int
        Number of trial points after the first point.
    radius : float
        First trust-region radius (largest change of a variable).
    max_radius, min_radius : float
        Its limits; the run stops below the lower one.
    optimality_tol : float
        Converged if no step of at most 1 in every variable improves the linear model by more than this.
    objective_tol : float
        Converged if the quadratic model promises less than this, or three accepted steps in a row bring less.
    constraint_tol : float
        Largest violation of a constraint at a converged point.
    """

    max_iterations: int = 50
    radius: float = 0.2
    max_radius: float = 1.0
    min_radius: float = 1e-5
    optimality_tol: float = 1e-4
    objective_tol: float = 1e-6
    constraint_tol: float = 1e-5

    def __post_init__(self):
        if self.max_iterations < 0:
            raise ValueError("max_iterations must not be negative")
        if not 0.0 < self.min_radius < self.radius <= self.max_radius:
            raise ValueError("radii must satisfy 0 < min_radius < radius <= max_radius")
        if min(self.optimality_tol, self.objective_tol, self.constraint_tol) <= 0.0:
            raise ValueError("tolerances must be positive")


@dataclass(frozen=True)
class SQPIteration:
    """One trial point.

    Attributes
    ----------
    iteration : int
        0 for the first point.
    s : numpy.ndarray
        Variables of the trial point.
    objective : float
        Objective there (NaN if the evaluation failed).
    violation : float
        Largest violation of a constraint.
    optimality : float
        First-order measure at the current point (see :attr:`SQPSettings.optimality_tol`).
    radius : float
        Trust-region radius of the step.
    accepted : bool
        Whether the point became the current one.
    message : str
        Reason of a failed evaluation.
    """

    iteration: int
    s: np.ndarray
    objective: float
    violation: float
    optimality: float
    radius: float
    accepted: bool
    message: str = ""


@dataclass
class SQPResult:
    """Outcome of :func:`minimize_sqp`.

    Attributes
    ----------
    s : numpy.ndarray
        The last accepted point.
    objective : float
        Objective there.
    constraints : numpy.ndarray
        Constraint values there.
    multipliers : numpy.ndarray
        Lagrange multipliers :math:`\\partial f^*/\\partial c` (positive for an active lower limit).
    converged : bool
        Whether a tolerance was met.
    message : str
        Why the run stopped.
    history : list of SQPIteration
        All trial points.
    """

    s: np.ndarray
    objective: float
    constraints: np.ndarray
    multipliers: np.ndarray
    converged: bool
    message: str
    history: list[SQPIteration] = field(default_factory=list)


def solve_qp(B: np.ndarray, g: np.ndarray, C: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Minimize :math:`\\mathbf g^T\\mathbf p+\\frac12\\mathbf p^TB\\mathbf p` subject to :math:`C\\mathbf p\\ge\\mathbf h`.

    Parameters
    ----------
    B : numpy.ndarray
        Symmetric positive definite matrix.
    g : numpy.ndarray
        Gradient.
    C, h : numpy.ndarray
        Constraints, one per row; an equality is given as two rows.

    Returns
    -------
    p : numpy.ndarray
        The minimizer.
    multipliers : numpy.ndarray
        Non-negative multiplier of every row.

    Raises
    ------
    ValueError
        If the constraints have no solution.
    """
    L = np.linalg.cholesky(B)
    y0 = solve_triangular(L, g, lower=True)
    # y = L^T p + L^-1 g: the shortest y with G y >= b
    G = solve_triangular(L, C.T, lower=True).T
    b = h + G @ y0
    size = max(np.linalg.norm(b, np.inf), 1e-300)  # scale of y
    E = np.vstack([G.T, b[None] / size])
    f = np.zeros(len(g) + 1)
    f[-1] = 1.0
    u, rnorm = nnls(E, f, maxiter=50 * max(E.shape))
    r = E @ u - f
    if rnorm < 1e-12 or not r[-1] < 0.0:
        raise ValueError("the constraints of the quadratic problem have no solution")
    y = -size * r[:-1] / r[-1]
    return solve_triangular(L.T, y - y0, lower=False), -size * u / r[-1]


def _violations(c, lower, upper):
    return np.maximum(np.maximum(lower - c, c - upper), 0.0)


def minimize_sqp(values: Callable[[np.ndarray], tuple[float, np.ndarray]],
                 gradients: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]], s0: np.ndarray, bounds: np.ndarray,
                 constraint_bounds: np.ndarray, settings: SQPSettings | None = None,
                 callback: Callable[[SQPIteration], None] | None = None) -> SQPResult:
    """Minimize a function with bounds and inequality or equality constraints.

    Scale the problem first: variables so that a change of 1 is large for all of them, the objective and the
    constraints to order one.

    Parameters
    ----------
    values : callable
        ``values(s) -> (f, c)``; may raise :class:`EvaluationError` except at ``s0``.
    gradients : callable
        ``gradients(s) -> (g, A)`` with ``A`` of shape ``(len(c), len(s))``, called at accepted points, always the last
        point passed to ``values``.
    s0 : numpy.ndarray
        First point (moved into the bounds).
    bounds : numpy.ndarray
        ``(n, 2)`` limits of the variables.
    constraint_bounds : numpy.ndarray
        ``(m, 2)`` limits of the constraints, equal for an equality, infinite for none.
    settings : SQPSettings, optional
        Controls.
    callback : callable, optional
        Called with every :class:`SQPIteration`.

    Returns
    -------
    SQPResult
        The last accepted point.
    """
    st = settings or SQPSettings()
    lb, ub = np.asarray(bounds, dtype=float).reshape(-1, 2).T
    cl, cu = np.asarray(constraint_bounds, dtype=float).reshape(-1, 2).T
    low, up = np.isfinite(cl), np.isfinite(cu)
    s = np.clip(np.asarray(s0, dtype=float), lb, ub)
    n, m = len(s), len(cl)

    def rows(c, A):
        """Linearized constraints as ``C p >= h``."""
        return np.concatenate([A[low], -A[up]]), np.concatenate([(cl - c)[low], (c - cu)[up]])

    def step(objective, C, h, delta):
        """Limits of the step and the constraints relaxed so that they can be met inside them."""
        a, b = np.maximum(-delta, lb - s), np.minimum(delta, ub - s)
        t = np.zeros(len(h))
        if len(h):
            k = len(h)
            r = linprog(np.concatenate([np.zeros(n), np.ones(k)]), A_ub=-np.hstack([C, np.eye(k)]), b_ub=-h,
                        bounds=[*zip(a, b), *[(0.0, None)] * k], method="highs")
            if r.status != 0:
                raise RuntimeError(f"feasibility problem of the SQP step failed: {r.message}")
            t = np.maximum(h - C @ r.x[:n], 0.0)  # exact for the point found
            t[t > 0.0] += 1e-12
        if objective is None:
            return a, b, h - t
        r = linprog(objective, A_ub=-C if len(h) else None, b_ub=-(h - t) if len(h) else None, bounds=[*zip(a, b)],
                    method="highs")
        return max(-float(objective @ r.x), 0.0) if r.status == 0 else np.inf

    f, c = values(s)
    c = np.asarray(c, dtype=float).reshape(m)
    g, A = gradients(s)
    lam, mu, B, radius = np.zeros(m), 0.0, None, st.radius
    out = SQPResult(s, f, c, lam, False, f"{st.max_iterations} iterations")
    little = 0

    def record(it, point, value, viol, chi, r, ok, message=""):
        out.history.append(SQPIteration(it, point, float(value), float(viol), chi, r, ok, message))
        if callback is not None:
            callback(out.history[-1])

    count = 0
    while True:
        C, h = rows(c, A)
        viol = _violations(c, cl, cu)
        worst = float(viol.max(initial=0.0))
        chi = step(g, C, h, 1.0)
        if not out.history:
            record(0, s, f, worst, chi, radius, True)
        feasible = worst <= st.constraint_tol
        if feasible and chi <= st.optimality_tol:
            out.converged, out.message = True, "optimality tolerance met"
            break
        if feasible and little >= 3:
            out.converged, out.message = True, "three steps in a row below the objective tolerance"
            break
        if radius < st.min_radius:
            out.message = "trust region below its minimum"
            break
        if count >= st.max_iterations:
            break
        if B is None:  # the first unconstrained step reaches the trust region
            B = np.eye(n) * max(np.max(np.abs(g)), 1e-12) / radius
        a, b, hr = step(None, C, h, radius)
        p, lagrange = solve_qp(B, g, np.vstack([C, np.eye(n), -np.eye(n)]), np.concatenate([hr, a, -b]))
        p = np.clip(p, a, b)
        lam = np.zeros(m)
        lam[low] += lagrange[: low.sum()]
        lam[up] -= lagrange[low.sum(): low.sum() + up.sum()]
        gain_f = -float(g @ p + 0.5 * p @ B @ p)
        gain_c = float(viol.sum() - _violations(c + A @ p, cl, cu).sum())
        # at least one (the problem is scaled), above the multipliers, and large enough for the model of the merit function to fall; a large value from the
        # first iterations is forgotten, as it would force the steps to follow curved constraints closely
        need = max(1.0, 1.2 * float(np.max(np.abs(lam), initial=0.0)))
        if gain_c > 1e-12:
            need = max(need, -2.0 * gain_f / gain_c)
        mu = max(need, 0.5 * (mu + need))
        predicted = gain_f + mu * gain_c
        if feasible and predicted <= st.objective_tol and np.max(np.abs(p)) < 0.99 * radius:
            out.converged, out.message = True, "the model promises less than the objective tolerance"
            break
        length = float(np.max(np.abs(p)))

        def attempt(q):
            """Evaluate a step: value, constraints, violations and the fall of the merit function over the prediction."""
            fq, cq = values(s + q)
            cq = np.asarray(cq, dtype=float).reshape(m)
            vq = _violations(cq, cl, cu)
            actual = f - fq + mu * float(viol.sum() - vq.sum())
            return fq, cq, vq, actual, (actual / predicted if predicted > 0.0 else -1.0)

        count += 1
        try:
            fn, cn, vn, actual, ratio = attempt(p)
        except EvaluationError as exc:
            record(count, s + p, np.nan, np.nan, chi, radius, False, str(exc))
            radius = 0.25 * length
            continue
        if ratio <= 1e-4 and vn.sum() > viol.sum() and count < st.max_iterations:
            # rejected because the constraints are curved: repeat the step with their values at the trial point
            record(count, s + p, fn, vn.max(), chi, radius, False)
            hc = np.concatenate([(cl - cn + A @ p)[low], (cn - A @ p - cu)[up]])
            try:
                q, _ = solve_qp(B, g, np.vstack([C, np.eye(n), -np.eye(n)]), np.concatenate([hc, a, -b]))
                q = np.clip(q, a, b)
                count += 1
                fn, cn, vn, actual, ratio = attempt(q)
                p = q
            except (ValueError, EvaluationError):  # no correction inside the trust region, or no flow there
                radius = 0.25 * length
                continue
        trial, ok = s + p, ratio > 1e-4
        record(count, trial, fn, vn.max(initial=0.0), chi, radius, ok)
        if ratio < 0.25:
            radius = 0.5 * length if ok else 0.25 * length
        elif ratio > 0.75 and length > 0.99 * radius:
            radius = min(2.0 * radius, st.max_radius)
        if not ok:
            continue
        gn, An = gradients(trial)
        # damped BFGS update with the gradient of the Lagrangian f - lam . c
        y = (gn - lam @ An) - (g - lam @ A)
        Bp = B @ p
        pBp, py = float(p @ Bp), float(p @ y)
        if len([q for q in out.history if q.accepted]) == 2 and py > 0.0:
            B = np.eye(n) * float(y @ y) / py  # scale of the first update
            Bp = B @ p
            pBp = float(p @ Bp)
        if py < 0.2 * pBp:
            t = 0.8 * pBp / (pBp - py)
            y = t * y + (1.0 - t) * Bp
            py = float(p @ y)
        B = B - np.outer(Bp, Bp) / pBp + np.outer(y, y) / py
        B = 0.5 * (B + B.T)
        little = little + 1 if actual < st.objective_tol else 0
        s, f, c, g, A = trial, fn, cn, gn, An
        out.s, out.objective, out.constraints, out.multipliers = s, f, c, lam
    return out
