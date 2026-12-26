"""Second-order backward differences on a moving mesh: the reference for the linearized frequency domain.

This is a verification tool, not the production unsteady solver (which is postponed, see the roadmap). It advances

.. math::

   R\\big(X^{n+1}, \\dot U^{n+1}, \\mathbf x^{n+1}, \\mathbf w^{n+1}\\big) = 0, \\qquad
   \\dot U^{n+1} = \\frac{3U^{n+1} - 4U^n + U^{n-1}}{2\\Delta t}, \\qquad
   \\mathbf w^{n+1} = \\frac{3\\mathbf x^{n+1} - 4\\mathbf x^n + \\mathbf x^{n-1}}{2\\Delta t},

with the residual of :mod:`rans_warp.discretization.unsteady`, the conservative state at the nodes and prescribed node positions. The equations
of every step are solved by Newton's method with a matrix :math:`J + \\tfrac{3}{2\\Delta t}M` that is kept from step to
step while it converges fast. For small motions one factorization serves the whole run.

For :math:`e^{i\\omega t}` the difference formula is a multiplication by :func:`bdf2_symbol` instead of :math:`i\\omega`. A
linearized solution with that factor is the exact periodic solution of these equations in the limit of small amplitudes,
so the two can be compared without the error of the time step.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from rans_warp.discretization.unsteady import unsteady_residual
from rans_warp.post.forces import ForceCoefficients, ReferenceValues, moving_force_coefficients
from rans_warp.solver.linearized import LinearizedSettings, LinearizedSolver
from rans_warp.solver.newton import nodal_vector

__all__ = ["BDF2Result", "bdf2_symbol", "harmonic", "solve_bdf2"]


@dataclass
class BDF2Result:
    """Outcome of :func:`solve_bdf2`.

    Attributes
    ----------
    times : numpy.ndarray
        Time after every step.
    forces : list of ForceCoefficients
        Coefficients after every step.
    U, previous : numpy.ndarray
        Nodal unknowns ``(n_nodes, 6)`` at the last two time levels.
    converged : bool
        Whether every step met its tolerance or was accepted as stalled.
    residuals : list of float
        Final residual norm of every step.
    iterations, factorizations : int
        Newton iterations and matrices in total.
    stalled : dict of int to float
        Steps (from 1) accepted with ``stall_tol``, and their residual relative to that of the extrapolated state.
    """

    times: np.ndarray
    forces: list[ForceCoefficients]
    U: np.ndarray
    previous: np.ndarray
    converged: bool
    residuals: list[float] = field(default_factory=list)
    iterations: int = 0
    factorizations: int = 0
    stalled: dict[int, float] = field(default_factory=dict)

    def coefficient(self, name: str) -> np.ndarray:
        """History of one coefficient of :data:`rans_warp.post.forces.COEFFICIENTS`."""
        return np.array([getattr(f, name) for f in self.forces])


def bdf2_symbol(omega: float, dt: float) -> complex:
    """Factor :math:`s` that the second-order backward difference puts in place of :math:`i\\omega`.

    Parameters
    ----------
    omega : float
        Angular frequency.
    dt : float
        Time step.

    Returns
    -------
    complex
        :math:`(3 - 4e^{-i\\omega\\Delta t} + e^{-2i\\omega\\Delta t})/(2\\Delta t) = i\\omega + O(\\Delta t^2)`.
    """
    z = np.exp(-1j * omega * dt)
    return complex((3.0 - 4.0 * z + z * z) / (2.0 * dt))


def harmonic(values: np.ndarray, phase: np.ndarray, order: int = 1) -> complex:
    """Fourier coefficient of a periodic signal.

    Parameters
    ----------
    values : numpy.ndarray
        Equally spaced samples over whole periods (first axis).
    phase : numpy.ndarray
        :math:`\\omega t` of the samples.
    order : int, optional
        Harmonic :math:`k`.

    Returns
    -------
    complex
        :math:`\\hat c` in :math:`c(t) = \\operatorname{Re}(\\hat c\\,e^{ik\\omega t})` (the mean for ``order=0``).
    """
    values = np.asarray(values)
    c = np.tensordot(np.exp(-1j * order * np.asarray(phase)), values, axes=(0, 0)) / len(phase)
    return c if order == 0 else 2.0 * c


def solve_bdf2(disc, U: np.ndarray, motion: Callable[[float], np.ndarray], dt: float, steps: int,
               settings: LinearizedSettings | None = None, reference: ReferenceValues | None = None,
               moment_center: Callable[[float], np.ndarray] | None = None, previous: np.ndarray | None = None,
               tol: float = 1e-8, atol: float = 0.0, max_iterations: int = 30, stall_tol: float = 0.0, wall_distance=None,
               log: Callable[[str], None] | None = None) -> BDF2Result:
    """Advance the flow on a mesh with prescribed motion, from :math:`t = 0`.

    Parameters
    ----------
    disc : EulerDiscretization or DistributedDiscretization
        The discretization, on the mesh at rest. The exact Jacobian must fit on its pattern.
    U : numpy.ndarray
        Nodal unknowns at :math:`t = 0`, ``(n_nodes, 6)``, global numbering.
    motion : callable
        ``motion(t)`` returns the node positions ``(n_nodes, 3)``, also at :math:`t = -\\Delta t`.
    dt : float
        Time step, in grid units over the free-stream speed of sound.
    steps : int
        Number of steps.
    settings : LinearizedSettings, optional
        Controls of the linear solver.
    reference : ReferenceValues, optional
        Reference values of the coefficients.
    moment_center : callable, optional
        ``moment_center(t)`` replaces the fixed moment center of ``reference``.
    previous : numpy.ndarray, optional
        Unknowns at :math:`t = -\\Delta t` (default: ``U``, a flow that was steady until then).
    tol, atol : float, optional
        A step is converged when the residual norm has fallen by ``tol`` from that of the extrapolated state, or below ``atol``.
    max_iterations : int, optional
        Largest number of Newton iterations per step.
    stall_tol : float, optional
        A step that misses ``tol`` is accepted, and listed in :attr:`BDF2Result.stalled`, if its residual has fallen by this
        factor (default: never). SA without :math:`f_{t2}` has steps in its residual that no iteration gets below.
    wall_distance : callable, optional
        ``wall_distance(coords)`` for deforming meshes with a turbulence model (default: unchanged, right for rigid motion).
    log : callable, optional
        Receives one line per step.

    Returns
    -------
    BDF2Result
        Force history and final states. Stops at the first step that does not converge.
    """
    st = settings or LinearizedSettings(linear_tol=1e-4)
    say = log or (lambda s: None)
    ref = reference or ReferenceValues()
    scale = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0 / st.turbulence_scale])
    X1, X0 = (np.array(a, dtype=np.float64) for a in (U, U if previous is None else previous))
    x1, x0 = motion(0.0), motion(-dt)
    out = BDF2Result(np.zeros(0), [], X1, X0, True)
    solver, times = None, []
    for n in range(steps):
        t = (n + 1) * dt
        x2 = motion(t)
        w = (3.0 * x2 - 4.0 * x1 + x0) / (2.0 * dt)
        wd = None if wall_distance is None else wall_distance(x2)
        history = (-4.0 * disc.conservative(X1) + disc.conservative(X0)) / (2.0 * dt)

        def residual(X, strong=True, x2=x2, w=w, wd=wd, history=history):
            rate = nodal_vector(disc, 1.5 / dt * disc.conservative(X) + history)
            return unsteady_residual(disc, nodal_vector(disc, X), rate, w, x2, wd, strong).numpy()

        X = 2.0 * X1 - X0
        R = residual(X)
        first = norm = float(np.linalg.norm(R * scale))
        its, fresh = 0, False  # fresh: the matrix is of the current iterate
        while norm > max(tol * first, atol) and its < max_iterations and math.isfinite(norm):
            if solver is None:
                # the mesh velocity and the displacement are left out: the state must be right, not the matrix
                solver = LinearizedSolver(disc, nodal_vector(disc, X), st, shift=1.5 / dt)
                out.factorizations += 1
                fresh = True
            dX, _ = solver.solve(nodal_vector(disc, -R))
            Y = X + dX.numpy()
            Rn = residual(Y)
            new = float(np.linalg.norm(Rn * scale))
            its += 1
            if not new < norm:
                if fresh:  # round-off, or no convergence
                    break
                solver = None
                continue
            if new > 0.2 * norm and not fresh:
                solver = None
            fresh = False
            X, R, norm = Y, Rn, new
        out.converged = norm <= max(tol * first, atol) or norm <= 1e-13 * math.sqrt(X.size)
        note = ""
        if not out.converged and norm <= stall_tol * first:
            out.converged, out.stalled[n + 1], note = True, norm / first, " (stalled)"
        out.iterations += its
        out.residuals.append(norm)
        r = ref if moment_center is None else replace(ref, moment_center=tuple(moment_center(t)))
        out.forces.append(moving_force_coefficients(disc, nodal_vector(disc, X), residual(X, strong=False), x2, r))
        times.append(t)
        f = out.forces[-1]
        say(f"step {n + 1}: t {t:.4g}, {its} iterations, residual {first:.1e} -> {norm:.1e}{note}, CL {f.CL:.8g}, "
            f"CD {f.CD:.8g}, CM {f.CM:.8g}")
        X0, X1, x0, x1 = X1, X, x1, x2
        if not out.converged:
            say(f"step {n + 1} did not converge")
            break
    out.times, out.U, out.previous = np.array(times), X1, X0
    return out
