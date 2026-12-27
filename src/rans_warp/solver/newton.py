"""Newton's method without a time term, for states close to the solution.

After a small change of the shape or the flow conditions the previous solution is a good start, and Newton's method with the
exact Jacobian (:class:`~rans_warp.solver.linearized.LinearizedSolver`) needs a few steps where pseudo-time stepping
would raise the CFL number again. There is no globalization beyond a line search: from a free stream, use
:func:`rans_warp.solver.ptc.solve_ptc`.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import warp as wp

from rans_warp.discretization.distributed import DistributedDiscretization
from rans_warp.solver.linearized import LinearizedSettings, LinearizedSolver
from rans_warp.types import vec6d

__all__ = ["NewtonResult", "nodal_vector", "residual_norm", "solve_newton"]

_ROUNDOFF_FACTOR = 10.0  # converged states of RAE 2822 (SA-neg, y+ < 1) stop at 1.1 times the change by the last digits


@dataclass
class NewtonResult:
    """Outcome of :func:`solve_newton`.

    Attributes
    ----------
    U : numpy.ndarray
        Final state, ``(n_nodes, 6)``, global numbering.
    residual : float
        Norm of its residual, as in :func:`~rans_warp.solver.ptc.solve_ptc`: the turbulence equation is divided by
        ``turbulence_scale``.
    converged : bool
        Whether the target was met or the residual is down to round-off.
    steps, vectors : int
        Newton steps and Krylov vectors.
    roundoff : bool
        Whether the residual stopped above the target because of round-off: the last step did not halve it, and changes of the
        state in its last digit change it by a similar amount.
    """

    U: np.ndarray
    residual: float
    converged: bool
    steps: int = 0
    vectors: int = 0
    roundoff: bool = False


def nodal_vector(disc, values: np.ndarray):
    """Nodal values in global numbering as a vector of the discretization.

    Parameters
    ----------
    disc : EulerDiscretization or DistributedDiscretization
        The discretization.
    values : numpy.ndarray
        ``(n_nodes, 6)``.

    Returns
    -------
    warp.array or DistributedVector
        The vector.
    """
    if isinstance(disc, DistributedDiscretization):
        return disc.from_global(values)
    return wp.array(values, dtype=vec6d, device=disc.device)


def residual_norm(R: np.ndarray, turbulence_scale: float = 1.0) -> float:
    """Norm of a residual as :func:`~rans_warp.solver.ptc.solve_ptc` measures it, for comparison with its first residual.

    Parameters
    ----------
    R : numpy.ndarray
        ``(n_nodes, 6)``.
    turbulence_scale : float, optional
        The turbulence equation is divided by it.

    Returns
    -------
    float
        The norm.
    """
    return float(np.linalg.norm(R * np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0 / turbulence_scale])))


def _stop_at_roundoff(disc, out: NewtonResult, R: np.ndarray, scale: float, say) -> bool:
    """Accept a state whose residual is similar to its change if every value of the state changes within its last digit."""
    V = out.U * (1.0 + np.finfo(float).eps * np.random.default_rng(0).uniform(-1.0, 1.0, out.U.shape))
    noise = residual_norm(disc.residual(nodal_vector(disc, V)).numpy() - R, scale)
    if out.residual <= _ROUNDOFF_FACTOR * noise:
        say(f"    round-off reached: residual {out.residual:.2e}, last digits of the state {noise:.2e}")
        out.converged = out.roundoff = True
    return out.roundoff


def solve_newton(disc, U: np.ndarray, target: float, settings: LinearizedSettings | None = None, max_steps: int = 12,
                 min_relaxation: float = 1e-3, log: Callable[[str], None] | None = None) -> NewtonResult:
    """Newton's method from a nearby state.

    It stops at the target or where round-off keeps the residual from falling further. A target below round-off is thus
    allowed and gives the most accurate state.

    Parameters
    ----------
    disc : EulerDiscretization or DistributedDiscretization
        The discretization. The exact Jacobian must fit on its pattern
        (:attr:`~rans_warp.solver.linearized.LinearizedSolver.exact_matrix`).
    U : numpy.ndarray
        Start, ``(n_nodes, 6)`` in global numbering.
    target : float
        Residual norm to reach (see :attr:`NewtonResult.residual`).
    settings : LinearizedSettings, optional
        Controls of the linear solver.
    max_steps : int, optional
        Largest number of steps.
    min_relaxation : float, optional
        The step is halved until the residual falls; below this factor the method gives up.
    log : callable, optional
        Receives one line per step.

    Returns
    -------
    NewtonResult
        The best state found.

    Raises
    ------
    ValueError
        If the exact Jacobian is not available.
    """
    st = settings or LinearizedSettings()
    say = log or (lambda s: None)
    U, R = U.copy(), disc.residual(nodal_vector(disc, U)).numpy()
    norm = residual_norm(R, st.turbulence_scale)
    out, stagnant = NewtonResult(U, norm, False), False
    for k in range(max_steps + 1):
        out.converged = out.residual <= target
        if out.converged or not np.isfinite(out.residual):
            break
        if (stagnant and _stop_at_roundoff(disc, out, R, st.turbulence_scale, say)) or k == max_steps:
            break
        t0 = time.perf_counter()
        x, r = LinearizedSolver(disc, nodal_vector(disc, out.U), st).solve(nodal_vector(disc, -R))
        x, a = x.numpy(), 1.0
        out.vectors += r.iterations
        while True:  # the residual must fall
            V = out.U + a * x
            Rn = disc.residual(nodal_vector(disc, V)).numpy()
            norm = residual_norm(Rn, st.turbulence_scale)
            if norm < out.residual:
                break
            a *= 0.5
            if a < min_relaxation:
                if not _stop_at_roundoff(disc, out, R, st.turbulence_scale, say):
                    say(f"    step {k + 1}: no decrease from {out.residual:.2e}")
                return out
        say(f"    step {k + 1}: residual {out.residual:.2e} -> {norm:.2e}, {r.iterations} vectors, "
            f"relaxation {a:.3g}, {time.perf_counter() - t0:.0f} s")
        stagnant = norm > 0.5 * out.residual
        out.U, out.residual, out.steps, R = V, norm, k + 1, Rn
    return out
