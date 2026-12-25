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

__all__ = ["NewtonResult", "nodal_vector", "solve_newton"]


@dataclass
class NewtonResult:
    """Outcome of :func:`solve_newton`.

    Attributes
    ----------
    U : numpy.ndarray
        Final state, ``(n_nodes, 6)``, global numbering.
    residual : float
        Euclidean norm of its residual.
    converged : bool
        Whether the target was met.
    steps, vectors : int
        Newton steps and Krylov vectors.
    """

    U: np.ndarray
    residual: float
    converged: bool
    steps: int = 0
    vectors: int = 0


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


def solve_newton(disc, U: np.ndarray, target: float, settings: LinearizedSettings | None = None, max_steps: int = 12,
                 min_relaxation: float = 1e-3, log: Callable[[str], None] | None = None) -> NewtonResult:
    """Newton's method from a nearby state.

    Parameters
    ----------
    disc : EulerDiscretization or DistributedDiscretization
        The discretization. The exact Jacobian must fit on its pattern
        (:attr:`~rans_warp.solver.linearized.LinearizedSolver.exact_matrix`).
    U : numpy.ndarray
        Start, ``(n_nodes, 6)`` in global numbering.
    target : float
        Residual norm to reach.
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
    w = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0 / st.turbulence_scale])
    U, R = U.copy(), disc.residual(nodal_vector(disc, U)).numpy()
    out = NewtonResult(U, float(np.linalg.norm(R)), False)
    for k in range(max_steps + 1):
        out.converged = out.residual <= target
        if out.converged or k == max_steps or not np.isfinite(out.residual):
            break
        t0 = time.perf_counter()
        x, r = LinearizedSolver(disc, nodal_vector(disc, out.U), st).solve(nodal_vector(disc, -R))
        x, a = x.numpy(), 1.0
        out.vectors += r.iterations
        while True:  # the residual must fall, in the norm of the linear solver
            V = out.U + a * x
            Rn = disc.residual(nodal_vector(disc, V)).numpy()
            if np.linalg.norm(Rn * w) < np.linalg.norm(R * w):
                break
            a *= 0.5
            if a < min_relaxation:
                say(f"    step {k + 1}: no decrease from {out.residual:.2e}")
                return out
        norm = float(np.linalg.norm(Rn))
        say(f"    step {k + 1}: residual {out.residual:.2e} -> {norm:.2e}, {r.iterations} vectors, "
            f"relaxation {a:.3g}, {time.perf_counter() - t0:.0f} s")
        out.U, out.residual, out.steps, R = V, norm, k + 1, Rn
    return out
