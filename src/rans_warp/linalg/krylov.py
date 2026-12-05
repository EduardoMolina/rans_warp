"""Krylov solvers.

On a single device the solver is Warp's restarted, right-preconditioned
GMRES (:func:`warp.optim.linear.gmres`) with one of Warp's preconditioners
(:func:`warp.optim.linear.preconditioner`). A distributed GMRES for several
GPUs is planned (milestone M7).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import warp as wp
import warp.sparse as wps
from warp.optim.linear import gmres, preconditioner

__all__ = ["KrylovResult", "solve_gmres"]


@dataclass
class KrylovResult:
    """Outcome of a Krylov solve.

    Attributes
    ----------
    iterations : int
        Iterations performed.
    residual : float
        Final residual norm :math:`\\|b - Ax\\|` (as estimated by the solver).
    target : float
        Absolute tolerance the solver aimed for.
    converged : bool
        ``residual <= target``.
    """

    iterations: int
    residual: float
    target: float

    @property
    def converged(self) -> bool:
        """bool: Whether the requested tolerance was reached."""
        return bool(self.residual <= self.target)


def solve_gmres(
    A: wps.BsrMatrix,
    b: wp.array,
    x: wp.array | None = None,
    tol: float = 1e-10,
    atol: float = 0.0,
    restart: int = 50,
    maxiter: int = 1000,
    precond: str = "diag",
) -> tuple[wp.array, KrylovResult]:
    """Solve :math:`Ax = b` with preconditioned GMRES on one device.

    Parameters
    ----------
    A : warp.sparse.BsrMatrix
        System matrix.
    b : warp.array
        Right-hand side.
    x : warp.array, optional
        Initial guess, overwritten with the solution (zeros if omitted).
    tol : float, optional
        Relative tolerance on :math:`\\|b - Ax\\| / \\|b\\|`.
    atol : float, optional
        Absolute tolerance (the larger of ``atol`` and ``tol * |b|`` is used).
    restart : int, optional
        Krylov subspace size before restarting.
    maxiter : int, optional
        Maximum number of iterations.
    precond : {"diag", "diag_abs", "block_jacobi_direct", "id"}, optional
        Warp preconditioner type (``"id"`` for none).

    Returns
    -------
    x : warp.array
        The solution.
    result : KrylovResult
        Iteration count and residual.
    """
    if x is None:
        x = wp.zeros_like(b)
    M = None if precond == "id" else preconditioner(A, precond)
    iters, resid, target = gmres(
        A, b, x, tol=tol, atol=atol, restart=restart, maxiter=maxiter, M=M, check_every=restart,
        use_cuda_graph=False,
    )
    return x, KrylovResult(int(iters), float(np.asarray(resid)), float(np.asarray(target)))
