"""Krylov solvers.

The default solver is our restarted **flexible GMRES** (:func:`fgmres`), built
from Warp primitives: the operator's matrix-vector product,
:func:`~rans_warp.linalg.reductions.inner_product` and :func:`warp.fem.linalg.array_axpy`, with the
small Hessenberg least-squares problem solved on the host by Givens rotations.
Arnoldi uses classical Gram-Schmidt with one reorthogonalization
(:meth:`VectorSpace.orthonormalize`), which keeps the basis orthogonal to
round-off and needs two device-to-host copies per iteration; modified
Gram-Schmidt needs one per basis vector. The preconditioned directions
:math:`z_j = M v_j` are stored, so the preconditioner may change from one
iteration to the next (variable preconditioners such as inner iterations). An
operator marked as linear (:func:`mark_linear`) does not change, and
:math:`\\sum_j y_j M v_j = M \\sum_j y_j v_j`: the directions are then not
stored, which halves the memory of the solver for one more application of the
preconditioner per restart cycle.

Warp's own GMRES (:func:`warp.optim.linear.gmres`) remains available with
``method="warp"``. It always runs whole restart cycles, and its tile kernels
are slow on the CPU device; on GPUs both solvers are usable. The Arnoldi loop
(:func:`fgmres_core`) only uses the operations of a :class:`VectorSpace`, so the
distributed solver of :mod:`rans_warp.linalg.distributed` runs the same code on
vectors split over partitions (milestone M7), and :class:`ComplexSpace` makes it
solve complex systems with real arrays (milestone M15).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import warp as wp
from warp.fem.linalg import array_axpy
from warp.optim.linear import LinearOperator, aslinearoperator, gmres, preconditioner

from rans_warp.linalg.block_vectors import Basis, read_sums
from rans_warp.linalg.reductions import inner_product

__all__ = ["LOCAL_SPACE", "ComplexSpace", "ComplexVector", "KrylovResult", "VectorSpace", "fgmres", "fgmres_core",
           "is_linear", "mark_linear", "solve_gmres"]


@dataclass
class KrylovResult:
    """Outcome of a Krylov solve.

    Attributes
    ----------
    iterations : int
        Iterations performed.
    residual : float
        Final residual norm :math:`\\|b - Ax\\|`.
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


def _as_operator(A) -> LinearOperator:
    return A if isinstance(A, LinearOperator) else aslinearoperator(A)


def mark_linear(M):
    """Declare that a preconditioner is the same linear map at every application.

    :func:`fgmres_core` then keeps one set of Krylov vectors instead of two, and checks
    that this costs no accuracy. Do not mark an operator that depends on its input in
    another way (inner iterations with a stopping test) or changes during a solve: the
    solver would recompute updates in vain, and the solution could be wrong.

    Parameters
    ----------
    M : object
        Operator with ``matvec(x, y, z, alpha, beta)``.

    Returns
    -------
    object
        ``M``, with the attribute ``is_linear`` set.
    """
    M.is_linear = True
    return M


def is_linear(M) -> bool:
    """Whether a preconditioner was declared linear (:func:`mark_linear`); ``False`` if it does not say."""
    return bool(getattr(M, "is_linear", False))


def fgmres(
    A,
    b: wp.array,
    x: wp.array,
    M=None,
    tol: float = 1e-10,
    atol: float = 0.0,
    restart: int = 30,
    maxiter: int = 1000,
) -> KrylovResult:
    """Restarted flexible GMRES (right preconditioning), in place on ``x``.

    Parameters
    ----------
    A : warp.sparse.BsrMatrix or warp.optim.linear.LinearOperator
        System matrix or matrix-free operator.
    b : warp.array
        Right-hand side.
    x : warp.array
        Initial guess, overwritten with the solution.
    M : warp.optim.linear.LinearOperator, optional
        Preconditioner (applied as :math:`z = M v`). It may vary between calls, for
        a second set of ``restart`` vectors, unless it is marked with :func:`mark_linear`.
    tol : float, optional
        Relative tolerance on :math:`\\|b - Ax\\| / \\|b\\|`.
    atol : float, optional
        Absolute tolerance (the larger of the two is used).
    restart : int, optional
        Krylov subspace size before restarting.
    maxiter : int, optional
        Maximum total number of iterations.

    Returns
    -------
    KrylovResult
        Iterations and the true final residual.
    """
    return fgmres_core(_as_operator(A), b, x, M, tol, atol, restart, maxiter, LOCAL_SPACE)


class VectorSpace:
    """Vector operations used by :func:`fgmres_core`.

    The default implementation acts on single-device Warp arrays; the
    distributed solver (:mod:`rans_warp.linalg.distributed`) supplies one for
    vectors split over partitions.
    """

    #: Type of the inner products: ``float`` or ``complex``.
    scalar = float

    def zeros_like(self, v):
        """A zero vector shaped like ``v``."""
        return wp.zeros_like(v)

    def empty_like(self, v):
        """An uninitialized vector shaped like ``v``."""
        return wp.empty_like(v)

    def copy(self, dst, src) -> None:
        """``dst = src``."""
        wp.copy(dst, src)

    def inner(self, a, b) -> float:
        """Euclidean inner product."""
        return float(inner_product(a, b))

    def norm(self, v) -> float:
        """Euclidean norm."""
        return math.sqrt(max(self.inner(v, v), 0.0))

    def axpy(self, x, y, alpha: float, beta: float) -> None:
        """``y = alpha x + beta y``."""
        array_axpy(x, y, alpha, beta)

    # -- many vectors at once ------------------------------------------------
    def basis(self, v, m: int):
        """``m`` zero vectors shaped like ``v`` (``basis[i]``) in the storage that the next operations need."""
        return Basis([v], m, lambda parts: parts[0])

    def _parts(self, v) -> list[wp.array]:
        """Local arrays of a vector."""
        return [v]

    @property
    def batched(self) -> bool:
        """bool: Whether :meth:`inner` is the Euclidean product, which the basis computes for many vectors at once."""
        return type(self).inner is VectorSpace.inner

    def dots(self, V, w, k: int) -> np.ndarray:
        """Inner products :meth:`inner` of ``w`` with the first ``k`` vectors of the basis ``V``.

        One by one if a subclass has an inner product of its own (not :attr:`batched`).
        """
        if not self.batched:
            return np.array([self.inner(w, V[i]) for i in range(k)], dtype=self.scalar)
        return read_sums(V.launch_dots(self._parts(w), k))

    def subtract(self, V, k: int, h: np.ndarray, w, scale: float = 1.0) -> None:
        """``w = scale (w - sum_i h[i] V[i])`` over the first ``k`` vectors."""
        V.subtract(k, h, self._parts(w), scale)

    def orthonormalize(self, V, k: int) -> tuple[np.ndarray, float]:
        """Orthogonalize ``V[k]`` against ``V[0], ..., V[k - 1]`` and normalize it, in place.

        Classical Gram-Schmidt, applied twice: the second pass removes what cancellation left in the first, and
        the basis is then orthogonal to round-off :cite:p:`giraud2005`. The norm comes with the inner products of the
        second pass, unless the vector lies almost in the span of the others and the difference would lose digits.

        Parameters
        ----------
        V : Basis
            The basis (:meth:`basis`); the first ``k`` vectors are orthonormal.
        k : int
            Index of the new vector (at least 1).

        Returns
        -------
        h : numpy.ndarray
            Its ``k`` components along the previous vectors.
        norm : float
            Norm of the rest (0: the vector is in their span and is not normalized).
        """
        w = V[k]
        h = self.dots(V, w, k)
        self.subtract(V, k, h, w)
        d = self.dots(V, w, k + 1)
        dh, ww = d[:k], float(d[k].real)
        rest = ww - float(np.sum(np.abs(dh) ** 2))
        if rest > 0.5 * ww:
            norm = math.sqrt(rest)
            self.subtract(V, k, dh, w, 1.0 / norm)
        else:
            self.subtract(V, k, dh, w)
            norm = self.norm(w)
            if norm > 0.0:
                self.axpy(w, w, 0.0, 1.0 / norm)
        return h + dh, norm


#: Vector operations on one device.
LOCAL_SPACE = VectorSpace()


@dataclass
class ComplexVector:
    """A complex vector as two real ones.

    Attributes
    ----------
    re, im : warp.array or DistributedVector
        Real and imaginary part.
    """

    re: object
    im: object


class ComplexSpace(VectorSpace):
    """Complex vectors over a real vector space.

    Parameters
    ----------
    real : VectorSpace or DistributedLayout
        Operations on the real and imaginary parts.
    """

    scalar = complex

    def __init__(self, real=LOCAL_SPACE):
        self.real = real

    def zeros_like(self, v: ComplexVector) -> ComplexVector:
        return ComplexVector(self.real.zeros_like(v.re), self.real.zeros_like(v.im))

    def empty_like(self, v: ComplexVector) -> ComplexVector:
        return ComplexVector(self.real.empty_like(v.re), self.real.empty_like(v.im))

    def copy(self, dst: ComplexVector, src: ComplexVector) -> None:
        self.real.copy(dst.re, src.re)
        self.real.copy(dst.im, src.im)

    def inner(self, a: ComplexVector, b: ComplexVector) -> complex:
        """Inner product :math:`\\sum_i a_i\\bar b_i`."""
        r = self.real
        return complex(r.inner(a.re, b.re) + r.inner(a.im, b.im), r.inner(a.im, b.re) - r.inner(a.re, b.im))

    def norm(self, v: ComplexVector) -> float:
        return math.sqrt(max(self.real.inner(v.re, v.re) + self.real.inner(v.im, v.im), 0.0))

    def axpy(self, x: ComplexVector, y: ComplexVector, alpha: complex, beta: float) -> None:
        """``y = alpha x + beta y`` with real ``beta``; ``x`` may be ``y`` for real ``alpha``."""
        alpha = complex(alpha)
        self.real.axpy(x.re, y.re, alpha.real, beta)
        self.real.axpy(x.im, y.im, alpha.real, beta)
        if alpha.imag != 0.0:
            self.real.axpy(x.im, y.re, -alpha.imag, 1.0)
            self.real.axpy(x.re, y.im, alpha.imag, 1.0)

    def basis(self, v: ComplexVector, m: int) -> _ComplexBasis:
        return _ComplexBasis(self.real.basis(v.re, m), self.real.basis(v.im, m))

    @property
    def batched(self) -> bool:
        return self.real.batched and type(self).inner is ComplexSpace.inner

    def dots(self, V: _ComplexBasis, w: ComplexVector, k: int) -> np.ndarray:
        if not self.batched:
            return super().dots(V, w, k)
        re, im = self.real._parts(w.re), self.real._parts(w.im)
        # start all four before the first is read
        rr, ii = V.re.launch_dots(re, k, 0), V.im.launch_dots(im, k, 0)
        ri, ir = V.re.launch_dots(im, k, 1), V.im.launch_dots(re, k, 1)
        return read_sums(rr) + read_sums(ii) + 1j * (read_sums(ri) - read_sums(ir))

    def subtract(self, V: _ComplexBasis, k: int, h: np.ndarray, w: ComplexVector, scale: float = 1.0) -> None:
        r = self.real
        r.subtract(V.re, k, h.real, w.re)
        r.subtract(V.im, k, -h.imag, w.re, scale)
        r.subtract(V.im, k, h.real, w.im)
        r.subtract(V.re, k, h.imag, w.im, scale)


class _ComplexBasis:
    """Real and imaginary parts of the vectors of a basis, as two real bases."""

    def __init__(self, re, im):
        self.re, self.im = re, im

    def __getitem__(self, i: int) -> ComplexVector:
        return ComplexVector(self.re[i], self.im[i])


#: One set of Krylov vectors: the update of a cycle is recomputed vector by vector if its residual exceeds
#: that of the least-squares problem by this factor.
ONE_SET_SLACK = 1.01


def fgmres_core(op, b, x, M, tol: float, atol: float, restart: int, maxiter: int, space: VectorSpace) -> KrylovResult:
    """Restarted flexible GMRES on any vector space (see :func:`fgmres`).

    With a preconditioner marked by :func:`mark_linear` the update of a cycle is
    :math:`M(Vy)` instead of :math:`\\sum_j y_j M v_j`, whose terms are then not stored. In
    floating point the two differ if :math:`M` amplifies some vectors strongly (an
    unstable incomplete factorization). The true residual shows it: if it exceeds the one of
    the least-squares problem by :data:`ONE_SET_SLACK`, or misses a tolerance that one
    meets, the sum is formed by applying :math:`M` to every :math:`v_j` again, which
    gives the result of two sets for one more preconditioner application per vector.

    Parameters
    ----------
    op : object
        Operator with ``matvec(x, y, z, alpha, beta)``: :math:`z = \\alpha A x + \\beta y`.
    b, x : vector
        Right-hand side and initial guess (overwritten with the solution).
    M : object or None
        Preconditioner with the same ``matvec`` interface. ``restart`` more vectors
        are stored unless it is marked with :func:`mark_linear`.
    tol, atol : float
        Relative and absolute tolerances.
    restart, maxiter : int
        Krylov subspace size and maximum total iterations.
    space : VectorSpace
        Vector operations.

    Returns
    -------
    KrylovResult
        Iterations and the true final residual.
    """
    m = max(1, int(restart))
    scalar = getattr(space, "scalar", float)
    r = space.empty_like(b)
    # zeroed, not empty: operators are called with beta = 0 on these buffers,
    # and an operator that computes beta * y would turn garbage nan into nan
    V = space.basis(b, m + 1)
    single = M is not None and is_linear(M)
    if M is None:
        Z = V
    elif single:  # M v_j is only needed until the operator is applied to it
        z = space.zeros_like(b)
        Z = [z] * m
    else:
        Z = space.basis(b, m)
    target = max(tol * space.norm(b), atol)

    op.matvec(x, b, r, -1.0, 1.0)  # r = b - A x
    beta = space.norm(r)
    its = 0
    while beta > target and its < maxiter:
        H = np.zeros((m + 1, m), dtype=scalar)
        cs = np.zeros(m, dtype=scalar)
        sn = np.zeros(m, dtype=scalar)
        g = np.zeros(m + 1, dtype=scalar)
        g[0] = beta
        space.copy(V[0], r)
        space.axpy(r, V[0], 0.0, 1.0 / beta)
        k = 0
        for j in range(m):
            if M is not None:
                M.matvec(V[j], Z[j], Z[j], 1.0, 0.0)
            op.matvec(Z[j], V[j + 1], V[j + 1], 1.0, 0.0)
            H[:j + 1, j], H[j + 1, j] = space.orthonormalize(V, j + 1)
            # apply the previous rotations to the new column, then a new rotation
            for i in range(j):
                t = np.conj(cs[i]) * H[i, j] + np.conj(sn[i]) * H[i + 1, j]
                H[i + 1, j] = -sn[i] * H[i, j] + cs[i] * H[i + 1, j]
                H[i, j] = t
            d = math.hypot(abs(H[j, j]), abs(H[j + 1, j]))
            cs[j], sn[j] = (1.0, 0.0) if d == 0.0 else (H[j, j] / d, H[j + 1, j] / d)
            H[j, j] = d
            H[j + 1, j] = 0.0
            g[j + 1] = -sn[j] * g[j]
            g[j] = np.conj(cs[j]) * g[j]
            its += 1
            k = j + 1
            if abs(g[j + 1]) <= target or its >= maxiter or d == 0.0:
                break
        # x += Z y with the triangular system H[:k, :k] y = g[:k]
        y = np.zeros(k, dtype=scalar)
        for i in range(k - 1, -1, -1):
            y[i] = (g[i] - H[i, i + 1:k] @ y[i + 1:]) / H[i, i] if H[i, i] != 0.0 else 0.0
        if single:  # Z y = M (V y); r and V[k] are free now
            space.copy(V[k], x)
            for i in range(k):
                space.axpy(V[i], r, y[i], 0.0 if i == 0 else 1.0)
            M.matvec(r, z, z, 1.0, 0.0)
            space.axpy(z, x, 1.0, 1.0)
        else:
            for i in range(k):
                space.axpy(Z[i], x, y[i], 1.0)
        op.matvec(x, b, r, -1.0, 1.0)
        new_beta = space.norm(r)
        expected = abs(g[k])  # by the least-squares problem, in which the errors of M v_j cancel
        if single and new_beta > target and (expected <= target or new_beta > ONE_SET_SLACK * expected):
            # M amplifies so much that M (V y) is not sum_j y_j M v_j to the accuracy needed: form the sum itself
            space.copy(x, V[k])
            for i in range(k):
                M.matvec(V[i], z, z, 1.0, 0.0)
                space.axpy(z, x, y[i], 1.0)
            op.matvec(x, b, r, -1.0, 1.0)
            new_beta = space.norm(r)
        if new_beta >= beta:
            beta = new_beta
            break  # no progress over a whole cycle: stagnation
        beta = new_beta
    return KrylovResult(its, beta, target)


def solve_gmres(
    A,
    b: wp.array,
    x: wp.array | None = None,
    tol: float = 1e-10,
    atol: float = 0.0,
    restart: int = 50,
    maxiter: int = 1000,
    precond="diag",
    method: str = "fgmres",
) -> tuple[wp.array, KrylovResult]:
    """Solve :math:`Ax = b` with preconditioned GMRES on one device.

    Parameters
    ----------
    A : warp.sparse.BsrMatrix or warp.optim.linear.LinearOperator
        System matrix or matrix-free operator.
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
    precond : str or warp.optim.linear.LinearOperator or None, optional
        A Warp preconditioner type (``"diag"``, ``"diag_abs"``,
        ``"block_jacobi_direct"``; ``"id"`` or ``None`` for none), built from
        ``A`` (which must then be a matrix), or a ready preconditioner operator.
    method : {"fgmres", "warp"}, optional
        Our flexible GMRES (:func:`fgmres`) or :func:`warp.optim.linear.gmres`.

    Returns
    -------
    x : warp.array
        The solution.
    result : KrylovResult
        Iteration count and residual.

    Raises
    ------
    ValueError
        For an unknown ``method``.
    """
    if method not in ("fgmres", "warp"):
        raise ValueError(f"method must be 'fgmres' or 'warp', got {method!r}")
    if x is None:
        x = wp.zeros_like(b)
    if precond is None or (isinstance(precond, str) and precond == "id"):
        M = None
    elif isinstance(precond, str):
        M = mark_linear(preconditioner(A, precond))
    else:
        M = precond
    if method == "fgmres":
        return x, fgmres(A, b, x, M=M, tol=tol, atol=atol, restart=restart, maxiter=maxiter)
    iters, resid, target = gmres(
        A, b, x, tol=tol, atol=atol, restart=restart, maxiter=maxiter, M=M, check_every=restart,
        use_cuda_graph=False,
    )
    return x, KrylovResult(int(iters), float(np.asarray(resid)), float(np.asarray(target)))
