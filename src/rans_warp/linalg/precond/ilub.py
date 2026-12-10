"""Block-ILU smoothing with a dual-CFL preconditioner matrix (ILUB).

After :cite:t:`ahrabi2020` (Algorithm 4). The preconditioner applied to a
vector :math:`v` is a fixed number :math:`n` of damped Richardson iterations
for :math:`A x = v`, preconditioned by the ILU(0) factors of a second matrix
:math:`P`:

.. math::

   x^0 = 0, \\qquad
   x^{k+1} = x^k + \\omega_L\\, (L_P U_P)^{-1} (v - A x^k), \\quad k = 0, \\ldots, n-1.

:math:`A` is the system matrix (Jacobian plus the pseudo-time term at the
current CFL number). :math:`P` is the same Jacobian with the pseudo-time term
at :math:`\\min(\\text{CFL}, \\text{CFL}_{cap})`, so that its factorization
stays diagonally dominant at very large CFL numbers, where iterating the ILU
of :math:`A` itself can diverge. With :math:`n = 1` and :math:`\\omega_L = 1`
it is one ILU(0) application of :math:`P`.

The paper factors blocks of about 2000 nodes, each block in its own
partition. Here a single block is used: the whole matrix, with the
level-scheduled ILU(0) of :mod:`rans_warp.linalg.precond.ilu`. The operator
changes with its input (it is not linear when the iteration stops early), so it
must be used with flexible GMRES (:func:`rans_warp.linalg.krylov.fgmres`).
"""

from __future__ import annotations

import math

import warp as wp
import warp.sparse as wps
from warp.optim.linear import LinearOperator
from warp.utils import array_inner

from rans_warp.linalg.precond.ilu import BlockILU0
from rans_warp.mesh.connectivity import SparsityPattern
from rans_warp.types import vec6d

__all__ = ["BlockILUSmoother"]


@wp.kernel
def _axpby_kernel(a: wp.array(dtype=vec6d), b: wp.array(dtype=vec6d), alpha: wp.float64, beta: wp.float64,
                  out: wp.array(dtype=vec6d)):
    i = wp.tid()
    out[i] = alpha * a[i] + beta * b[i]


def _norm(v: wp.array) -> float:
    return math.sqrt(max(float(array_inner(v, v)), 0.0))


class BlockILUSmoother:
    """Damped Richardson iterations preconditioned by the block ILU(0) of a second matrix.

    Parameters
    ----------
    pattern : SparsityPattern
        Pattern of :math:`A` and :math:`P`.
    sweeps : int, optional
        Richardson iterations :math:`n` per application (the paper uses 20).
    relaxation : float, optional
        Damping :math:`\\omega_L` (0.4 in the paper).
    tol : float, optional
        Stop early when :math:`\\|v - Ax^k\\| \\le \\text{tol}\\,\\|v\\|` (``tol_C``; 0: never;
        a positive value costs one inner product per iteration).
    divergence : float, optional
        Stop when :math:`\\|v - Ax^k\\| > \\text{divergence}\\,\\|v\\|` (``tol_D`` = :math:`10^6`) and
        return the last iterate before it; checked only when ``tol > 0`` or ``check_divergence``.
    check_divergence : bool, optional
        Check the divergence test every iteration even when ``tol = 0``.

    Attributes
    ----------
    ilu : BlockILU0
        Factors of :math:`P`.
    last_iterations : int
        Richardson iterations of the last application.
    diverged : int
        Number of applications stopped by the divergence test since construction.

    Raises
    ------
    ValueError
        For ``sweeps < 1`` or a relaxation outside :math:`(0, 2)`.
    """

    def __init__(self, pattern: SparsityPattern, sweeps: int = 20, relaxation: float = 0.4, tol: float = 0.0,
                 divergence: float = 1.0e6, check_divergence: bool = True):
        if sweeps < 1:
            raise ValueError("sweeps must be at least 1")
        if not 0.0 < relaxation < 2.0:
            raise ValueError("relaxation must be in (0, 2)")
        self.pattern = pattern
        self.sweeps = int(sweeps)
        self.relaxation = float(relaxation)
        self.tol = float(tol)
        self.divergence = float(divergence)
        self.check_divergence = bool(check_divergence)
        self.ilu = BlockILU0(pattern, "levels", "levels")
        self.A: wps.BsrMatrix | None = None
        dev = self.device = pattern.device
        n = pattern.n_rows
        self._r = wp.zeros(n, dtype=vec6d, device=dev)
        self._d = wp.zeros(n, dtype=vec6d, device=dev)
        self._x = wp.zeros(n, dtype=vec6d, device=dev)
        self._xprev = wp.zeros(n, dtype=vec6d, device=dev)
        self.last_iterations = 0
        self.diverged = 0

    @property
    def shape(self) -> tuple[int, int]:
        """tuple of int: Scalar shape of the operator."""
        return (6 * self.pattern.n_rows, 6 * self.pattern.n_rows)

    def factorize(self, A: wps.BsrMatrix, P: wps.BsrMatrix | None = None) -> BlockILUSmoother:
        """Set the system matrix and factor the preconditioner matrix.

        Parameters
        ----------
        A : warp.sparse.BsrMatrix
            System matrix (used in the Richardson residuals); kept by reference.
        P : warp.sparse.BsrMatrix, optional
            Matrix whose ILU(0) preconditions the iterations (default: ``A``).

        Returns
        -------
        BlockILUSmoother
            ``self``.
        """
        self.A = A
        self.ilu.factorize(A if P is None else P)
        return self

    def apply(self, v: wp.array, x: wp.array) -> None:
        """Approximate :math:`A^{-1}v` by :attr:`sweeps` Richardson iterations.

        Parameters
        ----------
        v : warp.array
            Right-hand side (``vec6d``).
        x : warp.array
            Output (``vec6d``), overwritten; may not alias ``v``.
        """
        n, dev, w = self.pattern.n_rows, self.device, wp.float64(self.relaxation)
        r, d = self._r, self._d
        check = self.tol > 0.0 or self.check_divergence
        vnorm = _norm(v) if check else 0.0
        # k = 0: x^0 = 0, so r^0 = v and x^1 = omega (LU)^{-1} v
        self.ilu.apply(v, d)
        wp.launch(_axpby_kernel, dim=n, inputs=[d, d, w, wp.float64(0.0)], outputs=[x], device=dev)
        its = 1
        for _ in range(1, self.sweeps):
            wp.copy(r, v)
            wps.bsr_mv(self.A, x, r, alpha=-1.0, beta=1.0)  # r = v - A x
            if check and vnorm > 0.0:
                rn = _norm(r)
                if not math.isfinite(rn) or rn > self.divergence * vnorm:
                    self.diverged += 1
                    if its > 1:
                        wp.copy(x, self._xprev)
                    break
                if rn <= self.tol * vnorm:
                    break
                wp.copy(self._xprev, x)
            self.ilu.apply(r, d)
            wp.launch(_axpby_kernel, dim=n, inputs=[x, d, wp.float64(1.0), w], outputs=[x], device=dev)
            its += 1
        self.last_iterations = its

    def as_operator(self) -> LinearOperator:
        """The smoother as a Warp linear operator (:math:`z = \\alpha M^{-1}x + \\beta y`).

        Returns
        -------
        warp.optim.linear.LinearOperator
            Operator usable as ``M`` in :func:`rans_warp.linalg.krylov.fgmres`.
        """
        n, dev = self.pattern.n_rows, self.device

        def matvec(x, y, z, alpha, beta):
            self.apply(x, self._x)
            # beta = 0: y is not read (it may be uninitialized, and 0 * nan = nan)
            wp.launch(_axpby_kernel, dim=n,
                      inputs=[self._x, self._x if beta == 0.0 else y, wp.float64(alpha),
                              wp.float64(0.0 if beta == 0.0 else beta)],
                      outputs=[z], device=dev)

        return LinearOperator(shape=self.shape, dtype=wp.float64, device=dev, matvec=matvec)
