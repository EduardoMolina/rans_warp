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

The stopping tests run on the device: the norms go to device scalars and a
one-thread kernel sets a stop flag that the later updates of the iteration
read, so an application has no host synchronization and its fixed sequence of
launches (all the sweeps, each with its level-scheduled solves) is replayed as
one graph on a GPU (:mod:`rans_warp.linalg.graph`). The sweeps after a stop
are still launched but leave the iterate unchanged.
"""

from __future__ import annotations

import warp as wp
import warp.sparse as wps
from warp.optim.linear import LinearOperator

from rans_warp.linalg.graph import GraphRunner
from rans_warp.linalg.krylov import mark_linear
from rans_warp.linalg.precond.ilu import BlockILU0
from rans_warp.linalg.reductions import inner_product
from rans_warp.mesh.connectivity import SparsityPattern
from rans_warp.types import vec6d

__all__ = ["BlockILUSmoother"]


@wp.kernel
def _axpby_kernel(a: wp.array(dtype=vec6d), b: wp.array(dtype=vec6d), alpha: wp.float64, beta: wp.float64,
                  out: wp.array(dtype=vec6d)):
    i = wp.tid()
    out[i] = alpha * a[i] + beta * b[i]


# state[0]: 0 running, 1 stopped by tol_C, 2 stopped by tol_D; state[1]: iterations;
# state[2]: 1 if the iterate must be restored from x_prev (divergence after the first iteration)
@wp.kernel
def _start_kernel(state: wp.array(dtype=wp.int32)):
    state[0] = 0
    state[1] = 1
    state[2] = 0


@wp.kernel
def _check_kernel(norms: wp.array(dtype=wp.float64), tol2: wp.float64, div2: wp.float64,
                  state: wp.array(dtype=wp.int32), diverged: wp.array(dtype=wp.int32)):
    # norms = (|v|^2, |r|^2)
    if state[0] != 0 or not norms[0] > wp.float64(0.0):
        return
    r2 = norms[1]
    if not wp.isfinite(r2) or r2 > div2 * norms[0]:
        state[0] = 2
        diverged[0] = diverged[0] + 1
        if state[1] > 1:
            state[2] = 1
    elif r2 <= tol2 * norms[0]:
        state[0] = 1


@wp.kernel
def _save_kernel(state: wp.array(dtype=wp.int32), x: wp.array(dtype=vec6d), x_prev: wp.array(dtype=vec6d)):
    i = wp.tid()
    if state[0] == 0:
        x_prev[i] = x[i]


@wp.kernel
def _update_kernel(state: wp.array(dtype=wp.int32), d: wp.array(dtype=vec6d), w: wp.float64,
                   x_prev: wp.array(dtype=vec6d), x: wp.array(dtype=vec6d)):
    i = wp.tid()
    if state[0] == 0:
        x[i] = x[i] + w * d[i]
        if i == 0:
            state[1] = state[1] + 1
    elif state[2] == 1:  # idempotent: x_prev is frozen once stopped
        x[i] = x_prev[i]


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
    capture : bool or None, optional
        Replay each application as a graph; ``None``: on CUDA devices
        (:func:`rans_warp.linalg.graph.capture_default`).
    component_threads : bool or None, optional
        Passed to :class:`BlockILU0`.
    precision : {"double", "single"}, optional
        Precision of the stored factors, passed to :class:`BlockILU0`.

    Attributes
    ----------
    ilu : BlockILU0
        Factors of :math:`P`.

    Raises
    ------
    ValueError
        For ``sweeps < 1`` or a relaxation outside :math:`(0, 2)`.
    """

    def __init__(self, pattern: SparsityPattern, sweeps: int = 20, relaxation: float = 0.4, tol: float = 0.0,
                 divergence: float = 1.0e6, check_divergence: bool = True, capture: bool | None = None,
                 component_threads: bool | None = None, precision: str = "double"):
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
        self.ilu = BlockILU0(pattern, "levels", "levels", capture=capture, component_threads=component_threads,
                             precision=precision)
        self.A: wps.BsrMatrix | None = None
        dev = self.device = pattern.device
        n = pattern.n_rows
        self._r = wp.zeros(n, dtype=vec6d, device=dev)
        self._d = wp.zeros(n, dtype=vec6d, device=dev)
        self._x = wp.zeros(n, dtype=vec6d, device=dev)
        self._xprev = wp.zeros(n, dtype=vec6d, device=dev)
        self._v_in = wp.zeros(n, dtype=vec6d, device=dev)  # fixed buffers of the captured application
        self._x_out = wp.zeros(n, dtype=vec6d, device=dev)
        self._norms = wp.zeros(2, dtype=wp.float64, device=dev)
        self._state = wp.zeros(3, dtype=wp.int32, device=dev)
        self._diverged = wp.zeros(1, dtype=wp.int32, device=dev)
        self._graph = GraphRunner(dev, lambda s: s._iterate(s._v_in, s._x_out), capture, owner=self)

    @property
    def shape(self) -> tuple[int, int]:
        """tuple of int: Scalar shape of the operator."""
        return (6 * self.pattern.n_rows, 6 * self.pattern.n_rows)

    @property
    def capture(self) -> bool:
        """bool: Whether applications are replayed as graphs."""
        return self._graph.enabled

    @property
    def is_linear(self) -> bool:
        """bool: Whether an application is a fixed linear map: no stopping test, or only one iteration."""
        return self.sweeps == 1 or not (self.tol > 0.0 or self.check_divergence)

    @property
    def last_iterations(self) -> int:
        """int: Richardson iterations of the last application (reads the device)."""
        return int(self._state.numpy()[1])

    @property
    def diverged(self) -> int:
        """int: Number of applications stopped by the divergence test since construction (reads the device)."""
        return int(self._diverged.numpy()[0])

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
        self.ilu.load(A if P is None else P)
        return self.factorize_loaded(A)

    def factorize_loaded(self, A: wps.BsrMatrix) -> BlockILUSmoother:
        """Set the system matrix and factor the matrix already loaded into :attr:`ilu` (:meth:`BlockILU0.load`).

        Parameters
        ----------
        A : warp.sparse.BsrMatrix
            System matrix, kept by reference.

        Returns
        -------
        BlockILUSmoother
            ``self``.
        """
        self.A = A
        self.ilu.factorize_loaded()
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
        if not self.capture:
            self._iterate(v, x)
            return
        A = self.A
        wp.copy(self._v_in, v)
        # the graph reads the matrix arrays: capture again if they move
        self._graph((A.values.ptr, A.offsets.ptr, A.columns.ptr, A.nnz))
        wp.copy(x, self._x_out)

    def _iterate(self, v: wp.array, x: wp.array) -> None:
        n, dev, w = self.pattern.n_rows, self.device, wp.float64(self.relaxation)
        r, d, xprev, state, norms = self._r, self._d, self._xprev, self._state, self._norms
        check = self.tol > 0.0 or self.check_divergence
        tol2, div2 = wp.float64(self.tol**2), wp.float64(self.divergence**2)
        wp.launch(_start_kernel, dim=1, outputs=[state], device=dev)
        if check:
            inner_product(v, v, out=norms[0:1])
        # k = 0: x^0 = 0, so r^0 = v and x^1 = omega (LU)^{-1} v
        self.ilu.solve(v, d)
        wp.launch(_axpby_kernel, dim=n, inputs=[d, d, w, wp.float64(0.0)], outputs=[x], device=dev)
        for _ in range(1, self.sweeps):
            wp.copy(r, v)
            wps.bsr_mv(self.A, x, r, alpha=-1.0, beta=1.0)  # r = v - A x
            if check:
                inner_product(r, r, out=norms[1:2])
                wp.launch(_check_kernel, dim=1, inputs=[norms, tol2, div2], outputs=[state, self._diverged],
                          device=dev)
                wp.launch(_save_kernel, dim=n, inputs=[state, x], outputs=[xprev], device=dev)
            self.ilu.solve(r, d)
            wp.launch(_update_kernel, dim=n, inputs=[state, d, w, xprev], outputs=[x], device=dev)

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

        op = LinearOperator(shape=self.shape, dtype=wp.float64, device=dev, matvec=matvec)
        return mark_linear(op) if self.is_linear else op
