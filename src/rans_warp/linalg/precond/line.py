"""Line-implicit preconditioners: line Jacobi and multicolor line Gauss-Seidel.

The nodes are partitioned into lines (:class:`rans_warp.mesh.lines.LineSet`).
Keeping, for every line, only the blocks that couple consecutive nodes of
the line gives a block-tridiagonal matrix per line,

.. math::

   T = \\operatorname{blockdiag}(T_1, \\dots, T_{n_\\ell}), \\qquad
   (T_\\ell)_{s,s} = A_{n_s n_s},\\ (T_\\ell)_{s,s-1} = A_{n_s n_{s-1}},\\
   (T_\\ell)_{s,s+1} = A_{n_s n_{s+1}},

with :math:`n_s` the :math:`s`-th node of the line. :math:`T` is factorized
exactly by the block Thomas algorithm, one line per thread:

.. math::

   D_0 = A_{00}, \\qquad \\Lambda_s = A_{s,s-1} D_{s-1}^{-1}, \\qquad
   D_s = A_{ss} - \\Lambda_s A_{s-1,s},

storing :math:`\\Lambda_s`, :math:`D_s^{-1}` (QR inverse) and the upper blocks.
A line solve is a forward sweep :math:`y_s = r_s - \\Lambda_s y_{s-1}` and a
backward sweep :math:`x_s = D_s^{-1}(y_s - A_{s,s+1}x_{s+1})`. One-node lines
reduce to block Jacobi.

* **Line Jacobi** (``relaxation="jacobi"``): :math:`x = T^{-1} b`, one launch.
  The couplings between lines are ignored. (Repeating it as a stationary
  iteration diverges on the Euler systems tested, so it is applied once.)
* **Multicolor line Gauss-Seidel** (``relaxation="gs"``): the lines are
  colored so that no two coupled lines share a color (greedy, once per
  mesh). A sweep visits the colors in turn; every line of a color solves
  :math:`T_\\ell x_\\ell = b_\\ell - \\sum_{j} A_{\\ell j} x_j` over the nodes
  :math:`j` outside its tridiagonal part, with the newest :math:`x` (lines of
  one color are independent, one launch per color). The preconditioner is
  ``sweeps`` symmetric sweeps (colors forward, then backward) from
  :math:`x = 0`.
"""

from __future__ import annotations

import numpy as np
import warp as wp
import warp.sparse as wps
from warp.fem.linalg import inverse_qr
from warp.optim.linear import LinearOperator

from rans_warp.linalg.krylov import mark_linear
from rans_warp.mesh.connectivity import SparsityPattern, find_block
from rans_warp.mesh.lines import LineSet
from rans_warp.types import mat66d, vec6d

__all__ = ["LinePreconditioner"]


@wp.kernel
def _line_blocks_kernel(offsets: wp.array(dtype=wp.int32), nodes: wp.array(dtype=wp.int32),
                        p_offsets: wp.array(dtype=wp.int32), p_columns: wp.array(dtype=wp.int32),
                        diag: wp.array(dtype=wp.int32), lower: wp.array(dtype=wp.int32),
                        upper: wp.array(dtype=wp.int32), bad: wp.array(dtype=wp.int32)):
    ln = wp.tid()
    a = offsets[ln]
    b = offsets[ln + 1]
    for s in range(a, b):
        i = nodes[s]
        diag[s] = find_block(p_offsets, p_columns, i, i)
        lower[s] = -1
        upper[s] = -1
        if s > a:
            lower[s] = find_block(p_offsets, p_columns, i, nodes[s - 1])
        if s < b - 1:
            upper[s] = find_block(p_offsets, p_columns, i, nodes[s + 1])
        if diag[s] < 0 or (s > a and lower[s] < 0) or (s < b - 1 and upper[s] < 0):
            wp.atomic_add(bad, 0, 1)


@wp.kernel
def _line_factor_kernel(offsets: wp.array(dtype=wp.int32), diag: wp.array(dtype=wp.int32),
                        lower: wp.array(dtype=wp.int32), upper: wp.array(dtype=wp.int32),
                        A: wp.array(dtype=mat66d), Lam: wp.array(dtype=mat66d), Dinv: wp.array(dtype=mat66d),
                        Up: wp.array(dtype=mat66d)):
    ln = wp.tid()
    a = offsets[ln]
    b = offsets[ln + 1]
    for s in range(a, b):
        D = A[diag[s]]
        if s > a:
            lam = A[lower[s]] * Dinv[s - 1]
            Lam[s] = lam
            D = D - lam * Up[s - 1]
        else:
            Lam[s] = mat66d()
        Dinv[s] = inverse_qr(D)
        if s < b - 1:
            Up[s] = A[upper[s]]
        else:
            Up[s] = mat66d()


@wp.kernel
def _line_solve_kernel(offsets: wp.array(dtype=wp.int32), nodes: wp.array(dtype=wp.int32),
                       Lam: wp.array(dtype=mat66d), Dinv: wp.array(dtype=mat66d), Up: wp.array(dtype=mat66d),
                       b: wp.array(dtype=vec6d), y: wp.array(dtype=vec6d), x: wp.array(dtype=vec6d)):
    ln = wp.tid()
    a = offsets[ln]
    e = offsets[ln + 1]
    for s in range(a, e):
        v = b[nodes[s]]
        if s > a:
            v = v - Lam[s] * y[s - 1]
        y[s] = v
    for t in range(e - a):
        s = e - 1 - t
        v = y[s]
        if s < e - 1:
            v = v - Up[s] * x[nodes[s + 1]]
        x[nodes[s]] = Dinv[s] * v


@wp.kernel
def _line_coloring_kernel(offsets: wp.array(dtype=wp.int32), nodes: wp.array(dtype=wp.int32),
                          line_of: wp.array(dtype=wp.int32), p_offsets: wp.array(dtype=wp.int32),
                          p_columns: wp.array(dtype=wp.int32), stamp: wp.array(dtype=wp.int32),
                          color: wp.array(dtype=wp.int32)):
    # sequential greedy coloring: the smallest color not used by a coupled line
    for ln in range(offsets.shape[0] - 1):
        for s in range(offsets[ln], offsets[ln + 1]):
            i = nodes[s]
            for p in range(p_offsets[i], p_offsets[i + 1]):
                other = line_of[p_columns[p]]
                if other != ln and color[other] >= 0:
                    stamp[color[other]] = ln
        c = int(0)
        while stamp[c] == ln:
            c += 1
        color[ln] = c


@wp.kernel
def _line_gs_kernel(lines: wp.array(dtype=wp.int32), start: int, offsets: wp.array(dtype=wp.int32),
                    nodes: wp.array(dtype=wp.int32), p_offsets: wp.array(dtype=wp.int32),
                    p_columns: wp.array(dtype=wp.int32), A: wp.array(dtype=mat66d), Lam: wp.array(dtype=mat66d),
                    Dinv: wp.array(dtype=mat66d), Up: wp.array(dtype=mat66d), b: wp.array(dtype=vec6d),
                    y: wp.array(dtype=vec6d), x: wp.array(dtype=vec6d)):
    # one line: solve T_l x_l = b_l - (couplings to other lines) x, with the current x elsewhere
    ln = lines[start + wp.tid()]
    a = offsets[ln]
    e = offsets[ln + 1]
    for s in range(a, e):
        i = nodes[s]
        prev = int(-1)
        nxt = int(-1)
        if s > a:
            prev = nodes[s - 1]
        if s < e - 1:
            nxt = nodes[s + 1]
        v = b[i]
        for p in range(p_offsets[i], p_offsets[i + 1]):
            j = p_columns[p]
            if j != i and j != prev and j != nxt:
                v = v - A[p] * x[j]
        if s > a:
            v = v - Lam[s] * y[s - 1]
        y[s] = v
    for t in range(e - a):
        s = e - 1 - t
        v = y[s]
        if s < e - 1:
            v = v - Up[s] * x[nodes[s + 1]]
        x[nodes[s]] = Dinv[s] * v


@wp.kernel
def _lincomb_kernel(a: wp.array(dtype=vec6d), b: wp.array(dtype=vec6d), alpha: wp.float64, beta: wp.float64,
                    out: wp.array(dtype=vec6d)):
    i = wp.tid()
    out[i] = alpha * a[i] + beta * b[i]


class LinePreconditioner:
    """Line-implicit preconditioner: line Jacobi or multicolor line Gauss-Seidel.

    Parameters
    ----------
    pattern : SparsityPattern
        Pattern of the matrices.
    lines : LineSet
        Lines covering every node; consecutive nodes must be coupled in
        ``pattern``.
    relaxation : {"jacobi", "gs"}, optional
        ``"jacobi"``: one solve with the line-tridiagonal part :math:`T`.
        ``"gs"``: symmetric multicolor line Gauss-Seidel sweeps from
        :math:`x = 0`.
    sweeps : int, optional
        Symmetric sweeps (forward and backward over the colors) of ``"gs"``.

    Attributes
    ----------
    lines : LineSet
        The lines.
    colors : numpy.ndarray or None
        Color of every line (``"gs"`` only); coupled lines differ in color.

    Raises
    ------
    ValueError
        If the lines do not cover the nodes exactly once, a line uses an
        uncoupled pair of nodes, or for invalid options.
    """

    def __init__(self, pattern: SparsityPattern, lines: LineSet, relaxation: str = "jacobi", sweeps: int = 1):
        n = pattern.n_rows
        if relaxation not in ("jacobi", "gs"):
            raise ValueError(f"relaxation must be 'jacobi' or 'gs', got {relaxation!r}")
        if sweeps < 1:
            raise ValueError("sweeps must be at least 1")
        if len(lines.nodes) != n or not np.array_equal(np.sort(lines.nodes), np.arange(n)):
            raise ValueError("The lines must contain every node exactly once.")
        self.pattern = pattern
        self.lines = lines
        self.relaxation = relaxation
        self.sweeps = int(sweeps)
        dev = self.device = pattern.device
        self._offsets = wp.array(np.asarray(lines.offsets, dtype=np.int32), dtype=wp.int32, device=dev)
        self._nodes = wp.array(np.asarray(lines.nodes, dtype=np.int32), dtype=wp.int32, device=dev)
        self._diag = wp.empty(n, dtype=wp.int32, device=dev)
        self._lower = wp.empty(n, dtype=wp.int32, device=dev)
        self._upper = wp.empty(n, dtype=wp.int32, device=dev)
        bad = wp.zeros(1, dtype=wp.int32, device=dev)
        wp.launch(_line_blocks_kernel, dim=lines.n_lines,
                  inputs=[self._offsets, self._nodes, pattern.offsets, pattern.columns],
                  outputs=[self._diag, self._lower, self._upper, bad], device=dev)
        if int(bad.numpy()[0]):
            raise ValueError("A line couples nodes that are not coupled in the pattern.")
        self._Lam = wp.zeros(n, dtype=mat66d, device=dev)
        self._Dinv = wp.zeros(n, dtype=mat66d, device=dev)
        self._Up = wp.zeros(n, dtype=mat66d, device=dev)
        self._y = wp.zeros(n, dtype=vec6d, device=dev)
        self._x = wp.zeros(n, dtype=vec6d, device=dev)
        self._A: wps.BsrMatrix | None = None
        self.colors = None
        if relaxation == "gs":
            self.colors = self._color(pattern, lines)
            order = np.argsort(self.colors, kind="stable").astype(np.int32)
            counts = np.bincount(self.colors)
            starts = np.concatenate([[0], np.cumsum(counts)])
            self._color_lines = wp.array(order, dtype=wp.int32, device=dev)
            self._color_ranges = [(int(starts[c]), int(counts[c])) for c in range(len(counts))]

    @staticmethod
    def _color(pattern: SparsityPattern, lines: LineSet) -> np.ndarray:
        cpu = wp.get_device("cpu")
        nl = lines.n_lines
        color = wp.full(nl, -1, dtype=wp.int32, device=cpu)
        wp.launch(_line_coloring_kernel, dim=1,
                  inputs=[wp.array(np.asarray(lines.offsets, np.int32), dtype=wp.int32, device=cpu),
                          wp.array(np.asarray(lines.nodes, np.int32), dtype=wp.int32, device=cpu),
                          wp.array(lines.line_of().astype(np.int32), dtype=wp.int32, device=cpu),
                          wp.array(pattern.offsets.numpy(), dtype=wp.int32, device=cpu),
                          wp.array(pattern.columns.numpy(), dtype=wp.int32, device=cpu),
                          wp.full(nl + 1, -1, dtype=wp.int32, device=cpu)],
                  outputs=[color], device=cpu)
        return color.numpy()

    @property
    def n_colors(self) -> int:
        """int: Number of line colors (0 for line Jacobi)."""
        return 0 if self.colors is None else int(self.colors.max()) + 1

    @property
    def shape(self) -> tuple[int, int]:
        """tuple of int: Scalar shape of the operator."""
        return (6 * self.pattern.n_rows, 6 * self.pattern.n_rows)

    def factorize(self, A: wps.BsrMatrix) -> LinePreconditioner:
        """Factorize the line systems of a matrix on the pattern.

        Parameters
        ----------
        A : warp.sparse.BsrMatrix
            ``mat66d`` matrix with blocks in pattern order.

        Returns
        -------
        LinePreconditioner
            ``self``.
        """
        self._A = A
        wp.launch(_line_factor_kernel, dim=self.lines.n_lines,
                  inputs=[self._offsets, self._diag, self._lower, self._upper, A.values[: self.pattern.nnz]],
                  outputs=[self._Lam, self._Dinv, self._Up], device=self.device)
        return self

    def _gs_color(self, c: int, b: wp.array, x: wp.array) -> None:
        start, size = self._color_ranges[c]
        p = self.pattern
        wp.launch(_line_gs_kernel, dim=size,
                  inputs=[self._color_lines, start, self._offsets, self._nodes, p.offsets, p.columns,
                          self._A.values[: p.nnz], self._Lam, self._Dinv, self._Up, b, self._y],
                  outputs=[x], device=self.device)

    def apply(self, b: wp.array, x: wp.array) -> None:
        """Apply the preconditioner, :math:`x \\approx A^{-1} b`.

        Parameters
        ----------
        b : warp.array
            Right-hand side (``vec6d``).
        x : warp.array
            Output (``vec6d``), overwritten; may not alias ``b``.
        """
        if self.relaxation == "jacobi":
            wp.launch(_line_solve_kernel, dim=self.lines.n_lines,
                      inputs=[self._offsets, self._nodes, self._Lam, self._Dinv, self._Up, b, self._y],
                      outputs=[x], device=self.device)
            return
        x.zero_()
        nc = self.n_colors
        for _ in range(self.sweeps):
            for c in range(nc):
                self._gs_color(c, b, x)
            for c in range(nc - 1, -1, -1):
                self._gs_color(c, b, x)

    def as_operator(self) -> LinearOperator:
        """The preconditioner as a Warp linear operator (:math:`z = \\alpha M^{-1}x + \\beta y`).

        Returns
        -------
        warp.optim.linear.LinearOperator
            Operator usable as ``M`` in :func:`rans_warp.linalg.krylov.fgmres`.
        """
        n, dev = self.pattern.n_rows, self.device

        def matvec(x, y, z, alpha, beta):
            self.apply(x, self._x)
            # beta = 0: y is not read (it may be uninitialized, and 0 * nan = nan)
            wp.launch(_lincomb_kernel, dim=n,
                      inputs=[self._x, self._x if beta == 0.0 else y, wp.float64(alpha),
                              wp.float64(0.0 if beta == 0.0 else beta)],
                      outputs=[z], device=dev)

        return mark_linear(LinearOperator(shape=self.shape, dtype=wp.float64, device=dev, matvec=matvec))
