"""Block incomplete LU factorization with level-of-fill, ILU(k).

ILU(0) (:mod:`rans_warp.linalg.precond.ilu`) drops every block outside the
pattern of the matrix. ILU(k) keeps the blocks whose *level of fill* is at most
:math:`k`: a block :math:`(i, j)` belongs to the wider pattern if the graph of
the matrix has a path from :math:`i` to :math:`j` with at most :math:`k`
intermediate nodes, all of them numbered below :math:`\\min(i, j)`
(the path theorem of :cite:t:`hysom2001`). It is the ILU(0) of the matrix
padded with zero blocks on that pattern, so the kernels, the level scheduling and
the graph replay of :class:`~rans_warp.linalg.precond.ilu.BlockILU0` are reused
as they are.

The factors take more memory and time, and the wider pattern has more levels
with fewer rows each, but the preconditioner no longer relies on the
pseudo-time term. That matters for the linear solves without that term (adjoint,
linearized frequency domain; :mod:`rans_warp.solver.linearized`), where ILU(0)
needs about twice the iterations or does not converge.

The number of levels limits the speed on a GPU, because the levels follow each other
however many threads there are. In the order of the mesh it grows with the mesh and with
:math:`k`. ``ordering="multicolor"`` eliminates the nodes color by color instead: a few
dozen levels on any mesh, for a weaker preconditioner (:ref:`sec-iluk`).
"""

from __future__ import annotations

import numpy as np
import warp as wp

from rans_warp.linalg.precond.ilu import BlockILU0
from rans_warp.mesh.connectivity import SparsityPattern
from rans_warp.types import vec6d

__all__ = ["ORDERINGS", "BlockILUK", "fill_pattern", "multicolor_order"]

#: Orders of elimination of :class:`BlockILUK`.
ORDERINGS = ("mesh", "multicolor")


@wp.kernel
def _fill_kernel(offsets: wp.array(dtype=wp.int32), columns: wp.array(dtype=wp.int32), level: int,
                 mark: wp.array(dtype=wp.int32), queue: wp.array(dtype=wp.int32), starts: wp.array(dtype=wp.int64),
                 counts: wp.array(dtype=wp.int32), out: wp.array(dtype=wp.int32)):
    # sequential (one thread, CPU device): for every row i a breadth-first search through nodes below i;
    # the nodes above i it reaches are the upper part of row i. Without ``out`` it only counts them.
    n = counts.shape[0]
    fill = out.shape[0] > 0
    for i in range(n):
        mark[i] = i
        queue[0] = i
        head = int(0)
        tail = int(1)
        found = int(0)
        for _depth in range(level + 1):
            end = tail
            while head < end:
                v = queue[head]
                head += 1
                for p in range(offsets[v], offsets[v + 1]):
                    j = columns[p]
                    if mark[j] == i:
                        continue
                    mark[j] = i
                    if j < i:
                        queue[tail] = j
                        tail += 1
                    else:
                        if fill:
                            out[starts[i] + wp.int64(found)] = j
                        found += 1
        counts[i] = found


def fill_pattern(pattern: SparsityPattern, level: int) -> tuple[SparsityPattern, wp.array]:
    """Pattern of the ILU(k) factors.

    Parameters
    ----------
    pattern : SparsityPattern
        Structurally symmetric pattern with sorted columns and a diagonal block in every row.
    level : int
        Level of fill :math:`k \\ge 0`.

    Returns
    -------
    filled : SparsityPattern
        The wider pattern (no element-to-block maps).
    blocks : warp.array
        ``int32`` index in ``filled`` of every block of ``pattern``.

    Raises
    ------
    ValueError
        For a negative level or a pattern that is not structurally symmetric.
    """
    if level < 0:
        raise ValueError("the level of fill must be non-negative")
    n = pattern.n_rows
    off = pattern.offsets.numpy()[: n + 1].astype(np.int64)
    col = pattern.columns.numpy()[: pattern.nnz].astype(np.int64)
    row = np.repeat(np.arange(n, dtype=np.int64), np.diff(off))
    keys = row * n + col  # sorted
    if not np.array_equal(np.sort(col * n + row), keys):
        raise ValueError("ILU(k) needs a structurally symmetric pattern")
    cpu = wp.get_device("cpu")
    args = [wp.array(off.astype(np.int32), dtype=wp.int32, device=cpu),
            wp.array(col.astype(np.int32), dtype=wp.int32, device=cpu), int(level)]
    counts = wp.zeros(n, dtype=wp.int32, device=cpu)
    starts = np.zeros(n + 1, dtype=np.int64)
    out = wp.empty(0, dtype=wp.int32, device=cpu)
    for _pass in range(2):  # count, then store
        mark = wp.full(n, -1, dtype=wp.int32, device=cpu)
        wp.launch(_fill_kernel, dim=1,
                  inputs=[*args, mark, wp.empty(n, dtype=wp.int32, device=cpu),
                          wp.array(starts, dtype=wp.int64, device=cpu)], outputs=[counts, out], device=cpu)
        if _pass == 0:
            np.cumsum(counts.numpy(), out=starts[1:])
            if 2 * starts[-1] + n > np.iinfo(np.int32).max:
                raise ValueError(f"ILU({level}) needs {2 * starts[-1] + n} blocks, more than 32-bit indices can address")
            out = wp.empty(max(int(starts[-1]), 1), dtype=wp.int32, device=cpu)
    up_col = out.numpy()[: starts[-1]].astype(np.int64)
    up_row = np.repeat(np.arange(n, dtype=np.int64), np.diff(starts))
    diag = np.arange(n, dtype=np.int64)
    full = np.sort(np.concatenate([up_row * n + up_col, up_col * n + up_row, diag * (n + 1)]))
    dev = pattern.device
    new_off = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(full // n, minlength=n), out=new_off[1:])
    filled = SparsityPattern(n, len(full), wp.array(new_off.astype(np.int32), dtype=wp.int32, device=dev),
                             wp.array((full % n).astype(np.int32), dtype=wp.int32, device=dev), {}, dev)
    return filled, wp.array(np.searchsorted(full, keys).astype(np.int32), dtype=wp.int32, device=dev)


@wp.kernel
def _color_kernel(offsets: wp.array(dtype=wp.int32), columns: wp.array(dtype=wp.int32), depth: int,
                  mark: wp.array(dtype=wp.int32), queue: wp.array(dtype=wp.int32),
                  used: wp.array(dtype=wp.int32), color: wp.array(dtype=wp.int32)):
    # sequential (one thread, CPU device): every node takes the first color not used within ``depth`` edges
    for i in range(color.shape[0]):
        mark[i] = i
        queue[0] = i
        head = int(0)
        tail = int(1)
        for _d in range(depth):
            end = tail
            while head < end:
                v = queue[head]
                head += 1
                for p in range(offsets[v], offsets[v + 1]):
                    j = columns[p]
                    if mark[j] != i:
                        mark[j] = i
                        queue[tail] = j
                        tail += 1
                        if color[j] >= 0:
                            used[color[j]] = i
        c = int(0)
        while used[c] == i:
            c += 1
        color[i] = c


def multicolor_order(pattern: SparsityPattern, distance: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Node order by colors: nodes of one color are more than ``distance`` edges apart.

    With ``distance = k + 1`` no path of ILU(k) joins two nodes of a color, so the
    rows of a color do not depend on each other and there are at most as many levels
    as colors, whatever the size of the mesh.

    Parameters
    ----------
    pattern : SparsityPattern
        Structurally symmetric pattern.
    distance : int, optional
        Distance in the graph of the pattern within which colors differ.

    Returns
    -------
    order : numpy.ndarray
        Row of ``pattern`` at every place of the new order; rows of a color keep their order.
    color : numpy.ndarray
        Color of every row (greedy: the first one free, in the order of the rows).
    """
    n, cpu = pattern.n_rows, wp.get_device("cpu")
    color = wp.full(n, -1, dtype=wp.int32, device=cpu)
    wp.launch(_color_kernel, dim=1,
              inputs=[wp.array(pattern.offsets.numpy()[: n + 1], dtype=wp.int32, device=cpu),
                      wp.array(pattern.columns.numpy()[: pattern.nnz], dtype=wp.int32, device=cpu), int(distance),
                      wp.full(n, -1, dtype=wp.int32, device=cpu), wp.empty(max(n, 1), dtype=wp.int32, device=cpu),
                      wp.full(n + 1, -1, dtype=wp.int32, device=cpu)], outputs=[color], device=cpu)
    c = color.numpy()
    return np.argsort(c, kind="stable"), c


def _permuted(pattern: SparsityPattern, order: np.ndarray) -> tuple[SparsityPattern, np.ndarray, np.ndarray]:
    """The pattern in another order, the place of every row and the place of every block in it."""
    n, nnz, dev = pattern.n_rows, pattern.nnz, pattern.device
    place = np.empty(n, dtype=np.int64)
    place[order] = np.arange(n)
    row = place[np.repeat(np.arange(n), np.diff(pattern.offsets.numpy()[: n + 1]))]
    col = place[pattern.columns.numpy()[:nnz]]
    by_row = np.argsort(row * n + col, kind="stable")
    off = np.zeros(n + 1, dtype=np.int32)
    np.cumsum(np.bincount(row, minlength=n), out=off[1:])
    blocks = np.empty(nnz, dtype=np.int64)
    blocks[by_row] = np.arange(nnz)
    out = SparsityPattern(n, nnz, wp.array(off, dtype=wp.int32, device=dev),
                          wp.array(col[by_row].astype(np.int32), dtype=wp.int32, device=dev), {}, dev)
    return out, place, blocks


@wp.kernel
def _gather_kernel(order: wp.array(dtype=wp.int32), a: wp.array(dtype=vec6d), out: wp.array(dtype=vec6d)):
    i = wp.tid()
    out[i] = a[order[i]]


@wp.kernel
def _scatter_kernel(order: wp.array(dtype=wp.int32), a: wp.array(dtype=vec6d), out: wp.array(dtype=vec6d)):
    i = wp.tid()
    out[order[i]] = a[i]


class BlockILUK(BlockILU0):
    """Block ILU(k) preconditioner for ``mat66d`` matrices on a fixed pattern.

    Same use as :class:`~rans_warp.linalg.precond.ilu.BlockILU0` with the exact
    (level-scheduled) factorization and triangular solves.

    Parameters
    ----------
    pattern : SparsityPattern
        Pattern of the matrices to factorize (structurally symmetric).
    level : int, optional
        Level of fill :math:`k` (0: ILU(0)).
    ordering : {"mesh", "multicolor"}, optional
        Order in which the rows are eliminated: that of the matrix, or by colors
        (:func:`multicolor_order` with distance :math:`k + 1`). The matrix and the
        vectors keep their order.
    **options
        ``capture``, ``component_threads``, ``sequential`` and ``precision`` of :class:`BlockILU0`.

    Attributes
    ----------
    level : int
        Level of fill.
    ordering : str
        Order of elimination.
    matrix_pattern : SparsityPattern
        Pattern of the matrix; :attr:`pattern` is the one of the factors, in the order of elimination.

    Raises
    ------
    ValueError
        For an unknown ``ordering``.
    """

    def __init__(self, pattern: SparsityPattern, level: int = 1, ordering: str = "mesh", **options):
        if ordering not in ORDERINGS:
            raise ValueError(f"ordering must be one of {ORDERINGS}, got {ordering!r}")
        dev = pattern.device
        self._order: wp.array | None = None
        if ordering == "mesh":
            filled, target = fill_pattern(pattern, level)
            super().__init__(filled, "levels", "levels", **options)
        else:
            order, _ = multicolor_order(pattern, level + 1)
            permuted, place, blocks = _permuted(pattern, order)
            filled, target = fill_pattern(permuted, level)
            target = wp.array(target.numpy()[blocks], dtype=wp.int32, device=dev)
            super().__init__(filled, "levels", "levels", **options)
            self._order = wp.array(order.astype(np.int32), dtype=wp.int32, device=dev)
            self._matrix_diag = wp.array(self.diag.numpy()[place], dtype=wp.int32, device=dev)
            self._b_order = wp.zeros(pattern.n_rows, dtype=vec6d, device=dev)
            self._x_order = wp.zeros(pattern.n_rows, dtype=vec6d, device=dev)
        self._target, self._n_blocks = target, pattern.nnz
        self.level = int(level)
        self.ordering = ordering
        self.matrix_pattern = pattern

    @property
    def fill_ratio(self) -> float:
        """float: Stored blocks of the factors over those of the matrix."""
        return self.pattern.nnz / max(self.matrix_pattern.nnz, 1)

    def solve(self, b: wp.array, x: wp.array) -> None:
        """Launch the triangular solves directly, with ``b`` and ``x`` in the order of the matrix.

        Parameters
        ----------
        b, x : warp.array
            Right-hand side and output (see :meth:`BlockILU0.solve`).
        """
        if self._order is None:
            super().solve(b, x)
            return
        n, dev = self.pattern.n_rows, self.device
        wp.launch(_gather_kernel, dim=n, inputs=[self._order, b], outputs=[self._b_order], device=dev)
        super().solve(self._b_order, self._x_order)
        wp.launch(_scatter_kernel, dim=n, inputs=[self._order, self._x_order], outputs=[x], device=dev)
