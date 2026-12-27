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
"""

from __future__ import annotations

import numpy as np
import warp as wp
import warp.sparse as wps

from rans_warp.linalg.precond.ilu import BlockILU0
from rans_warp.mesh.connectivity import SparsityPattern
from rans_warp.types import mat66d

__all__ = ["BlockILUK", "fill_pattern"]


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


@wp.kernel
def _scatter_blocks_kernel(src: wp.array(dtype=mat66d), idx: wp.array(dtype=wp.int32), dst: wp.array(dtype=mat66d)):
    p = wp.tid()
    dst[idx[p]] = src[p]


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
    **options
        ``capture`` and ``component_threads`` of :class:`BlockILU0`.

    Attributes
    ----------
    level : int
        Level of fill.
    matrix_pattern : SparsityPattern
        Pattern of the matrix; :attr:`pattern` is the one of the factors.
    """

    def __init__(self, pattern: SparsityPattern, level: int = 1, **options):
        filled, self._blocks = fill_pattern(pattern, level)
        super().__init__(filled, "levels", "levels", **options)
        self.level = int(level)
        self.matrix_pattern = pattern

    @property
    def fill_ratio(self) -> float:
        """float: Stored blocks of the factors over those of the matrix."""
        return self.pattern.nnz / max(self.matrix_pattern.nnz, 1)

    def factorize(self, A: wps.BsrMatrix) -> BlockILUK:
        """Compute the factors of a matrix on :attr:`matrix_pattern`.

        Parameters
        ----------
        A : warp.sparse.BsrMatrix
            ``mat66d`` matrix whose blocks are stored in pattern order.

        Returns
        -------
        BlockILUK
            ``self``.
        """
        self.LU.zero_()
        wp.launch(_scatter_blocks_kernel, dim=self.matrix_pattern.nnz, inputs=[A.values, self._blocks],
                  outputs=[self.LU], device=self.device)
        self._factor_graph(())
        return self
