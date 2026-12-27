"""Sparsity pattern of the node-centered P1 Jacobian and the element-to-block map.

With continuous P1 elements, node :math:`i` is coupled to node :math:`j`
whenever both belong to a common cell. The pattern is built once, on the
device, with Warp's :func:`warp.sparse.bsr_set_from_triplets`: every
(cell, local row node, local column node) slot generates one triplet, and Warp
compacts and sorts them into a CSR structure.

For assembly, each slot's position in the block array (its *block index*)
is found by a binary search in the sorted column list of its row and stored
in :attr:`SparsityPattern.element_blocks`. Element kernels then add their
:math:`n_v \\times n_v` block contributions straight into
``matrix.values[element_blocks[e, a * n_v + b]]``; no symbolic work is
repeated during Newton iterations.

Warp's own value map (:class:`warp.sparse.BsrTripletMap` with
:func:`warp.sparse.bsr_set_from_mapped_values`) is not used for this,
because it needs one value per triplet, i.e. a buffer larger than the
matrix itself for 6x6 blocks (see the developer guide, Warp usage notes).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import warp as wp
import warp.sparse as wps

from rans_warp.mesh.elements import CellType
from rans_warp.mesh.mesh import DeviceMesh

__all__ = ["SparsityPattern", "build_sparsity", "find_block"]


@wp.kernel
def _element_triplets_kernel(
    conn: wp.array2d(dtype=wp.int32),
    offset: int,
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
):
    e, a, b = wp.tid()
    nv = conn.shape[1]
    k = offset + (e * nv + a) * nv + b
    rows[k] = conn[e, a]
    cols[k] = conn[e, b]


@wp.func
def find_block(offsets: wp.array(dtype=wp.int32), columns: wp.array(dtype=wp.int32), row: int, col: int) -> int:
    """Index of block ``(row, col)`` in a compact CSR/BSR structure with sorted columns.

    Parameters
    ----------
    offsets : warp.array
        Row offsets (``int32``, length ``n_rows + 1``).
    columns : warp.array
        Column index of every stored block, sorted within each row.
    row, col : int
        Block coordinates.

    Returns
    -------
    int
        Position of the block in ``columns``/``values``, or ``-1`` if absent.
    """
    lo = offsets[row]
    hi = offsets[row + 1] - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        c = columns[mid]
        if c == col:
            return mid
        if c < col:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1


@wp.func_grad(find_block)
def _find_block_adjoint(offsets: wp.array(dtype=wp.int32), columns: wp.array(dtype=wp.int32), row: int, col: int,
                        adj_ret: int):
    """No derivative: an index search (reverse mode through the bisection loop would not terminate)."""
    pass


@wp.kernel
def _element_blocks_kernel(
    conn: wp.array2d(dtype=wp.int32),
    offsets: wp.array(dtype=wp.int32),
    columns: wp.array(dtype=wp.int32),
    blocks: wp.array2d(dtype=wp.int32),
):
    e, a, b = wp.tid()
    nv = conn.shape[1]
    blocks[e, a * nv + b] = find_block(offsets, columns, conn[e, a], conn[e, b])


@dataclass
class SparsityPattern:
    """Compact CSR structure of the node-to-node coupling and element-to-block maps.

    Attributes
    ----------
    n_rows : int
        Number of block rows (= number of nodes).
    nnz : int
        Number of stored blocks.
    offsets : warp.array
        Row offsets, ``int32``, length ``n_rows + 1``.
    columns : warp.array
        Column of each block, ``int32``, length ``nnz``, sorted within rows.
    element_blocks : dict of CellType to warp.array
        For each cell type, ``int32`` array of shape ``(n_cells, n_v * n_v)``:
        block index of the coupling between local nodes ``a`` (row) and ``b``
        (column) at position ``a * n_v + b``.
    device : warp.context.Device
        Device holding the arrays.
    """

    n_rows: int
    nnz: int
    offsets: wp.array
    columns: wp.array
    element_blocks: dict[CellType, wp.array]
    device: wp.context.Device

    def row_lengths(self) -> np.ndarray:
        """Number of blocks in each row.

        Returns
        -------
        numpy.ndarray
            ``int32`` array of shape ``(n_rows,)``.
        """
        return np.diff(self.offsets.numpy())

    def diagonal_blocks(self) -> wp.array:
        """Block index of the diagonal block of every row.

        Returns
        -------
        warp.array
            ``int32`` array of shape ``(n_rows,)`` (``-1`` for a row with no
            diagonal block, i.e. a node that no cell uses).
        """
        out = wp.empty(self.n_rows, dtype=wp.int32, device=self.device)
        wp.launch(_diag_kernel, dim=self.n_rows, inputs=[self.offsets, self.columns], outputs=[out], device=self.device)
        return out

    def make_matrix(self, block_type) -> wps.BsrMatrix:
        """Allocate a BSR matrix with this pattern.

        The block order of the returned matrix is identical to
        :attr:`columns`, so :attr:`element_blocks` indexes its ``values``.

        Parameters
        ----------
        block_type : warp type
            Block type, e.g. :data:`rans_warp.types.mat66d`, or a scalar type
            for a CSR matrix.

        Returns
        -------
        warp.sparse.BsrMatrix
            Matrix with the pattern and zero values.
        """
        A = wps.bsr_zeros(self.n_rows, self.n_rows, block_type, device=self.device)
        rows = wp.empty(self.nnz, dtype=wp.int32, device=self.device)
        wp.launch(_uncompress_kernel, dim=self.n_rows, inputs=[self.offsets], outputs=[rows], device=self.device)
        wps.bsr_set_from_triplets(A, rows, self.columns, values=None, prune_numerical_zeros=False)
        A.nnz_sync()
        A.values.zero_()
        return A


@wp.kernel
def _diag_kernel(offsets: wp.array(dtype=wp.int32), columns: wp.array(dtype=wp.int32), out: wp.array(dtype=wp.int32)):
    i = wp.tid()
    out[i] = find_block(offsets, columns, i, i)


@wp.kernel
def _uncompress_kernel(offsets: wp.array(dtype=wp.int32), rows: wp.array(dtype=wp.int32)):
    i = wp.tid()
    for k in range(offsets[i], offsets[i + 1]):
        rows[k] = i


def build_sparsity(dmesh: DeviceMesh) -> SparsityPattern:
    """Build the P1 node-coupling pattern and the element-to-block maps.

    Parameters
    ----------
    dmesh : DeviceMesh
        Mesh on a device.

    Returns
    -------
    SparsityPattern
        Pattern including diagonal blocks for every node used by a cell.

    Notes
    -----
    Memory: the temporary triplet arrays hold :math:`\\sum_e n_v^2` pairs of
    ``int32`` (64 per hexahedron). For very large meshes this step can later
    be done in chunks.
    """
    dev = dmesh.device
    total = sum(c.shape[0] * c.shape[1] ** 2 for c in dmesh.cells.values())
    rows = wp.empty(total, dtype=wp.int32, device=dev)
    cols = wp.empty(total, dtype=wp.int32, device=dev)
    offset = 0
    for conn in dmesh.cells.values():
        ne, nv = conn.shape
        if ne:
            wp.launch(_element_triplets_kernel, dim=(ne, nv, nv), inputs=[conn, offset], outputs=[rows, cols], device=dev)
        offset += ne * nv * nv

    pattern = wps.bsr_zeros(dmesh.n_nodes, dmesh.n_nodes, wp.float32, device=dev)
    wps.bsr_set_from_triplets(pattern, rows, cols, values=None, prune_numerical_zeros=False)
    nnz = pattern.nnz_sync()
    offsets = wp.clone(pattern.offsets[: dmesh.n_nodes + 1])
    columns = wp.clone(pattern.columns[:nnz])
    del pattern, rows, cols

    blocks = {}
    for ct, conn in dmesh.cells.items():
        ne, nv = conn.shape
        b = wp.empty((ne, nv * nv), dtype=wp.int32, device=dev)
        if ne:
            wp.launch(_element_blocks_kernel, dim=(ne, nv, nv), inputs=[conn, offsets, columns], outputs=[b], device=dev)
        blocks[ct] = b
    return SparsityPattern(dmesh.n_nodes, nnz, offsets, columns, blocks, dev)
