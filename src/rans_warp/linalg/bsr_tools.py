"""Helpers for sparse matrices assembled on a fixed pattern.

Strong (Dirichlet) conditions are imposed by **row replacement**: the row of
a constrained node is replaced by the identity row and its right-hand side
by the prescribed value. This keeps the sparsity pattern (and the
element-to-block map) untouched, unlike :func:`warp.fem.project_linear_system`,
which rebuilds the matrix structure on every call.
"""

from __future__ import annotations

import numpy as np
import warp as wp
import warp.sparse as wps

__all__ = ["apply_dirichlet_rows", "csr_to_scipy"]


@wp.kernel
def _dirichlet_rows_kernel(
    offsets: wp.array(dtype=wp.int32),
    columns: wp.array(dtype=wp.int32),
    values: wp.array(dtype=wp.float64),
    nodes: wp.array(dtype=wp.int32),
    prescribed: wp.array(dtype=wp.float64),
    rhs: wp.array(dtype=wp.float64),
):
    k = wp.tid()
    i = nodes[k]
    for p in range(offsets[i], offsets[i + 1]):
        if columns[p] == i:
            values[p] = wp.float64(1.0)
        else:
            values[p] = wp.float64(0.0)
    rhs[i] = prescribed[k]


def apply_dirichlet_rows(A: wps.BsrMatrix, rhs: wp.array, nodes, values) -> None:
    """Replace the rows of constrained nodes by identity rows, in place.

    Parameters
    ----------
    A : warp.sparse.BsrMatrix
        Scalar (CSR) float64 matrix with a diagonal entry in every
        constrained row.
    rhs : warp.array
        float64 right-hand side, modified in place.
    nodes : array_like of int
        Constrained nodes.
    values : array_like of float
        Prescribed values, one per constrained node.

    Raises
    ------
    ValueError
        If ``A`` is not a scalar float64 matrix or the sizes disagree.
    """
    if A.block_shape != (1, 1) or A.scalar_type != wp.float64:
        raise ValueError("apply_dirichlet_rows expects a scalar float64 (CSR) matrix.")
    nodes = np.asarray(nodes, dtype=np.int32)
    values = np.asarray(values, dtype=np.float64)
    if nodes.shape != values.shape:
        raise ValueError("nodes and values must have the same length.")
    if len(nodes) == 0:
        return
    dev = A.device
    wp.launch(
        _dirichlet_rows_kernel,
        dim=len(nodes),
        inputs=[A.offsets, A.columns, A.values, wp.array(nodes, dtype=wp.int32, device=dev),
                wp.array(values, dtype=wp.float64, device=dev)],
        outputs=[rhs],
        device=dev,
    )


def csr_to_scipy(A: wps.BsrMatrix):
    """Copy a scalar Warp CSR matrix to a SciPy CSR matrix (for tests and debugging).

    Parameters
    ----------
    A : warp.sparse.BsrMatrix
        Matrix with 1x1 blocks.

    Returns
    -------
    scipy.sparse.csr_matrix
        Host copy.
    """
    import scipy.sparse as sps

    nnz = A.nnz_sync()
    offsets = A.offsets.numpy()[: A.nrow + 1]
    columns = A.columns.numpy()[:nnz]
    values = A.values.numpy()[:nnz].reshape(nnz)
    return sps.csr_matrix((values, columns, offsets), shape=A.shape)
