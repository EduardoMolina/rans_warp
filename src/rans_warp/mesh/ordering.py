"""Node renumbering.

The quality of ILU(0) (:mod:`rans_warp.linalg.precond.ilu`) depends on the
node ordering. Grid generators and the box generators of
:mod:`rans_warp.mesh.generators` number nodes plane by plane, which on
boundary-layer grids puts the strongly coupled wall-normal neighbors far
apart in the ordering. :func:`rcm_order` gives the reverse Cuthill-McKee
ordering of the node graph (SciPy), which keeps neighbors close and reduces
the profile; :func:`renumber_nodes` applies a permutation to a mesh.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sps
from scipy.sparse.csgraph import reverse_cuthill_mckee

from rans_warp.mesh.mesh import UnstructuredMesh

__all__ = ["node_graph", "rcm_order", "renumber_nodes"]

_BLOCK_ROWS = 1 << 20  # rows of the node graph that one thread builds at a time
_MAX_THREADS = 32  # each holds work arrays of a few bytes per node of the mesh


def _threads(tasks: int) -> int:
    """Threads for independent NumPy and SciPy work (both release the interpreter lock in their loops)."""
    usable = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    return max(1, min(tasks, usable, _MAX_THREADS))


def node_graph(mesh: UnstructuredMesh) -> sps.csr_matrix:
    """Symmetric node adjacency of the P1 element stencil (nodes sharing a cell).

    Parameters
    ----------
    mesh : UnstructuredMesh
        The mesh.

    Returns
    -------
    scipy.sparse.csr_matrix
        ``(n_nodes, n_nodes)`` boolean pattern, diagonal included.
    """
    n, cells = mesh.n_nodes, list(mesh.cells.values())
    size = np.concatenate([np.zeros(0, np.int64), *(np.full(len(c), c.shape[1], dtype=np.int64) for c in cells)])
    nodes = np.concatenate([np.zeros(0, np.int32), *(c.ravel() for c in cells)])
    start = np.concatenate([[0], np.cumsum(size)])
    # cell -> node and node -> cell incidence; the node graph is the pattern of their product, built in blocks of rows
    cell_nodes = sps.csr_matrix((np.ones(len(nodes), dtype=bool), nodes, start), shape=(len(size), n))
    node_cells = cell_nodes.T.tocsr()

    def block(first: int) -> tuple[np.ndarray, np.ndarray]:
        g = node_cells[first:first + _BLOCK_ROWS] @ cell_nodes
        g.sort_indices()
        return np.diff(g.indptr), g.indices

    firsts = range(0, n, _BLOCK_ROWS)
    with ThreadPoolExecutor(_threads(len(firsts))) as pool:
        parts = list(pool.map(block, firsts))
    offsets = np.zeros(n + 1, dtype=np.int64)
    if n:
        np.cumsum(np.concatenate([count for count, _ in parts]), out=offsets[1:])
    columns = np.concatenate([c for _, c in parts]) if parts else np.zeros(0, np.int32)
    return sps.csr_matrix((np.ones(len(columns), dtype=np.int8), columns, offsets), shape=(n, n))


def rcm_order(mesh: UnstructuredMesh) -> np.ndarray:
    """Reverse Cuthill-McKee ordering of the nodes.

    Parameters
    ----------
    mesh : UnstructuredMesh
        The mesh.

    Returns
    -------
    numpy.ndarray
        ``perm``: the old index of each new node.
    """
    return np.asarray(reverse_cuthill_mckee(node_graph(mesh), symmetric_mode=True), dtype=np.int64)


def renumber_nodes(mesh: UnstructuredMesh, perm: np.ndarray) -> UnstructuredMesh:
    """A copy of the mesh with nodes renumbered.

    Parameters
    ----------
    mesh : UnstructuredMesh
        The mesh.
    perm : numpy.ndarray
        Old index of each new node (a permutation of ``range(n_nodes)``).

    Returns
    -------
    UnstructuredMesh
        The renumbered mesh: node ``k`` is old node ``perm[k]``.

    Raises
    ------
    ValueError
        If ``perm`` is not a permutation.
    """
    perm = np.asarray(perm, dtype=np.int64)
    if perm.shape != (mesh.n_nodes,) or not np.array_equal(np.sort(perm), np.arange(mesh.n_nodes)):
        raise ValueError("perm must be a permutation of the node indices")
    inv = np.empty_like(perm)
    inv[perm] = np.arange(len(perm))
    return UnstructuredMesh(mesh.coords[perm], {ct: inv[c] for ct, c in mesh.cells.items()},
                            {ft: inv[f] for ft, f in mesh.faces.items()},
                            {ft: m.copy() for ft, m in mesh.face_markers.items()}, list(mesh.markers))
