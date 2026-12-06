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

import numpy as np
import scipy.sparse as sps
from scipy.sparse.csgraph import reverse_cuthill_mckee

from rans_warp.mesh.mesh import UnstructuredMesh

__all__ = ["node_graph", "rcm_order", "renumber_nodes"]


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
    rows, cols = [], []
    for conn in mesh.cells.values():
        nn = conn.shape[1]
        rows.append(np.repeat(conn, nn, axis=1).ravel())
        cols.append(np.tile(conn, (1, nn)).ravel())
    r, c = np.concatenate(rows), np.concatenate(cols)
    g = sps.csr_matrix((np.ones(len(r), dtype=np.int8), (r, c)), shape=(mesh.n_nodes, mesh.n_nodes))
    g.sum_duplicates()
    return g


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
