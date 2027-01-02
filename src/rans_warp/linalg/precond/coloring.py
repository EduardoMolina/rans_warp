"""Node ordering with few levels for the level-scheduled ILU(0) on GPUs.

A level-scheduled factorization or triangular solve needs one kernel launch per
level. With a reverse Cuthill-McKee ordering the number of levels grows with the
size of the grid: 11,262 in each direction for the 7.4 million nodes that one of
eight GPUs holds of a grid of 59 million, so that the launches take far longer
than the arithmetic.

Here the rows are renumbered for the factorization only (algebraic block
multicolor ordering, :cite:t:`iwashita2012`):

1. The nodes are divided into clusters of at most ``size`` nodes by halving them
   again and again normal to their longest side. The clusters are compact in
   space, so a boundary layer, thin in physical space, is not cut across: the
   strong couplings normal to the wall stay inside a cluster.
2. The clusters are colored greedily, so that no two coupled clusters share a color.
3. The rows are numbered color by color, cluster by cluster, and within a cluster
   in the order they had.

Clusters of one color do not depend on each other. The number of levels is then
at most the number of colors times the number of levels within a cluster, whatever
the size of the grid. The price is a somewhat weaker preconditioner, since the
factors drop more fill between clusters.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sps

__all__ = ["CLUSTER_SIZE", "ClusterOrdering", "cluster_ordering", "compact_clusters"]

#: Nodes per cluster. Smaller clusters give fewer levels and more Krylov vectors.
CLUSTER_SIZE = 128

#: Pieces of at most this many nodes are halved all together.
_PIECE = 4096


@dataclass(frozen=True)
class ClusterOrdering:
    """A renumbered sparsity pattern.

    Attributes
    ----------
    rows : numpy.ndarray
        Original row of every new row (``int32``).
    offsets, columns : numpy.ndarray
        The pattern in the new numbering, columns sorted within the rows (``int32``).
    blocks : numpy.ndarray
        Original index of every block of the new pattern (``int32``).
    n_clusters, n_colors : int
        Number of clusters and of colors.
    """

    rows: np.ndarray
    offsets: np.ndarray
    columns: np.ndarray
    blocks: np.ndarray
    n_clusters: int
    n_colors: int


def compact_clusters(coords: np.ndarray, size: int) -> tuple[np.ndarray, int]:
    """Divide points into compact clusters by recursive halving.

    Parameters
    ----------
    coords : numpy.ndarray
        Points, shape ``(n, 3)``.
    size : int
        Largest number of points in a cluster.

    Returns
    -------
    cluster : numpy.ndarray
        Cluster of every point (``int32``).
    n_clusters : int
        Number of clusters.

    Raises
    ------
    ValueError
        For ``size < 1``.
    """
    if size < 1:
        raise ValueError(f"the cluster size must be at least 1, got {size}")
    x = np.asarray(coords, dtype=np.float64)
    order = np.arange(len(x), dtype=np.int32)  # every cluster is a range of it
    pieces = []
    todo = [(0, len(x))] if len(x) else []
    while todo:
        a, b = todo.pop()
        if b - a <= max(size, _PIECE):
            pieces.append((a, b - a))
            continue
        idx = order[a:b]
        y = x[idx]
        axis = int(np.argmax(y.max(axis=0) - y.min(axis=0)))
        half = (b - a) // 2
        order[a:b] = idx[np.argpartition(y[:, axis], half)]
        todo += [(a + half, b), (a, a + half)]
    start, length = np.array(pieces, dtype=np.int64).reshape(-1, 2).T
    # all small pieces at once, one per row: one by one, the threads of several partitions would wait for each
    # other at the interpreter lock
    while len(start) and length.max() > size:
        split = length > size
        a, n = start[split], length[split]
        k = np.arange(n.max())
        used = k < n[:, None]
        at = np.where(used, a[:, None] + k, a[:, None])  # shorter rows repeat their first node
        idx = order[at]
        y = x[idx]
        axis = np.argmax(y.max(axis=1) - y.min(axis=1), axis=1)
        along = np.take_along_axis(y, axis[:, None, None], axis=2)[:, :, 0]
        along[~used] = np.inf
        order[at[used]] = np.take_along_axis(idx, np.argsort(along, axis=1), axis=1)[used]
        start = np.concatenate([start[~split], a, a + n // 2])
        length = np.concatenate([length[~split], n // 2, n - n // 2])
    by_start = np.argsort(start)
    cluster = np.empty(len(x), dtype=np.int32)
    cluster[order] = np.repeat(np.arange(len(start), dtype=np.int32), length[by_start])
    return cluster, len(start)


def _greedy_colors(graph: sps.csr_matrix) -> np.ndarray:
    """Color of every vertex, the smallest one that no colored neighbor has; vertices with most neighbors first."""
    color = [-1] * graph.shape[0]  # lists: NumPy calls on a few entries are slower, above all in several threads
    offsets, neighbors = graph.indptr.tolist(), graph.indices.tolist()
    for v in np.argsort(-np.diff(graph.indptr), kind="stable").tolist():
        used = {color[w] for w in neighbors[offsets[v]:offsets[v + 1]]}
        c = 0
        while c in used:
            c += 1
        color[v] = c
    return np.array(color, dtype=np.int64)


def cluster_ordering(offsets: np.ndarray, columns: np.ndarray, coords: np.ndarray | None = None,
                     size: int = CLUSTER_SIZE) -> ClusterOrdering:
    """Renumber the rows of a pattern by colored clusters.

    Parameters
    ----------
    offsets, columns : numpy.ndarray
        CSR pattern, structurally symmetric.
    coords : numpy.ndarray, optional
        Node coordinates, from which the clusters are built. Without them, clusters are
        ``size`` consecutive rows.
    size : int, optional
        Largest number of nodes in a cluster.

    Returns
    -------
    ClusterOrdering
        The new numbering and pattern.

    Raises
    ------
    ValueError
        For ``size < 1``.
    """
    if size < 1:
        raise ValueError(f"the cluster size must be at least 1, got {size}")
    n = len(offsets) - 1
    if coords is None:
        cluster, n_clusters = np.arange(n, dtype=np.int32) // size, -(-n // size)
    else:
        cluster, n_clusters = compact_clusters(coords, size)
    member = sps.csr_matrix((np.ones(n, dtype=bool), cluster, np.arange(n + 1)), shape=(n, n_clusters))
    pattern = sps.csr_matrix((np.ones(len(columns), dtype=bool), columns, offsets), shape=(n, n))
    color = _greedy_colors((member.T.tocsr() @ (pattern @ member)).tocsr())
    del pattern
    # by color, then cluster, then the old number (stable sorts)
    of_cluster = np.empty(n_clusters, dtype=np.int64)
    of_cluster[np.argsort(color, kind="stable")] = np.arange(n_clusters)
    rows = np.argsort(of_cluster[cluster], kind="stable").astype(np.int32)
    new = np.empty(n, dtype=np.int32)
    new[rows] = np.arange(n, dtype=np.int32)
    # the block indices travel as the values of a matrix whose rows are permuted and whose columns are renumbered
    g = sps.csr_matrix((np.arange(len(columns), dtype=np.int32), columns, offsets), shape=(n, n))[rows]
    g.indices = new[g.indices]
    g.has_sorted_indices = False
    g.sort_indices()
    return ClusterOrdering(rows, g.indptr.astype(np.int32), g.indices.astype(np.int32), g.data, n_clusters,
                           int(color.max()) + 1 if n_clusters else 0)
