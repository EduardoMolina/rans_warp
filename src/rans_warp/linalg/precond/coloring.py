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
    cluster = np.zeros(len(coords), dtype=np.int32)
    count = 0
    todo = [(np.arange(len(coords), dtype=np.int32), np.asarray(coords, dtype=np.float64))] if len(coords) else []
    while todo:
        idx, x = todo.pop()
        if len(idx) <= size:
            cluster[idx] = count
            count += 1
            continue
        axis = int(np.argmax(x.max(axis=0) - x.min(axis=0)))
        half = len(idx) // 2
        order = np.argpartition(x[:, axis], half)
        for part in (order[half:], order[:half]):
            todo.append((idx[part], x[part]))
    return cluster, count


def _greedy_colors(graph: sps.csr_matrix) -> np.ndarray:
    """Color of every vertex, the smallest one that no colored neighbor has; vertices with most neighbors first."""
    color = np.full(graph.shape[0], -1, dtype=np.int64)
    offsets, neighbors = graph.indptr.tolist(), graph.indices
    for v in np.argsort(-np.diff(graph.indptr), kind="stable").tolist():
        used = set(color[neighbors[offsets[v]:offsets[v + 1]]].tolist())
        c = 0
        while c in used:
            c += 1
        color[v] = c
    return color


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
