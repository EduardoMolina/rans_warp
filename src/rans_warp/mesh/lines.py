"""Lines of strongly coupled nodes for the line-implicit preconditioner (M4).

In stretched boundary-layer cells the discrete coupling between two nodes
grows like the inverse of their distance, so the short wall-normal edges
dominate. A *line* is a chain of nodes joined by such edges, normally
starting at a wall. Lines are built from the geometry only (Mavriplis-type
construction), once per mesh:

1. For every node :math:`c`, :math:`m_c` is the median length of its edges
   (all node pairs coupled by the sparsity pattern) and :math:`s_c` the
   shortest one. The anisotropy of a node is :math:`a_c = m_c / s_c`.
2. Nodes are visited in order of decreasing anisotropy (wall nodes of
   boundary-layer grids first). An unassigned node starts a new line, which
   is grown from it in both directions.
3. From the current end :math:`c` (reached in direction :math:`\\mathbf d`)
   the line steps to the closest unassigned neighbour :math:`j` whose edge
   direction satisfies :math:`\\cos(\\mathbf d, \\mathbf x_j - \\mathbf x_c) \\ge`
   ``min_cos`` (the line keeps going straight; no condition for the first
   step), provided that

   * the edge is short compared with the others of :math:`c`:
     :math:`m_c \\ge` ``aspect`` :math:`\\cdot |\\mathbf x_j - \\mathbf x_c|`, and
   * the coupling is mutual: :math:`|\\mathbf x_j - \\mathbf x_c| \\le`
     ``reciprocity`` :math:`\\cdot s_j`.

   Otherwise this end of the line stops. After the first direction, growth
   restarts from the first node in the opposite direction.
4. Nodes that never join a longer line form lines of one node.

Every node belongs to exactly one line, and consecutive nodes of a line are
coupled in the pattern. Growth is sequential (it depends on which nodes are
already taken), so it runs as one kernel thread on the CPU device; Warp has
no graph algorithms to build on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import warp as wp

from rans_warp.mesh.connectivity import SparsityPattern

__all__ = ["LineSet", "build_lines", "edge_length_stats"]


@dataclass
class LineSet:
    """Partition of the nodes into ordered lines.

    Attributes
    ----------
    offsets : numpy.ndarray
        Start of each line in :attr:`nodes` (``int32``, length ``n_lines + 1``).
    nodes : numpy.ndarray
        Nodes of all lines, line after line, in line order (``int32``,
        a permutation of the nodes).
    """

    offsets: np.ndarray
    nodes: np.ndarray

    @property
    def n_lines(self) -> int:
        """int: Number of lines (including one-node lines)."""
        return len(self.offsets) - 1

    def lengths(self) -> np.ndarray:
        """Number of nodes of each line.

        Returns
        -------
        numpy.ndarray
            ``int`` array of shape ``(n_lines,)``.
        """
        return np.diff(self.offsets)

    def line_of(self) -> np.ndarray:
        """Line index of every node.

        Returns
        -------
        numpy.ndarray
            ``int`` array of shape ``(n_nodes,)``.
        """
        out = np.empty(len(self.nodes), dtype=np.int64)
        out[self.nodes] = np.repeat(np.arange(self.n_lines), self.lengths())
        return out

    def coverage(self) -> float:
        """Fraction of the nodes on lines of two or more nodes.

        Returns
        -------
        float
            Between 0 and 1.
        """
        lens = self.lengths()
        return float(lens[lens > 1].sum() / max(len(self.nodes), 1))

    @staticmethod
    def from_lists(lines, n_nodes: int) -> LineSet:
        """Build a line set from explicit node lists; missing nodes become one-node lines.

        Parameters
        ----------
        lines : iterable of sequence of int
            Ordered nodes of each line.
        n_nodes : int
            Total number of nodes.

        Returns
        -------
        LineSet
            The line set.

        Raises
        ------
        ValueError
            If a node appears twice.
        """
        lines = [list(map(int, ln)) for ln in lines]
        used = np.zeros(n_nodes, dtype=bool)
        for ln in lines:
            if used[ln].any() or len(set(ln)) != len(ln):
                raise ValueError("A node appears in more than one line.")
            used[ln] = True
        lines += [[i] for i in np.nonzero(~used)[0]]
        offsets = np.zeros(len(lines) + 1, dtype=np.int32)
        np.cumsum([len(ln) for ln in lines], out=offsets[1:])
        return LineSet(offsets, np.concatenate([np.asarray(ln, dtype=np.int32) for ln in lines]))


def edge_length_stats(coords: np.ndarray, offsets: np.ndarray, columns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median and shortest edge length of every node.

    Parameters
    ----------
    coords : numpy.ndarray
        Node coordinates, shape ``(n, 3)``.
    offsets, columns : numpy.ndarray
        CSR node-to-node pattern (the diagonal is ignored).

    Returns
    -------
    median, shortest : numpy.ndarray
        Per node (``inf`` for a node without edges). For an even number of
        edges the upper median is used.
    """
    n = len(offsets) - 1
    rows = np.repeat(np.arange(n), np.diff(offsets))
    keep = columns != rows
    rows, cols = rows[keep], columns[keep]
    length = np.linalg.norm(coords[cols] - coords[rows], axis=1)
    order = np.lexsort((length, rows))
    count = np.bincount(rows, minlength=n)
    start = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(count, out=start[1:])
    med = np.full(n, np.inf)
    short = np.full(n, np.inf)
    has = count > 0
    sorted_len = length[order]
    med[has] = sorted_len[start[:-1][has] + count[has] // 2]
    short[has] = sorted_len[start[:-1][has]]
    return med, short


@wp.func
def _grow(c0: int, d0: wp.vec3d, line: int, coords: wp.array(dtype=wp.vec3d), offsets: wp.array(dtype=wp.int32),
          columns: wp.array(dtype=wp.int32), med: wp.array(dtype=wp.float64), shortest: wp.array(dtype=wp.float64),
          aspect: wp.float64, reciprocity: wp.float64, min_cos: wp.float64, line_of: wp.array(dtype=wp.int32),
          buf: wp.array(dtype=wp.int32)) -> int:
    c = c0
    d = d0
    cnt = int(0)
    while True:
        best = int(-1)
        best_len = wp.float64(1.0e300)
        for p in range(offsets[c], offsets[c + 1]):
            k = columns[p]
            if k != c and line_of[k] < 0:
                e = coords[k] - coords[c]
                L = wp.length(e)
                ok = L < best_len
                if ok and wp.length(d) > wp.float64(0.0):
                    ok = wp.dot(e, d) >= min_cos * L
                if ok:
                    best = k
                    best_len = L
        if best < 0:
            break
        if med[c] < aspect * best_len or best_len > reciprocity * shortest[best]:
            break
        line_of[best] = line
        buf[cnt] = best
        cnt += 1
        d = (coords[best] - coords[c]) / best_len
        c = best
    return cnt


@wp.kernel
def _lines_kernel(order: wp.array(dtype=wp.int32), coords: wp.array(dtype=wp.vec3d), offsets: wp.array(dtype=wp.int32),
                  columns: wp.array(dtype=wp.int32), med: wp.array(dtype=wp.float64),
                  shortest: wp.array(dtype=wp.float64), aspect: wp.float64, reciprocity: wp.float64,
                  min_cos: wp.float64, line_of: wp.array(dtype=wp.int32), buf_f: wp.array(dtype=wp.int32),
                  buf_b: wp.array(dtype=wp.int32), nodes: wp.array(dtype=wp.int32),
                  line_offsets: wp.array(dtype=wp.int32), n_lines: wp.array(dtype=wp.int32)):
    # sequential: one thread visits the nodes in the given order
    cursor = int(0)
    nl = int(0)
    for t in range(order.shape[0]):
        s = order[t]
        if line_of[s] < 0:
            line_of[s] = nl
            nf = _grow(s, wp.vec3d(), nl, coords, offsets, columns, med, shortest, aspect, reciprocity, min_cos,
                       line_of, buf_f)
            d1 = wp.vec3d()
            if nf > 0:
                d1 = wp.normalize(coords[s] - coords[buf_f[0]])  # opposite of the first step
            nb = int(0)
            if nf > 0:
                nb = _grow(s, d1, nl, coords, offsets, columns, med, shortest, aspect, reciprocity, min_cos, line_of,
                           buf_b)
            line_offsets[nl] = cursor
            for q in range(nb):
                nodes[cursor] = buf_b[nb - 1 - q]
                cursor += 1
            nodes[cursor] = s
            cursor += 1
            for q in range(nf):
                nodes[cursor] = buf_f[q]
                cursor += 1
            nl += 1
    line_offsets[nl] = cursor
    n_lines[0] = nl


def build_lines(coords: np.ndarray, pattern: SparsityPattern, aspect: float = 4.0, reciprocity: float = 2.0,
                min_cos: float = 0.7) -> LineSet:
    """Build the lines of a mesh (see the module description).

    Parameters
    ----------
    coords : numpy.ndarray
        Node coordinates, shape ``(n, 3)``.
    pattern : SparsityPattern
        Node coupling (the Jacobian pattern).
    aspect : float, optional
        Smallest ratio of a node's median edge length to the length of the
        edge that continues the line.
    reciprocity : float, optional
        Largest ratio of that edge to the shortest edge of the next node.
    min_cos : float, optional
        Smallest cosine of the turning angle between consecutive edges.

    Returns
    -------
    LineSet
        Lines covering all nodes.

    Raises
    ------
    ValueError
        For ``aspect`` or ``reciprocity`` below 1.
    """
    if aspect < 1.0 or reciprocity < 1.0:
        raise ValueError("aspect and reciprocity must be at least 1")
    cpu = wp.get_device("cpu")
    offsets = pattern.offsets.numpy()
    columns = pattern.columns.numpy()
    coords = np.asarray(coords, dtype=np.float64)
    n = len(offsets) - 1
    med, short = edge_length_stats(coords, offsets, columns)
    with np.errstate(invalid="ignore"):
        aniso = np.where(np.isfinite(short) & (short > 0), med / short, 0.0)
    order = np.argsort(-aniso, kind="stable").astype(np.int32)

    def arr(a, dt):
        return wp.array(a, dtype=dt, device=cpu)

    line_of = wp.full(n, -1, dtype=wp.int32, device=cpu)
    nodes = wp.zeros(n, dtype=wp.int32, device=cpu)
    line_offsets = wp.zeros(n + 1, dtype=wp.int32, device=cpu)
    n_lines = wp.zeros(1, dtype=wp.int32, device=cpu)
    wp.launch(_lines_kernel, dim=1,
              inputs=[arr(order, wp.int32), arr(coords, wp.vec3d), arr(offsets, wp.int32), arr(columns, wp.int32),
                      arr(med, wp.float64), arr(short, wp.float64), wp.float64(aspect), wp.float64(reciprocity),
                      wp.float64(min_cos), line_of, wp.zeros(n, dtype=wp.int32, device=cpu),
                      wp.zeros(n, dtype=wp.int32, device=cpu), nodes, line_offsets, n_lines], device=cpu)
    nl = int(n_lines.numpy()[0])
    return LineSet(line_offsets.numpy()[: nl + 1].copy(), nodes.numpy())
