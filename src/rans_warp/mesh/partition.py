"""Mesh partitioning for multi-device runs (milestone M7).

The nodes are split into ``n_parts`` disjoint sets of **owned** nodes, by
recursive coordinate bisection (:func:`rcb_partition`, no dependency) or by
METIS (:func:`metis_partition`, optional ``pymetis``). Each partition then
gets a self-contained local :class:`~rans_warp.mesh.mesh.UnstructuredMesh`:

* its cells are the cells within ``overlap`` layers of its owned nodes:
  layer 1 holds the cells that touch an owned node, layer :math:`k` the cells
  that touch a node first reached by layer :math:`k-1`;
* its nodes are the nodes of these cells. A node's **level** is the layer
  that first reached it (0 for owned nodes); nodes of level :math:`\\ge 1` are
  **halo** nodes, owned by another partition;
* its boundary faces are the global boundary faces whose owning cell is local,
  with every global marker kept (also those with no local face).

Local node numbering puts the owned nodes first, then the halo nodes level by
level, each group in global order (an RCM order of the global mesh carries
over). The nodes of levels :math:`\\le k` are therefore the prefix
``[0, level_offsets[k + 1])``.

Every partition evaluates the residual (and Jacobian) of its whole local mesh
with the serial kernels ("owner computes" with redundant work in the halo).
The row of a node of level :math:`d` sees all its cells when
:math:`d \\le` ``overlap`` :math:`- 1`. Terms that reach further than one cell
need more layers: the reconstructed viscous flux of the SUPG strong residual
(patch recovery over two rings of cells at boundary nodes) needs 3, so that the
rows of the owned nodes equal the serial rows to round-off (tested). Halo
values are refreshed from their owners by a halo exchange
(:class:`rans_warp.linalg.distributed.HaloExchange`), using the send and
receive lists stored here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sps

from rans_warp.mesh.elements import CellType, FaceType
from rans_warp.mesh.mesh import UnstructuredMesh
from rans_warp.mesh.ordering import node_graph
from rans_warp.mesh.topology import _match, exterior_faces

__all__ = [
    "METHODS",
    "Partition",
    "PartitionedMesh",
    "metis_partition",
    "partition_mesh",
    "partition_nodes",
    "rcb_partition",
]

#: Accepted partitioning methods.
METHODS = ("rcb", "metis")


# ----------------------------------------------------------------------------
# Node partitioners
# ----------------------------------------------------------------------------
def rcb_partition(coords: np.ndarray, n_parts: int) -> np.ndarray:
    """Recursive coordinate bisection of points.

    A set that must be split into :math:`k` parts is cut normal to its longest
    bounding-box side, at the quantile :math:`\\lfloor k/2 \\rfloor / k`, and
    both halves are split recursively. Part sizes differ by at most one point
    per cut level, for any :math:`k` (not only powers of two).

    Parameters
    ----------
    coords : numpy.ndarray
        Point coordinates, shape ``(n, 3)``.
    n_parts : int
        Number of parts (``1 <= n_parts <= n``).

    Returns
    -------
    numpy.ndarray
        ``int32`` part index of every point.

    Raises
    ------
    ValueError
        If ``n_parts`` is out of range.
    """
    coords = np.asarray(coords, dtype=np.float64)
    n = len(coords)
    if not 1 <= n_parts <= max(n, 1):
        raise ValueError(f"n_parts must be in [1, {n}], got {n_parts}")
    part = np.zeros(n, dtype=np.int32)

    def split(idx: np.ndarray, k: int, first: int) -> None:
        if k == 1:
            part[idx] = first
            return
        x = coords[idx]
        axis = int(np.argmax(x.max(axis=0) - x.min(axis=0)))
        k_left = k // 2
        n_left = int(round(len(idx) * k_left / k))
        # stable order: ties broken by node index, so results are reproducible
        order = np.lexsort((idx, x[:, axis]))
        split(idx[order[:n_left]], k_left, first)
        split(idx[order[n_left:]], k - k_left, first + k_left)

    split(np.arange(n), n_parts, 0)
    return part


def metis_partition(mesh: UnstructuredMesh, n_parts: int, seed: int = 0) -> np.ndarray:
    """METIS k-way partition of the node graph (needs ``pymetis``).

    Parameters
    ----------
    mesh : UnstructuredMesh
        The mesh; its P1 node graph (:func:`rans_warp.mesh.ordering.node_graph`)
        is partitioned.
    n_parts : int
        Number of parts.
    seed : int, optional
        METIS random seed.

    Returns
    -------
    numpy.ndarray
        ``int32`` part index of every node.

    Raises
    ------
    ImportError
        If ``pymetis`` is not installed (``pip install rans-warp[partition]``).
    """
    try:
        import pymetis  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("method='metis' needs pymetis: pip install pymetis") from exc
    if n_parts == 1:
        return np.zeros(mesh.n_nodes, dtype=np.int32)
    g = node_graph(mesh).tolil()
    g.setdiag(0)
    g = sps.csr_matrix(g)
    g.eliminate_zeros()
    opts = pymetis.Options(seed=seed)
    if hasattr(pymetis, "CSRAdjacency"):  # pymetis >= 2025
        _, parts = pymetis.part_graph(n_parts, pymetis.CSRAdjacency(g.indptr, g.indices), options=opts)
    else:  # pragma: no cover - older pymetis
        _, parts = pymetis.part_graph(n_parts, xadj=g.indptr, adjncy=g.indices, options=opts)
    return np.asarray(parts, dtype=np.int32)


def partition_nodes(mesh: UnstructuredMesh, n_parts: int, method: str = "rcb") -> np.ndarray:
    """Owner partition of every node.

    Parameters
    ----------
    mesh : UnstructuredMesh
        The mesh.
    n_parts : int
        Number of parts.
    method : {"rcb", "metis"}, optional
        Recursive coordinate bisection (default) or METIS.

    Returns
    -------
    numpy.ndarray
        ``int32`` part index of every node.

    Raises
    ------
    ValueError
        For an unknown method, or a part without nodes.
    """
    if method == "rcb":
        owner = rcb_partition(mesh.coords, n_parts)
    elif method == "metis":
        owner = metis_partition(mesh, n_parts)
    else:
        raise ValueError(f"Unknown partitioning method {method!r}; choose from {METHODS}")
    counts = np.bincount(owner, minlength=n_parts)
    if np.any(counts == 0):
        raise ValueError(f"Partitioning produced empty parts: node counts {counts.tolist()}")
    return owner


# ----------------------------------------------------------------------------
# Partition data
# ----------------------------------------------------------------------------
@dataclass
class Partition:
    """One partition: a local mesh with owned and halo nodes.

    Attributes
    ----------
    index : int
        Partition number.
    mesh : UnstructuredMesh
        Local mesh (local node numbering, all global markers).
    global_nodes : numpy.ndarray
        Global index of every local node (``int64``); owned nodes first, then
        halo nodes level by level.
    n_owned : int
        Number of owned nodes (local indices ``[0, n_owned)``).
    level_offsets : numpy.ndarray
        ``level_offsets[k]`` is the first local node of level :math:`k`;
        length ``overlap + 2`` (the last entry is the number of local nodes).
    global_cells : dict of CellType to numpy.ndarray
        Global index (within its type) of every local cell.
    recv : dict of int to numpy.ndarray
        For each neighbor partition ``q``: local indices of the halo nodes owned
        by ``q``, in the order ``q`` sends them.
    send : dict of int to numpy.ndarray
        For each neighbor partition ``q``: local indices of owned nodes that are
        halo nodes of ``q``, in the order ``q`` receives them.
    """

    index: int
    mesh: UnstructuredMesh
    global_nodes: np.ndarray
    n_owned: int
    level_offsets: np.ndarray
    global_cells: dict[CellType, np.ndarray]
    recv: dict[int, np.ndarray] = field(default_factory=dict)
    send: dict[int, np.ndarray] = field(default_factory=dict)

    @property
    def n_local(self) -> int:
        """int: Number of local nodes (owned and halo)."""
        return len(self.global_nodes)

    @property
    def n_halo(self) -> int:
        """int: Number of halo nodes."""
        return self.n_local - self.n_owned

    @property
    def neighbors(self) -> list[int]:
        """list of int: Partitions this one exchanges halo values with."""
        return sorted(set(self.recv) | set(self.send))

    def n_up_to_level(self, level: int) -> int:
        """Number of local nodes of level :math:`\\le` ``level`` (a prefix of the local numbering)."""
        level = min(max(int(level), 0), len(self.level_offsets) - 2)
        return int(self.level_offsets[level + 1])


@dataclass
class PartitionedMesh:
    """A mesh split into overlapping partitions.

    Attributes
    ----------
    mesh : UnstructuredMesh
        The global mesh.
    owner : numpy.ndarray
        Owner partition of every global node (``int32``).
    parts : list of Partition
        The partitions.
    overlap : int
        Layers of cells around the owned nodes of each partition.
    method : str
        Partitioning method.
    """

    mesh: UnstructuredMesh
    owner: np.ndarray
    parts: list[Partition]
    overlap: int
    method: str

    @property
    def n_parts(self) -> int:
        """int: Number of partitions."""
        return len(self.parts)

    def scatter(self, values: np.ndarray) -> list[np.ndarray]:
        """Local copies (owned and halo nodes) of a global nodal array.

        Parameters
        ----------
        values : numpy.ndarray
            Global array, first axis over the nodes.

        Returns
        -------
        list of numpy.ndarray
            One array per partition, first axis over its local nodes.
        """
        values = np.asarray(values)
        return [values[p.global_nodes] for p in self.parts]

    def gather(self, local: list[np.ndarray]) -> np.ndarray:
        """Global array from the owned values of local arrays.

        Parameters
        ----------
        local : list of numpy.ndarray
            One array per partition (local nodes, or at least the owned prefix).

        Returns
        -------
        numpy.ndarray
            Global array.
        """
        first = np.asarray(local[0])
        out = np.empty((self.mesh.n_nodes, *first.shape[1:]), dtype=first.dtype)
        for p, a in zip(self.parts, local):
            out[p.global_nodes[: p.n_owned]] = np.asarray(a)[: p.n_owned]
        return out

    def summary(self) -> str:
        """Table of partition sizes (owned, halo, cells, neighbors)."""
        lines = [f"{self.n_parts} partitions ({self.method}), overlap {self.overlap} cell layers"]
        lines.append(f"{'part':>5} {'owned':>9} {'halo':>9} {'cells':>9} {'neighbors':>9}")
        for p in self.parts:
            lines.append(f"{p.index:5d} {p.n_owned:9d} {p.n_halo:9d} {p.mesh.n_cells:9d} {len(p.neighbors):9d}")
        return "\n".join(lines)


# ----------------------------------------------------------------------------
# Construction
# ----------------------------------------------------------------------------
def _node_cell_incidence(mesh: UnstructuredMesh):
    """Node-to-cell incidence over all cell types (global cell ids by type blocks)."""
    types = list(mesh.cells)
    starts = np.cumsum([0] + [len(mesh.cells[ct]) for ct in types])
    rows, cols = [], []
    for ct, s in zip(types, starts[:-1]):
        conn = mesh.cells[ct]
        rows.append(conn.ravel())
        cols.append(np.repeat(np.arange(len(conn)) + s, conn.shape[1]))
    r = np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)
    c = np.concatenate(cols) if cols else np.zeros(0, dtype=np.int64)
    inc = sps.csr_matrix((np.ones(len(r), dtype=np.int8), (r, c)), shape=(mesh.n_nodes, int(starts[-1])))
    return types, starts, inc


def _face_owner_cells(mesh: UnstructuredMesh, types, starts) -> dict[FaceType, np.ndarray]:
    """Global cell id (in the incidence numbering) owning each boundary face."""
    ext = exterior_faces(mesh)
    start_of = {ct: s for ct, s in zip(types, starts[:-1])}
    out = {}
    for ft, faces in mesh.faces.items():
        if len(faces) == 0:
            out[ft] = np.zeros(0, dtype=np.int64)
            continue
        idx = _match(faces, ext.faces[ft])
        if np.any(idx < 0):
            raise ValueError(f"{int(np.sum(idx < 0))} boundary faces are not exterior faces of the volume mesh")
        otype, ocell = ext.owner_type[ft][idx], ext.owner_cell[ft][idx]
        out[ft] = np.array([start_of[CellType(int(t))] for t in otype], dtype=np.int64) + ocell
    return out


def partition_mesh(mesh: UnstructuredMesh, n_parts: int, overlap: int = 3, method: str = "rcb",
                   owner: np.ndarray | None = None) -> PartitionedMesh:
    """Split a mesh into overlapping partitions.

    Parameters
    ----------
    mesh : UnstructuredMesh
        Global mesh with marked boundary faces.
    n_parts : int
        Number of partitions.
    overlap : int, optional
        Layers of cells around the owned nodes (``>= 1``). The Euler residual
        needs 1, the viscous discretizations 3 (see the module notes).
    method : {"rcb", "metis"}, optional
        Node partitioner (ignored when ``owner`` is given).
    owner : numpy.ndarray, optional
        Owner partition of every node, instead of a partitioner.

    Returns
    -------
    PartitionedMesh
        The partitions with local meshes and exchange lists.

    Raises
    ------
    ValueError
        For ``overlap < 1``, an owner array of the wrong size, or empty parts.
    """
    if overlap < 1:
        raise ValueError(f"overlap must be >= 1, got {overlap}")
    if owner is None:
        owner = partition_nodes(mesh, n_parts, method)
        used = method
    else:
        owner = np.asarray(owner, dtype=np.int32)
        if owner.shape != (mesh.n_nodes,):
            raise ValueError("owner needs one partition index per node")
        if owner.min() < 0 or owner.max() >= n_parts or np.any(np.bincount(owner, minlength=n_parts) == 0):
            raise ValueError("owner must use every partition index in [0, n_parts)")
        used = "given"
    types, starts, inc = _node_cell_incidence(mesh)
    inc_t = sps.csr_matrix(inc.T)  # cell -> nodes
    face_cell = _face_owner_cells(mesh, types, starts)
    n = mesh.n_nodes
    # owned local index of every global node within its owner partition
    owned_index = np.empty(n, dtype=np.int64)
    for p in range(n_parts):
        nodes = np.nonzero(owner == p)[0]
        owned_index[nodes] = np.arange(len(nodes))

    parts = []
    for p in range(n_parts):
        level = np.full(n, -1, dtype=np.int64)
        frontier = np.nonzero(owner == p)[0]
        level[frontier] = 0
        in_cell = np.zeros(inc.shape[1], dtype=bool)
        for k in range(1, overlap + 1):
            touch = np.unique(inc[frontier].indices)
            touch = touch[~in_cell[touch]]
            in_cell[touch] = True
            nodes = np.unique(inc_t[touch].indices)
            frontier = nodes[level[nodes] < 0]
            level[frontier] = k
        local = np.nonzero(level >= 0)[0]
        # owned first, then halo by level; global order within a level
        local = local[np.lexsort((local, level[local]))]
        g2l = np.full(n, -1, dtype=np.int64)
        g2l[local] = np.arange(len(local))
        lv = level[local]
        level_offsets = np.searchsorted(lv, np.arange(overlap + 2)).astype(np.int64)
        cells, gcells = {}, {}
        for ct, s in zip(types, starts[:-1]):
            ids = np.nonzero(in_cell[s:s + len(mesh.cells[ct])])[0]
            if len(ids):
                cells[ct] = g2l[mesh.cells[ct][ids]]
                gcells[ct] = ids
        faces, marks = {}, {}
        for ft in FaceType:
            f = mesh.faces[ft]
            if len(f) == 0:
                continue
            keep = in_cell[face_cell[ft]]
            faces[ft] = g2l[f[keep]]
            marks[ft] = mesh.face_markers[ft][keep]
        lmesh = UnstructuredMesh(mesh.coords[local], cells, faces, marks, list(mesh.markers))
        n_owned = int(level_offsets[1])
        recv = {}
        halo = local[n_owned:]
        ho = owner[halo]
        for q in np.unique(ho):
            sel = np.nonzero(ho == q)[0]
            recv[int(q)] = (n_owned + sel).astype(np.int64)
        parts.append(Partition(p, lmesh, local.astype(np.int64), n_owned, level_offsets, gcells, recv))
    # send lists: owned local index (= position among owned nodes) of what each neighbor receives
    for q, part in enumerate(parts):
        for p, lidx in part.recv.items():
            parts[p].send[q] = owned_index[part.global_nodes[lidx]]
    return PartitionedMesh(mesh, owner, parts, int(overlap), used)
