"""Face topology: exterior faces, boundary checks and boundary-face orientation.

All functions here run on the host with NumPy (sorting-based face matching).
Faces are matched by their sorted node tuples; triangles and quadrilaterals
are handled separately, so a quadrilateral facing two triangles (a
non-conforming interface) shows up as exterior faces on both sides.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from rans_warp.mesh.elements import CELL_INFO, FACE_INFO, FaceType
from rans_warp.mesh.mesh import Marker, UnstructuredMesh

__all__ = [
    "BoundaryReport",
    "ExteriorFaces",
    "check_boundary",
    "exterior_faces",
    "mark_exterior_faces",
    "orient_boundary_faces",
]


def _row_keys(faces: np.ndarray) -> np.ndarray:
    """One hashable/sortable key per face: its sorted node tuple as a void scalar."""
    s = np.ascontiguousarray(np.sort(faces, axis=1))
    return s.view(np.dtype((np.void, s.dtype.itemsize * s.shape[1]))).ravel()


def _canonical_orientation(faces: np.ndarray) -> np.ndarray:
    """+1/-1 orientation sign that is equal for two faces iff they have the same cyclic order.

    Rotates each face so its smallest node comes first, then compares the
    next node with the last one.
    """
    n = faces.shape[1]
    k = np.argmin(faces, axis=1)
    rows = np.arange(len(faces))
    nxt = faces[rows, (k + 1) % n]
    prv = faces[rows, (k - 1) % n]
    return np.where(nxt < prv, 1, -1).astype(np.int8)


@dataclass
class ExteriorFaces:
    """Faces that belong to exactly one volume cell.

    Attributes
    ----------
    faces : dict of FaceType to numpy.ndarray
        Face connectivity, outward oriented with respect to the owning cell.
    owner_type : dict of FaceType to numpy.ndarray
        :class:`~rans_warp.mesh.elements.CellType` value of the owning cell.
    owner_cell : dict of FaceType to numpy.ndarray
        Index of the owning cell within its type.
    n_nonmanifold : int
        Number of faces shared by more than two cells (should be 0).
    """

    faces: dict[FaceType, np.ndarray] = field(default_factory=dict)
    owner_type: dict[FaceType, np.ndarray] = field(default_factory=dict)
    owner_cell: dict[FaceType, np.ndarray] = field(default_factory=dict)
    n_nonmanifold: int = 0

    @property
    def n_faces(self) -> int:
        """int: Total number of exterior faces."""
        return sum(len(f) for f in self.faces.values())


def exterior_faces(mesh: UnstructuredMesh, listed: bool = False) -> ExteriorFaces:
    """Find the faces of the volume mesh that are not shared by two cells.

    Parameters
    ----------
    mesh : UnstructuredMesh
        Volume mesh (boundary faces from the file are ignored).
    listed : bool, optional
        Only the exterior faces whose nodes all belong to boundary faces of ``mesh.faces``. That is enough to match
        these faces with their cells and saves sorting the faces of the whole volume (140 times as many on a grid
        of a million nodes, 400 times on one of 59 million). Default false.

    Returns
    -------
    ExteriorFaces
        The exterior faces, outward oriented, with their owning cells.
    """
    result = ExteriorFaces()
    if listed:
        on = np.zeros(mesh.n_nodes, dtype=bool)
        for f in mesh.faces.values():
            on[f.ravel()] = True
        flags = {ct: on[conn] for ct, conn in mesh.cells.items()}
        count = {ct: np.count_nonzero(m, axis=1) for ct, m in flags.items()}
    for ft in FaceType:
        nn = FACE_INFO[ft].n_nodes
        all_faces, owner_t, owner_c = [], [], []
        for ct, conn in mesh.cells.items():
            local = CELL_INFO[ct].faces_of_type(ft)
            if len(local) == 0:
                continue
            if listed:
                near = np.nonzero(count[ct] >= nn)[0].astype(np.int32)
                keep = flags[ct][near][:, local].reshape(-1, nn).all(axis=1)
                f = conn[near][:, local].reshape(-1, nn)[keep]
                owner = np.repeat(near, len(local))[keep]
            else:
                f = conn[:, local].reshape(-1, nn)  # (ne * nfaces, nn)
                owner = np.repeat(np.arange(len(conn), dtype=np.int32), len(local))
            all_faces.append(f)
            owner_t.append(np.full(len(f), int(ct), dtype=np.int8))
            owner_c.append(owner)
        if not all_faces:
            result.faces[ft] = np.zeros((0, nn), dtype=np.int32)
            result.owner_type[ft] = np.zeros(0, dtype=np.int8)
            result.owner_cell[ft] = np.zeros(0, dtype=np.int32)
            continue
        f = np.concatenate(all_faces)
        t = np.concatenate(owner_t)
        c = np.concatenate(owner_c)
        keys = _row_keys(f)
        _, first, counts = np.unique(keys, return_index=True, return_counts=True)
        result.n_nonmanifold += int(np.sum(counts > 2))
        sel = first[counts == 1]
        sel.sort()
        result.faces[ft] = f[sel]
        result.owner_type[ft] = t[sel]
        result.owner_cell[ft] = c[sel]
    return result


@dataclass
class BoundaryReport:
    """Consistency of the file's boundary faces with the volume mesh.

    Attributes
    ----------
    n_exterior : int
        Number of exterior faces of the volume mesh.
    n_boundary : int
        Number of boundary faces read from the file.
    n_unmarked : int
        Exterior faces not covered by any boundary face (holes in the
        boundary-condition definition).
    n_not_exterior : int
        Boundary faces that are not exterior faces of the volume mesh
        (interior faces, or faces of nodes that no cell uses).
    n_inward : int
        Boundary faces oriented into the domain.
    n_duplicate : int
        Boundary faces listed more than once.
    """

    n_exterior: int
    n_boundary: int
    n_unmarked: int
    n_not_exterior: int
    n_inward: int
    n_duplicate: int

    @property
    def ok(self) -> bool:
        """bool: ``True`` when the boundary exactly covers the exterior and points outward."""
        return self.n_unmarked == 0 and self.n_not_exterior == 0 and self.n_inward == 0 and self.n_duplicate == 0


def _match(boundary: np.ndarray, exterior: np.ndarray):
    """For each boundary face, index of the matching exterior face or -1."""
    if len(boundary) == 0:
        return np.zeros(0, dtype=np.int64)
    if len(exterior) == 0:
        return np.full(len(boundary), -1, dtype=np.int64)
    ek = _row_keys(exterior)
    order = np.argsort(ek)
    eks = ek[order]
    bk = _row_keys(boundary)
    pos = np.searchsorted(eks, bk)
    pos = np.minimum(pos, len(eks) - 1)
    found = eks[pos] == bk
    return np.where(found, order[pos], -1)


def check_boundary(mesh: UnstructuredMesh, ext: ExteriorFaces | None = None) -> BoundaryReport:
    """Compare the boundary faces of the file with the exterior of the volume mesh.

    Parameters
    ----------
    mesh : UnstructuredMesh
        Mesh with boundary faces.
    ext : ExteriorFaces, optional
        Precomputed result of :func:`exterior_faces`.

    Returns
    -------
    BoundaryReport
        Counts of missing, extra, inward and duplicate boundary faces.
    """
    ext = exterior_faces(mesh) if ext is None else ext
    n_unmarked = n_not_ext = n_inward = n_dup = 0
    for ft in FaceType:
        b, e = mesh.faces[ft], ext.faces[ft]
        if len(b):
            _, counts = np.unique(_row_keys(b), return_counts=True)
            n_dup += int(np.sum(counts - 1))
        idx = _match(b, e)
        hit = idx >= 0
        n_not_ext += int(np.sum(~hit))
        covered = np.zeros(len(e), dtype=bool)
        covered[idx[hit]] = True
        n_unmarked += int(np.sum(~covered))
        if np.any(hit):
            same = _canonical_orientation(b[hit]) == _canonical_orientation(e[idx[hit]])
            n_inward += int(np.sum(~same))
    return BoundaryReport(ext.n_faces, mesh.n_boundary_faces, n_unmarked, n_not_ext, n_inward, n_dup)


def orient_boundary_faces(mesh: UnstructuredMesh, ext: ExteriorFaces | None = None) -> tuple[UnstructuredMesh, int]:
    """Make every boundary face point out of the domain.

    Boundary faces that match an exterior face are replaced by that exterior
    face's node order (outward with respect to the owning cell). Faces with
    no match are kept unchanged.

    Parameters
    ----------
    mesh : UnstructuredMesh
        Mesh with boundary faces (not modified).
    ext : ExteriorFaces, optional
        Precomputed result of :func:`exterior_faces`.

    Returns
    -------
    mesh : UnstructuredMesh
        Mesh with outward boundary faces.
    n_flipped : int
        Number of faces whose orientation was reversed.
    """
    ext = exterior_faces(mesh, listed=True) if ext is None else ext
    faces, n_flipped = {}, 0
    for ft in FaceType:
        b = mesh.faces[ft].copy()
        idx = _match(b, ext.faces[ft])
        hit = idx >= 0
        if np.any(hit):
            same = _canonical_orientation(b[hit]) == _canonical_orientation(ext.faces[ft][idx[hit]])
            n_flipped += int(np.sum(~same))
            b[hit] = ext.faces[ft][idx[hit]]
        faces[ft] = b
    out = UnstructuredMesh(mesh.coords, mesh.cells, faces, mesh.face_markers, mesh.markers)
    return out, n_flipped


def mark_exterior_faces(mesh: UnstructuredMesh, classify, ext: ExteriorFaces | None = None) -> UnstructuredMesh:
    """Replace the boundary faces of a mesh with its exterior faces, grouped by a rule.

    Used by mesh generators and to build boundary markers for files that
    define none.

    Parameters
    ----------
    mesh : UnstructuredMesh
        Volume mesh.
    classify : callable
        ``classify(face_type, face_nodes, coords) -> list of str``: returns the
        marker name of each face, given the ``(n, n_face_nodes)`` connectivity.
    ext : ExteriorFaces, optional
        Precomputed result of :func:`exterior_faces`.

    Returns
    -------
    UnstructuredMesh
        Same volume mesh with outward boundary faces and markers (in order of
        first appearance).
    """
    ext = exterior_faces(mesh) if ext is None else ext
    names: list[str] = []
    faces, marks = {}, {}
    for ft in FaceType:
        f = ext.faces[ft]
        ids = np.empty(len(f), dtype=np.int32)
        if len(f):
            labels = np.asarray(classify(ft, f, mesh.coords), dtype=str)
            uniq, first, inverse = np.unique(labels, return_index=True, return_inverse=True)
            local_to_global = np.empty(len(uniq), dtype=np.int32)
            for k in np.argsort(first):  # first-appearance order
                if uniq[k] not in names:
                    names.append(str(uniq[k]))
                local_to_global[k] = names.index(str(uniq[k]))
            ids[:] = local_to_global[inverse]
        faces[ft], marks[ft] = f, ids
    return UnstructuredMesh(mesh.coords, mesh.cells, faces, marks, [Marker(n) for n in names])
