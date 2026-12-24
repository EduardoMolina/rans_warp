"""Unstructured mixed-element mesh container (host side) and its device mirror.

An :class:`UnstructuredMesh` holds, in NumPy arrays on the host:

* node coordinates (float64);
* volume cells, one connectivity array per :class:`~rans_warp.mesh.elements.CellType`
  (0-based node indices, CGNS node ordering);
* boundary faces (triangles and quadrilaterals), each tagged with a marker
  index into :attr:`UnstructuredMesh.markers`.

Markers are the named boundary groups of the input file (CGNS families or BC
names, SU2 ``MARKER_TAG`` names, UGRID ``.mapbc`` families or surface IDs). Boundary conditions in the case file are
attached to marker names.

Indices are stored as ``int32``, which limits a mesh to :math:`2^{31}-1`
nodes and cells per type; this is also the index type of Warp sparse matrices.

:class:`DeviceMesh` mirrors the arrays needed by kernels on one Warp device.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import warp as wp

from rans_warp.mesh.elements import CELL_INFO, FACE_INFO, CellType, FaceType

__all__ = ["DeviceMesh", "Marker", "UnstructuredMesh"]

_INDEX_DTYPE = np.int32


@dataclass(frozen=True)
class Marker:
    """A named group of boundary faces.

    Attributes
    ----------
    name : str
        Marker name (CGNS family / BC name, SU2 marker tag).
    bc_type : str
        Boundary-condition type recorded in the file, e.g. ``"BCWall"`` or
        ``"BCFarfield"`` for CGNS; empty when the file does not say (SU2).
    """

    name: str
    bc_type: str = ""


def _empty_faces(ft: FaceType) -> np.ndarray:
    return np.zeros((0, FACE_INFO[ft].n_nodes), dtype=_INDEX_DTYPE)


@dataclass
class UnstructuredMesh:
    """Mixed-element unstructured mesh stored on the host.

    Parameters
    ----------
    coords : numpy.ndarray
        Node coordinates, shape ``(n_nodes, 3)``; converted to float64.
    cells : dict of CellType to numpy.ndarray
        Connectivity per cell type, shape ``(n_cells, n_nodes_per_cell)``;
        converted to int32. Missing types mean no cell of that type.
    faces : dict of FaceType to numpy.ndarray, optional
        Boundary faces per face type, shape ``(n_faces, n_nodes_per_face)``.
    face_markers : dict of FaceType to numpy.ndarray, optional
        Marker index of each boundary face, shape ``(n_faces,)``.
    markers : list of Marker, optional
        Boundary markers; ``face_markers`` values index into this list.

    Notes
    -----
    Call :meth:`validate` after building a mesh by hand.
    """

    coords: np.ndarray
    cells: dict[CellType, np.ndarray]
    faces: dict[FaceType, np.ndarray] = field(default_factory=dict)
    face_markers: dict[FaceType, np.ndarray] = field(default_factory=dict)
    markers: list[Marker] = field(default_factory=list)

    def __post_init__(self):
        self.coords = np.ascontiguousarray(self.coords, dtype=np.float64).reshape(-1, 3)
        self.cells = {
            CellType(ct): np.ascontiguousarray(c, dtype=_INDEX_DTYPE).reshape(-1, CELL_INFO[CellType(ct)].n_nodes)
            for ct, c in self.cells.items()
            if len(c) > 0
        }
        faces, marks = {}, {}
        for ft in FaceType:
            f = self.faces.get(ft)
            m = self.face_markers.get(ft)
            f = _empty_faces(ft) if f is None else np.ascontiguousarray(f, dtype=_INDEX_DTYPE).reshape(
                -1, FACE_INFO[ft].n_nodes
            )
            m = np.zeros(len(f), dtype=_INDEX_DTYPE) if m is None else np.ascontiguousarray(m, dtype=_INDEX_DTYPE)
            faces[ft], marks[ft] = f, m
        self.faces, self.face_markers = faces, marks
        self.markers = list(self.markers)

    # -- sizes ---------------------------------------------------------------
    @property
    def n_nodes(self) -> int:
        """int: Number of nodes."""
        return self.coords.shape[0]

    @property
    def n_cells(self) -> int:
        """int: Total number of volume cells (all types)."""
        return sum(c.shape[0] for c in self.cells.values())

    @property
    def n_boundary_faces(self) -> int:
        """int: Total number of boundary faces (all types)."""
        return sum(f.shape[0] for f in self.faces.values())

    def cell_counts(self) -> dict[CellType, int]:
        """Number of cells of each type present in the mesh.

        Returns
        -------
        dict of CellType to int
            Only types with at least one cell are listed.
        """
        return {ct: c.shape[0] for ct, c in self.cells.items()}

    def bounding_box(self) -> tuple[np.ndarray, np.ndarray]:
        """Axis-aligned bounding box of the nodes.

        Returns
        -------
        lo, hi : numpy.ndarray
            Minimum and maximum coordinates, each of shape ``(3,)``.
        """
        return self.coords.min(axis=0), self.coords.max(axis=0)

    # -- markers -------------------------------------------------------------
    def marker_index(self, name: str) -> int:
        """Index of a marker given its name.

        Parameters
        ----------
        name : str
            Marker name.

        Returns
        -------
        int
            Position of the marker in :attr:`markers`.

        Raises
        ------
        KeyError
            If no marker has that name.
        """
        for i, m in enumerate(self.markers):
            if m.name == name:
                return i
        raise KeyError(f"No marker named {name!r}; markers: {[m.name for m in self.markers]}")

    def marker_faces(self, name: str) -> dict[FaceType, np.ndarray]:
        """Boundary faces belonging to one marker.

        Parameters
        ----------
        name : str
            Marker name.

        Returns
        -------
        dict of FaceType to numpy.ndarray
            Face connectivity per face type (possibly empty arrays).
        """
        idx = self.marker_index(name)
        return {ft: self.faces[ft][self.face_markers[ft] == idx] for ft in FaceType}

    def boundary_nodes(self, markers: list[str] | None = None) -> np.ndarray:
        """Sorted unique nodes of the boundary faces of some markers.

        Parameters
        ----------
        markers : list of str, optional
            Marker names (default: all markers).

        Returns
        -------
        numpy.ndarray
            ``int32`` node indices.
        """
        ids = None if markers is None else [self.marker_index(m) for m in markers]
        parts = []
        for ft in FaceType:
            f = self.faces[ft]
            if ids is not None:
                f = f[np.isin(self.face_markers[ft], ids)]
            parts.append(f.ravel())
        return np.unique(np.concatenate(parts)).astype(np.int32)

    def marker_face_counts(self) -> dict[str, int]:
        """Number of boundary faces in each marker.

        Returns
        -------
        dict of str to int
            Face count per marker name, in marker order.
        """
        counts = np.zeros(len(self.markers), dtype=np.int64)
        for ft in FaceType:
            if len(self.face_markers[ft]):
                counts += np.bincount(self.face_markers[ft], minlength=len(self.markers))[: len(self.markers)]
        return {m.name: int(c) for m, c in zip(self.markers, counts)}

    # -- checks / summary ----------------------------------------------------
    def validate(self) -> None:
        """Check index ranges and marker references.

        Raises
        ------
        ValueError
            If a cell or face refers to a node that does not exist, a face
            refers to a missing marker, coordinates are not finite, or the
            mesh is too large for 32-bit indices.
        """
        if self.n_nodes >= np.iinfo(np.int32).max:
            raise ValueError("Mesh has too many nodes for 32-bit indices.")
        if not np.all(np.isfinite(self.coords)):
            raise ValueError("Node coordinates contain NaN or Inf.")
        for ct, c in self.cells.items():
            if c.size and (c.min() < 0 or c.max() >= self.n_nodes):
                raise ValueError(f"{CELL_INFO[ct].name} connectivity refers to missing nodes.")
        for ft in FaceType:
            f, m = self.faces[ft], self.face_markers[ft]
            if f.shape[0] != m.shape[0]:
                raise ValueError(f"{FACE_INFO[ft].name}: {f.shape[0]} faces but {m.shape[0]} marker ids.")
            if f.size and (f.min() < 0 or f.max() >= self.n_nodes):
                raise ValueError(f"{FACE_INFO[ft].name} faces refer to missing nodes.")
            if m.size and (m.min() < 0 or m.max() >= len(self.markers)):
                raise ValueError(f"{FACE_INFO[ft].name} faces refer to missing markers.")

    def summary(self) -> str:
        """Human-readable description of the mesh.

        Returns
        -------
        str
            Multi-line text with node, cell and boundary-face counts.
        """
        lo, hi = self.bounding_box() if self.n_nodes else (np.zeros(3), np.zeros(3))
        lines = [f"nodes: {self.n_nodes}", f"cells: {self.n_cells}"]
        for ct, n in self.cell_counts().items():
            lines.append(f"  {CELL_INFO[ct].name:<8} {n}")
        lines.append(f"boundary faces: {self.n_boundary_faces}")
        for ft in FaceType:
            if len(self.faces[ft]):
                lines.append(f"  {FACE_INFO[ft].name:<8} {len(self.faces[ft])}")
        lines.append(f"markers: {len(self.markers)}")
        counts = self.marker_face_counts()
        for m in self.markers:
            bc = f" ({m.bc_type})" if m.bc_type else ""
            lines.append(f"  {m.name}{bc}: {counts[m.name]} faces")
        lines.append(f"bounding box: {np.array2string(lo, precision=4)} .. {np.array2string(hi, precision=4)}")
        return "\n".join(lines)

    def to_device(self, device=None) -> DeviceMesh:
        """Copy the arrays needed by kernels to a Warp device.

        Parameters
        ----------
        device : warp.context.Device or str, optional
            Target device (Warp's default device if omitted).

        Returns
        -------
        DeviceMesh
            Device copy of coordinates and cell connectivity.
        """
        return DeviceMesh.from_mesh(self, device)


@dataclass
class DeviceMesh:
    """Copy of a mesh's coordinates, cells and boundary faces on one Warp device.

    Attributes
    ----------
    device : warp.context.Device
        Device holding the arrays.
    n_nodes : int
        Number of nodes.
    coords : warp.array
        Node coordinates, dtype ``wp.vec3d``, shape ``(n_nodes,)``.
    cells : dict of CellType to warp.array
        Connectivity per cell type, dtype ``int32``, 2-D.
    faces : dict of FaceType to warp.array
        Boundary-face connectivity per face type (non-empty types only),
        dtype ``int32``, 2-D.
    face_markers : dict of FaceType to warp.array
        Marker index of each boundary face, dtype ``int32``.
    """

    device: wp.context.Device
    n_nodes: int
    coords: wp.array
    cells: dict[CellType, wp.array]
    faces: dict[FaceType, wp.array] = field(default_factory=dict)
    face_markers: dict[FaceType, wp.array] = field(default_factory=dict)

    @classmethod
    def from_mesh(cls, mesh: UnstructuredMesh, device=None) -> DeviceMesh:
        """Upload a host mesh to a device.

        Parameters
        ----------
        mesh : UnstructuredMesh
            Source mesh.
        device : warp.context.Device or str, optional
            Target device.

        Returns
        -------
        DeviceMesh
            The device copy.
        """
        dev = wp.get_device(device)
        coords = wp.array(mesh.coords, dtype=wp.vec3d, device=dev)
        cells = {ct: wp.array(c, dtype=wp.int32, device=dev) for ct, c in mesh.cells.items()}
        faces = {ft: wp.array(f, dtype=wp.int32, device=dev) for ft, f in mesh.faces.items() if len(f)}
        markers = {ft: wp.array(mesh.face_markers[ft], dtype=wp.int32, device=dev) for ft in faces}
        return cls(dev, mesh.n_nodes, coords, cells, faces, markers)
