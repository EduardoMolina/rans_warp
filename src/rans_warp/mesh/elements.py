"""Element types, node ordering conventions and local face definitions.

Node ordering
-------------
``rans_warp`` stores every cell with the CGNS (SIDS) node ordering. For linear
cells this ordering is the same as VTK's and therefore SU2's (SU2 uses VTK
cell type ids and ordering): a check with VTK 9.7 gives positive volumes for
CGNS-ordered tetrahedra, pyramids, wedges and hexahedra. No reordering is
needed on input or output, only an orientation check
(:func:`rans_warp.mesh.geometry.fix_orientation`).

Conventions, for a correctly oriented (positive-volume) cell:

* **Tetrahedron** ``0 1 2 3``: the base triangle ``0 1 2`` is counter-clockwise
  seen from node 3 (right-hand normal points toward node 3).
* **Pyramid** ``0 1 2 3 4``: base quadrilateral ``0 1 2 3`` with normal toward
  the apex ``4``.
* **Prism** ``0 1 2 3 4 5``: bottom triangle ``0 1 2`` with normal toward the
  top triangle ``3 4 5``; node ``k+3`` is above node ``k``.
* **Hexahedron** ``0 ... 7``: bottom face ``0 1 2 3`` with normal toward the top
  face ``4 5 6 7``; node ``k+4`` is above node ``k``.

Local faces are listed with **outward** normals (right-hand rule).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np

__all__ = [
    "CELL_INFO",
    "CellInfo",
    "CellType",
    "FACE_INFO",
    "FaceInfo",
    "FaceType",
    "cell_type_from_vtk",
    "face_type_from_vtk",
]


class CellType(IntEnum):
    """Volume cell types supported by the solver (all linear)."""

    TET = 0  #: 4-node tetrahedron
    PYR = 1  #: 5-node pyramid
    PRISM = 2  #: 6-node prism (wedge, pentahedron)
    HEX = 3  #: 8-node hexahedron


class FaceType(IntEnum):
    """Boundary face types (all linear)."""

    TRI = 0  #: 3-node triangle
    QUAD = 1  #: 4-node quadrilateral


@dataclass(frozen=True)
class FaceInfo:
    """Static description of a face type.

    Attributes
    ----------
    face_type : FaceType
        The face type.
    n_nodes : int
        Number of nodes.
    vtk_id : int
        VTK cell type id (also the SU2 element id).
    cgns_code : int
        CGNS ``ElementType_t`` value.
    name : str
        Short human-readable name.
    """

    face_type: FaceType
    n_nodes: int
    vtk_id: int
    cgns_code: int
    name: str


@dataclass(frozen=True)
class CellInfo:
    """Static description of a cell type.

    Attributes
    ----------
    cell_type : CellType
        The cell type.
    n_nodes : int
        Number of nodes.
    vtk_id : int
        VTK cell type id (also the SU2 element id).
    cgns_code : int
        CGNS ``ElementType_t`` value.
    name : str
        Short human-readable name.
    faces : tuple of (FaceType, tuple of int)
        Local faces with outward orientation, as local node indices.
    mirror : tuple of int
        Node permutation that reverses the orientation of the cell (turns a
        negative-volume cell into a positive one).
    """

    cell_type: CellType
    n_nodes: int
    vtk_id: int
    cgns_code: int
    name: str
    faces: tuple[tuple[FaceType, tuple[int, ...]], ...]
    mirror: tuple[int, ...]

    def faces_of_type(self, face_type: FaceType) -> np.ndarray:
        """Local node indices of all faces of one type.

        Parameters
        ----------
        face_type : FaceType
            Triangles or quadrilaterals.

        Returns
        -------
        numpy.ndarray
            Array of shape ``(n_faces, n_face_nodes)``; empty with shape
            ``(0, n_face_nodes)`` if the cell has no face of that type.
        """
        nn = FACE_INFO[face_type].n_nodes
        rows = [nodes for ft, nodes in self.faces if ft == face_type]
        return np.array(rows, dtype=np.int32).reshape(-1, nn)


_T, _Q = FaceType.TRI, FaceType.QUAD

FACE_INFO: dict[FaceType, FaceInfo] = {
    FaceType.TRI: FaceInfo(FaceType.TRI, 3, vtk_id=5, cgns_code=5, name="tri"),
    FaceType.QUAD: FaceInfo(FaceType.QUAD, 4, vtk_id=9, cgns_code=7, name="quad"),
}
"""Face type descriptions, indexed by :class:`FaceType`."""

CELL_INFO: dict[CellType, CellInfo] = {
    CellType.TET: CellInfo(
        CellType.TET, 4, vtk_id=10, cgns_code=10, name="tetra",
        faces=((_T, (0, 2, 1)), (_T, (0, 1, 3)), (_T, (1, 2, 3)), (_T, (0, 3, 2))),
        mirror=(0, 2, 1, 3),
    ),
    CellType.PYR: CellInfo(
        CellType.PYR, 5, vtk_id=14, cgns_code=12, name="pyramid",
        faces=((_Q, (0, 3, 2, 1)), (_T, (0, 1, 4)), (_T, (1, 2, 4)), (_T, (2, 3, 4)), (_T, (3, 0, 4))),
        mirror=(0, 3, 2, 1, 4),
    ),
    CellType.PRISM: CellInfo(
        CellType.PRISM, 6, vtk_id=13, cgns_code=14, name="prism",
        faces=((_T, (0, 2, 1)), (_T, (3, 4, 5)), (_Q, (0, 1, 4, 3)), (_Q, (1, 2, 5, 4)), (_Q, (2, 0, 3, 5))),
        mirror=(0, 2, 1, 3, 5, 4),
    ),
    CellType.HEX: CellInfo(
        CellType.HEX, 8, vtk_id=12, cgns_code=17, name="hexa",
        faces=(
            (_Q, (0, 3, 2, 1)), (_Q, (4, 5, 6, 7)), (_Q, (0, 1, 5, 4)),
            (_Q, (1, 2, 6, 5)), (_Q, (2, 3, 7, 6)), (_Q, (3, 0, 4, 7)),
        ),
        mirror=(0, 3, 2, 1, 4, 7, 6, 5),
    ),
}
"""Cell type descriptions, indexed by :class:`CellType`."""

_VTK_TO_CELL = {info.vtk_id: ct for ct, info in CELL_INFO.items()}
_VTK_TO_FACE = {info.vtk_id: ft for ft, info in FACE_INFO.items()}


def cell_type_from_vtk(vtk_id: int) -> CellType | None:
    """Map a VTK/SU2 cell id to a :class:`CellType`.

    Parameters
    ----------
    vtk_id : int
        VTK cell type id.

    Returns
    -------
    CellType or None
        The cell type, or ``None`` if the id is not a supported volume cell.
    """
    return _VTK_TO_CELL.get(int(vtk_id))


def face_type_from_vtk(vtk_id: int) -> FaceType | None:
    """Map a VTK/SU2 cell id to a :class:`FaceType`.

    Parameters
    ----------
    vtk_id : int
        VTK cell type id.

    Returns
    -------
    FaceType or None
        The face type, or ``None`` if the id is not a supported face.
    """
    return _VTK_TO_FACE.get(int(vtk_id))
