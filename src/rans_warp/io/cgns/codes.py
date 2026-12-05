"""CGNS enumerations used by the reader and writer (from the CGNS SIDS).

Only the values needed for unstructured linear meshes are interpreted; the
node counts of the other element types are known so that ``MIXED`` sections
containing them can be walked and reported.
"""

from __future__ import annotations

from rans_warp.mesh.elements import CellType, FaceType

__all__ = [
    "BAR_2",
    "CGNS_TO_CELL",
    "CGNS_TO_FACE",
    "ELEMENT_NAMES",
    "ELEMENT_NODE_COUNT",
    "HEXA_8",
    "MIXED",
    "NFACE_n",
    "NGON_n",
    "NODE",
    "PENTA_6",
    "PYRA_5",
    "QUAD_4",
    "TETRA_4",
    "TRI_3",
]

NODE = 2  #: point element
BAR_2 = 3  #: 2-node line
TRI_3 = 5  #: 3-node triangle
QUAD_4 = 7  #: 4-node quadrilateral
TETRA_4 = 10  #: 4-node tetrahedron
PYRA_5 = 12  #: 5-node pyramid
PENTA_6 = 14  #: 6-node prism
HEXA_8 = 17  #: 8-node hexahedron
MIXED = 20  #: section with per-element type codes
NGON_n = 22  #: polygonal faces (not supported)
NFACE_n = 23  #: polyhedral cells (not supported)

ELEMENT_NAMES: dict[int, str] = {
    2: "NODE", 3: "BAR_2", 4: "BAR_3", 5: "TRI_3", 6: "TRI_6", 7: "QUAD_4", 8: "QUAD_8",
    9: "QUAD_9", 10: "TETRA_4", 11: "TETRA_10", 12: "PYRA_5", 13: "PYRA_14", 14: "PENTA_6",
    15: "PENTA_15", 16: "PENTA_18", 17: "HEXA_8", 18: "HEXA_20", 19: "HEXA_27", 20: "MIXED",
    21: "PYRA_13", 22: "NGON_n", 23: "NFACE_n",
}
"""Names of the CGNS ``ElementType_t`` values."""

ELEMENT_NODE_COUNT: dict[int, int] = {
    2: 1, 3: 2, 4: 3, 5: 3, 6: 6, 7: 4, 8: 8, 9: 9, 10: 4, 11: 10, 12: 5, 13: 14,
    14: 6, 15: 15, 16: 18, 17: 8, 18: 20, 19: 27, 21: 13,
}
"""Number of nodes of each fixed-size CGNS element type."""

CGNS_TO_CELL: dict[int, CellType] = {
    TETRA_4: CellType.TET, PYRA_5: CellType.PYR, PENTA_6: CellType.PRISM, HEXA_8: CellType.HEX,
}
"""Supported volume element codes."""

CGNS_TO_FACE: dict[int, FaceType] = {TRI_3: FaceType.TRI, QUAD_4: FaceType.QUAD}
"""Supported face element codes."""
