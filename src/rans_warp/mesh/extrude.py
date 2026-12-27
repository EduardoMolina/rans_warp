"""Extrusion of plane meshes to one layer of cells, for airfoils and other 2-D flows."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from rans_warp.mesh.elements import CellType, FaceType
from rans_warp.mesh.mesh import Marker, UnstructuredMesh

__all__ = ["SIDE_MARKER", "extrude_plane_mesh"]

#: Marker of the two side planes of an extruded mesh.
SIDE_MARKER = "SIDE"


def extrude_plane_mesh(points: np.ndarray, triangles: np.ndarray, quads: np.ndarray, edges: Mapping[str, np.ndarray],
                       width: float) -> UnstructuredMesh:
    """One layer of prisms and hexahedra from a plane mesh.

    The plane of the mesh becomes the x-z plane, so that a free stream at an angle of attack stays in it
    (lift along z), and the span is along y.

    Parameters
    ----------
    points : numpy.ndarray
        ``(n, 2)`` coordinates; the second one becomes z.
    triangles, quads : numpy.ndarray
        Connectivities ``(m, 3)`` and ``(k, 4)``; either may be empty.
    edges : mapping of str to numpy.ndarray
        Boundary edges ``(e, 2)`` per marker.
    width : float
        Thickness of the layer.

    Returns
    -------
    UnstructuredMesh
        ``2 n`` nodes: node ``i`` at :math:`y=0` and ``i + n`` at :math:`y=` ``width``. The markers are those of
        ``edges`` and :data:`SIDE_MARKER` with both side planes. Cells and faces may need reorienting
        (:func:`rans_warp.io.mesh_io.read_mesh` does it).

    Raises
    ------
    ValueError
        If the width is not positive or a marker is named :data:`SIDE_MARKER`.
    """
    if not width > 0.0:
        raise ValueError("width must be positive")
    if SIDE_MARKER in edges:
        raise ValueError(f"the marker name {SIDE_MARKER!r} is used for the side planes")
    points = np.asarray(points, dtype=np.float64)
    n = len(points)
    tri = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    quad = np.asarray(quads, dtype=np.int64).reshape(-1, 4)
    layer = [np.stack([points[:, 0], np.full(n, y), points[:, 1]], axis=1) for y in (0.0, width)]
    cells = {ct: np.concatenate([c, c + n], axis=1) for ct, c in ((CellType.PRISM, tri), (CellType.HEX, quad)) if len(c)}
    markers = [Marker(name) for name in edges] + [Marker(SIDE_MARKER)]
    walls = [np.asarray(e, dtype=np.int64).reshape(-1, 2) for e in edges.values()]
    faces = {FaceType.QUAD: [np.stack([e[:, 0], e[:, 1], e[:, 1] + n, e[:, 0] + n], axis=1) for e in walls]}
    ids = {FaceType.QUAD: [np.full(len(e), i) for i, e in enumerate(walls)]}
    for ft, c in ((FaceType.TRI, tri), (FaceType.QUAD, quad)):
        if len(c):
            faces.setdefault(ft, []).extend([c, c + n])
            ids.setdefault(ft, []).append(np.full(2 * len(c), len(walls)))
    mesh = UnstructuredMesh(np.concatenate(layer), cells, {ft: np.concatenate(f) for ft, f in faces.items()},
                            {ft: np.concatenate(i) for ft, i in ids.items()}, markers)
    mesh.validate()
    return mesh
