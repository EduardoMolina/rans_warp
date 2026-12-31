"""Meshes of CAD models with gmsh, shared by the scripts that prepare cases for mesh adaptation (``onera_m6_meshes.py``,
``hlpw6_tc1_meshes.py``). gmsh (``pip install gmsh``; GPL-2.0) is used only here."""

from __future__ import annotations

import numpy as np

from rans_warp.mesh.elements import CellType, FaceType
from rans_warp.mesh.geometry import fix_orientation
from rans_warp.mesh.mesh import Marker, UnstructuredMesh
from rans_warp.mesh.topology import orient_boundary_faces


def import_gmsh(parser):
    """The gmsh module, or an error message of the script if it is missing."""
    try:
        import gmsh
    except (ImportError, OSError) as exc:
        parser.error(f"this script needs gmsh (pip install gmsh; on Ubuntu also: apt install libglu1-mesa): {exc}")
    return gmsh


def to_mesh(gmsh, names: dict[int, str], dim: int, kinds: dict[str, str]) -> UnstructuredMesh:
    """The mesh that gmsh holds: triangles, and tetrahedra with ``dim = 3``.

    ``names`` gives the marker of each CAD face (faces may share one), ``kinds`` the CGNS type of the markers that are no walls.
    """
    tags, x, _ = gmsh.model.mesh.getNodes()
    index = np.full(int(tags.max()) + 1, -1, dtype=np.int64)
    index[tags] = np.arange(len(tags))
    tris, marks = [], []
    order = sorted(set(names.values()))
    for t, name in sorted(names.items(), key=lambda k: (k[1], k[0])):
        _, conn = gmsh.model.mesh.getElementsByType(2, t)
        tris.append(index[conn].reshape(-1, 3))
        marks.append(np.full(len(tris[-1]), order.index(name), dtype=np.int32))
    cells = {}
    if dim == 3:
        cells[CellType.TET] = index[gmsh.model.mesh.getElementsByType(4)[1]].reshape(-1, 4)
    tris = np.concatenate(tris)
    used = np.unique(np.concatenate([tris.ravel(), *(c.ravel() for c in cells.values())]))
    new = np.full(len(tags), -1, dtype=np.int32)
    new[used] = np.arange(len(used), dtype=np.int32)
    mesh = UnstructuredMesh(x.reshape(-1, 3)[used], {ct: new[c] for ct, c in cells.items()}, {FaceType.TRI: new[tris]},
                            {FaceType.TRI: np.concatenate(marks)}, [Marker(n, kinds.get(n, "BCWall")) for n in order])
    if dim == 3:
        mesh, _ = fix_orientation(mesh)
        mesh, _ = orient_boundary_faces(mesh)
    return mesh


def deviation(gmsh, names: dict[int, str], surface: UnstructuredMesh, skip=(), samples: int = 4000) -> dict[str, float]:
    """Largest distance of triangle centers to the CAD faces they approximate, per marker (at most ``samples`` centers)."""
    rng, out = np.random.default_rng(0), {}
    for i, m in enumerate(surface.markers):
        if m.name in skip:
            continue
        c = surface.coords[surface.faces[FaceType.TRI][surface.face_markers[FaceType.TRI] == i]].mean(axis=1)
        c = c if len(c) <= samples else c[rng.choice(len(c), samples, replace=False)]
        near = [np.asarray(gmsh.model.getClosestPoint(2, t, c.ravel())[0]).reshape(-1, 3) for t, name in names.items() if name == m.name]
        out[m.name] = float(np.min([np.linalg.norm(p - c, axis=1) for p in near], axis=0).max())
    return out
