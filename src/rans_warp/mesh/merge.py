"""Merging of several mesh zones into one mesh.

Multi-zone CGNS files and multi-zone SU2 files describe the domain as
several blocks whose interface nodes are duplicated. :func:`merge_meshes`
concatenates the zones and, optionally, fuses nodes that coincide within a
tolerance, so the result is one conforming mesh.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from rans_warp.mesh.elements import CellType, FaceType
from rans_warp.mesh.mesh import Marker, UnstructuredMesh

__all__ = ["merge_coincident_nodes", "merge_meshes"]


def merge_coincident_nodes(mesh: UnstructuredMesh, rel_tol: float = 1e-10) -> tuple[UnstructuredMesh, int]:
    """Fuse nodes closer than a tolerance and drop the duplicates.

    Parameters
    ----------
    mesh : UnstructuredMesh
        Input mesh (not modified).
    rel_tol : float, optional
        Distance tolerance relative to the bounding-box diagonal.

    Returns
    -------
    mesh : UnstructuredMesh
        Mesh with unique nodes (connectivity renumbered).
    n_merged : int
        Number of nodes removed.
    """
    if mesh.n_nodes == 0:
        return mesh, 0
    lo, hi = mesh.bounding_box()
    tol = rel_tol * max(float(np.linalg.norm(hi - lo)), 1e-300)
    pairs = cKDTree(mesh.coords).query_pairs(r=tol, output_type="ndarray")
    if len(pairs) == 0:
        return mesh, 0
    n = mesh.n_nodes
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    n_comp, label = connected_components(graph, directed=False)
    # representative = first node of each component, in original order
    first = np.full(n_comp, n, dtype=np.int64)
    np.minimum.at(first, label, np.arange(n))
    keep = np.zeros(n, dtype=bool)
    keep[first] = True
    new_index = np.cumsum(keep) - 1
    old_to_new = new_index[first[label]].astype(np.int32)
    cells = {ct: old_to_new[c] for ct, c in mesh.cells.items()}
    faces = {ft: old_to_new[f] for ft, f in mesh.faces.items()}
    merged = UnstructuredMesh(mesh.coords[keep], cells, faces, mesh.face_markers, mesh.markers)
    return merged, n - int(keep.sum())


def merge_meshes(
    meshes: list[UnstructuredMesh], merge_nodes: bool = True, rel_tol: float = 1e-10
) -> UnstructuredMesh:
    """Concatenate meshes (zones) into one mesh.

    Markers with the same name are fused (the first non-empty BC type is
    kept).

    Parameters
    ----------
    meshes : list of UnstructuredMesh
        Zones to merge.
    merge_nodes : bool, optional
        Fuse coincident nodes (default ``True``); only done for more than one
        zone.
    rel_tol : float, optional
        Tolerance for :func:`merge_coincident_nodes`.

    Returns
    -------
    UnstructuredMesh
        The merged mesh.
    """
    if len(meshes) == 1:
        return meshes[0]
    names: list[str] = []
    bc_types: dict[str, str] = {}
    coords, cells, faces, marks = [], {}, {}, {}
    offset = 0
    for m in meshes:
        coords.append(m.coords)
        for ct, c in m.cells.items():
            cells.setdefault(ct, []).append(c + offset)
        remap = np.zeros(max(len(m.markers), 1), dtype=np.int32)
        for i, mk in enumerate(m.markers):
            if mk.name not in names:
                names.append(mk.name)
            if mk.bc_type and not bc_types.get(mk.name):
                bc_types[mk.name] = mk.bc_type
            remap[i] = names.index(mk.name)
        for ft in FaceType:
            if len(m.faces[ft]):
                faces.setdefault(ft, []).append(m.faces[ft] + offset)
                marks.setdefault(ft, []).append(remap[m.face_markers[ft]])
        offset += m.n_nodes
    out = UnstructuredMesh(
        np.concatenate(coords),
        {CellType(ct): np.concatenate(v) for ct, v in cells.items()},
        {FaceType(ft): np.concatenate(v) for ft, v in faces.items()},
        {FaceType(ft): np.concatenate(v) for ft, v in marks.items()},
        [Marker(n, bc_types.get(n, "")) for n in names],
    )
    if merge_nodes:
        out, _ = merge_coincident_nodes(out, rel_tol)
    return out
