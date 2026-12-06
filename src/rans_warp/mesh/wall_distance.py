"""Distance from every node to the nearest wall (Spalart-Allmaras model).

The wall surface (the faces of the given markers, quadrilaterals split into
two triangles) is loaded into a :class:`warp.Mesh`, whose BVH answers
closest-point queries (``wp.mesh_query_point_no_sign``). Warp meshes store
single-precision points, which cannot resolve the first cell of a high
Reynolds number grid far from the origin (spacing :math:`10^{-6}` of the
coordinates), so the BVH only selects a candidate face. The distance is
then evaluated in double precision to that face and to every face sharing a
vertex with it. The coordinates are shifted to the center of the wall's
bounding box before the conversion to single precision.

Wall nodes get exactly zero.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import warp as wp

from rans_warp.mesh.elements import FaceType
from rans_warp.mesh.mesh import UnstructuredMesh

__all__ = ["closest_point_on_triangle", "wall_distance", "wall_triangles"]


@wp.func
def closest_point_on_triangle(p: wp.vec3d, a: wp.vec3d, b: wp.vec3d, c: wp.vec3d) -> wp.vec3d:
    """Closest point to ``p`` on triangle ``abc`` (Ericson, *Real-Time Collision Detection*, 5.1.5)."""
    zero = wp.float64(0.0)
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = wp.dot(ab, ap)
    d2 = wp.dot(ac, ap)
    if d1 <= zero and d2 <= zero:
        return a
    bp = p - b
    d3 = wp.dot(ab, bp)
    d4 = wp.dot(ac, bp)
    if d3 >= zero and d4 <= d3:
        return b
    vc = d1 * d4 - d3 * d2
    if vc <= zero and d1 >= zero and d3 <= zero:
        return a + (d1 / (d1 - d3)) * ab
    cp = p - c
    d5 = wp.dot(ab, cp)
    d6 = wp.dot(ac, cp)
    if d6 >= zero and d5 <= d6:
        return c
    vb = d5 * d2 - d1 * d6
    if vb <= zero and d2 >= zero and d6 <= zero:
        return a + (d2 / (d2 - d6)) * ac
    va = d3 * d6 - d5 * d4
    if va <= zero and (d4 - d3) >= zero and (d5 - d6) >= zero:
        return b + ((d4 - d3) / ((d4 - d3) + (d5 - d6))) * (c - b)
    den = va + vb + vc
    if den <= zero:  # degenerate triangle: nearest vertex
        best = a
        if wp.length_sq(p - b) < wp.length_sq(p - best):
            best = b
        if wp.length_sq(p - c) < wp.length_sq(p - best):
            best = c
        return best
    v = vb / den
    w = vc / den
    return a + v * ab + w * ac


@wp.func
def _tri_dist2(p: wp.vec3d, P: wp.array(dtype=wp.vec3d), tri: wp.array2d(dtype=wp.int32), f: int) -> wp.float64:
    q = closest_point_on_triangle(p, P[tri[f, 0]], P[tri[f, 1]], P[tri[f, 2]])
    return wp.length_sq(p - q)


@wp.kernel
def _wall_distance_kernel(
    mesh: wp.uint64,
    X: wp.array(dtype=wp.vec3d),
    shift: wp.vec3d,
    P: wp.array(dtype=wp.vec3d),
    tri: wp.array2d(dtype=wp.int32),
    vf_offsets: wp.array(dtype=wp.int32),
    vf_faces: wp.array(dtype=wp.int32),
    max_dist: wp.float32,
    out: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    x = X[i] - shift
    q = wp.mesh_query_point_no_sign(mesh, wp.vec3(wp.float32(x[0]), wp.float32(x[1]), wp.float32(x[2])), max_dist)
    if not q.result:
        out[i] = wp.float64(1.0e300)
        return
    f = q.face
    best = _tri_dist2(x, P, tri, f)
    for k in range(3):
        v = tri[f, k]
        for m in range(vf_offsets[v], vf_offsets[v + 1]):
            best = wp.min(best, _tri_dist2(x, P, tri, vf_faces[m]))
    out[i] = wp.sqrt(best)


def wall_triangles(mesh: UnstructuredMesh, markers: Sequence[str]) -> np.ndarray:
    """Triangles of the wall surface (quadrilaterals split along a diagonal).

    Parameters
    ----------
    mesh : UnstructuredMesh
        The mesh.
    markers : sequence of str
        Wall markers.

    Returns
    -------
    numpy.ndarray
        ``(n_tri, 3)`` global node indices.
    """
    ids = [mesh.marker_index(m) for m in markers]
    tris = []
    for ft, faces in mesh.faces.items():
        if len(faces) == 0:
            continue
        f = faces[np.isin(mesh.face_markers[ft], ids)]
        if ft == FaceType.TRI:
            tris.append(f)
        else:
            tris.append(f[:, [0, 1, 2]])
            tris.append(f[:, [0, 2, 3]])
    return np.concatenate(tris).astype(np.int32) if tris else np.zeros((0, 3), dtype=np.int32)


def wall_distance(mesh: UnstructuredMesh, markers: Sequence[str], device=None) -> np.ndarray:
    """Distance from every node to the nearest face of the wall markers.

    Parameters
    ----------
    mesh : UnstructuredMesh
        The mesh.
    markers : sequence of str
        Markers forming the wall (usually the no-slip walls).
    device : warp.context.Device or str, optional
        Device of the queries.

    Returns
    -------
    numpy.ndarray
        ``float64`` distance per node, zero at wall nodes.

    Raises
    ------
    ValueError
        If the markers have no faces.
    """
    tri = wall_triangles(mesh, markers)
    if len(tri) == 0:
        raise ValueError(f"No wall faces on markers {list(markers)}")
    nodes, local = np.unique(tri, return_inverse=True)
    local = local.reshape(-1, 3).astype(np.int32)
    P = mesh.coords[nodes]
    shift = 0.5 * (P.min(axis=0) + P.max(axis=0))
    P = P - shift
    # vertex -> faces (CSR) for the double-precision neighbor check
    order = np.argsort(local.ravel(), kind="stable")
    counts = np.bincount(local.ravel(), minlength=len(nodes))
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
    vf = (order // 3).astype(np.int32)
    lo, hi = mesh.bounding_box()
    max_dist = float(4.0 * np.linalg.norm(hi - lo) + 4.0 * np.max(np.abs(P)) + 1.0)
    with wp.ScopedDevice(device):
        dev = wp.get_device()
        wmesh = wp.Mesh(points=wp.array(P.astype(np.float32), dtype=wp.vec3, device=dev),
                        indices=wp.array(local.ravel(), dtype=wp.int32, device=dev))
        out = wp.empty(mesh.n_nodes, dtype=wp.float64, device=dev)
        wp.launch(_wall_distance_kernel, dim=mesh.n_nodes,
                  inputs=[wmesh.id, wp.array(mesh.coords, dtype=wp.vec3d, device=dev), wp.vec3d(*shift),
                          wp.array(P, dtype=wp.vec3d, device=dev), wp.array(local, dtype=wp.int32, device=dev),
                          wp.array(offsets, dtype=wp.int32, device=dev), wp.array(vf, dtype=wp.int32, device=dev),
                          wp.float32(max_dist)],
                  outputs=[out], device=dev)
        d = out.numpy()
    d[nodes] = 0.0
    return d
