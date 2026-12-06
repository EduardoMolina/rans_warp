"""Tests of the wall-distance computation (milestone M6)."""

import numpy as np
import pytest
import warp as wp

from rans_warp.mesh.generators import box_mesh, flat_plate_mesh, map_mesh
from rans_warp.mesh.wall_distance import closest_point_on_triangle, wall_distance, wall_triangles


def _brute_force(points, P, tri):
    """Point-triangle distances by projection and edge/vertex checks (NumPy)."""
    best = np.full(len(points), np.inf)
    for t in tri:
        a, b, c = P[t]
        n = np.cross(b - a, c - a)
        n /= np.linalg.norm(n)
        d_plane = (points - a) @ n
        proj = points - d_plane[:, None] * n
        # barycentric inside test
        v0, v1, v2 = b - a, c - a, proj - a
        d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
        d20, d21 = v2 @ v0, v2 @ v1
        den = d00 * d11 - d01 * d01
        v = (d11 * d20 - d01 * d21) / den
        w = (d00 * d21 - d01 * d20) / den
        inside = (v >= 0) & (w >= 0) & (v + w <= 1)
        d = np.where(inside, np.abs(d_plane), np.inf)
        for p0, p1 in ((a, b), (b, c), (c, a)):
            e = p1 - p0
            s = np.clip((points - p0) @ e / (e @ e), 0, 1)
            d = np.minimum(d, np.linalg.norm(points - (p0 + s[:, None] * e), axis=1))
        best = np.minimum(best, d)
    return best


@wp.kernel
def _closest_kernel(p: wp.array(dtype=wp.vec3d), a: wp.vec3d, b: wp.vec3d, c: wp.vec3d,
                    out: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    out[i] = closest_point_on_triangle(p[i], a, b, c)


def test_closest_point_regions(device):
    a, b, c = np.array([0.0, 0, 0]), np.array([2.0, 0, 0]), np.array([0.0, 1, 0])
    rng = np.random.default_rng(0)
    pts = rng.uniform(-2, 3, (500, 3))
    out = wp.zeros(len(pts), dtype=wp.vec3d, device=device)
    wp.launch(_closest_kernel, dim=len(pts), inputs=[wp.array(pts, dtype=wp.vec3d, device=device), wp.vec3d(*a),
                                                     wp.vec3d(*b), wp.vec3d(*c)], outputs=[out], device=device)
    d = np.linalg.norm(pts - out.numpy(), axis=1)
    np.testing.assert_allclose(d, _brute_force(pts, np.array([a, b, c]), np.array([[0, 1, 2]])), rtol=1e-12,
                               atol=1e-14)


def test_flat_plate_distance(device):
    mesh = flat_plate_mesh("hex", n=(6, 10, 12), beta_y=4.0)
    d = wall_distance(mesh, ["plate"], device)
    x, y = mesh.coords[:, 0], mesh.coords[:, 1]
    expected = np.where(x >= 0, y, np.hypot(x, y))
    np.testing.assert_allclose(d, expected, rtol=1e-13, atol=1e-15)
    assert np.all(d[mesh.boundary_nodes(["plate"])] == 0.0)


@pytest.mark.parametrize("kind", ["tet", "mixed"])
def test_curved_wall_matches_brute_force(kind, device):
    """A wavy lower wall and a tilted side wall, with triangles and split quads."""
    mesh = box_mesh(kind, (6, 5, 4), perturb=0.1, seed=3)

    def mapping(x):
        x[:, 2] += 0.15 * np.sin(3 * x[:, 0]) * np.cos(2 * x[:, 1]) * (1 - x[:, 2])
        x[:, 0] += 0.2 * x[:, 2]
        return x

    mesh = map_mesh(mesh, mapping)
    walls = ["zmin", "xmin"]
    d = wall_distance(mesh, walls, device)
    tri = wall_triangles(mesh, walls)
    np.testing.assert_allclose(d, _brute_force(mesh.coords, mesh.coords, tri), rtol=1e-12, atol=1e-14)


def test_far_from_origin_thin_layer(device):
    """First-cell distances of 1e-7 at coordinates of 1e3 are exact (float32 would lose them)."""
    mesh = flat_plate_mesh("prism", n=(4, 8, 10), beta_y=8.0, height=0.01)
    y = mesh.coords[:, 1].copy()
    mesh.coords[:, 0] += 1000.0
    mesh.coords[:, 1] = 1.0e-5 * (np.exp(np.log1p(1e4) * y / 0.01) - 1.0)  # first layer ~1e-7
    mesh.coords[:, 2] += 500.0
    d = wall_distance(mesh, ["plate"], device)
    above = mesh.coords[:, 0] >= 1000.0
    first = np.min(mesh.coords[above, 1][mesh.coords[above, 1] > 0])
    assert first < 1e-6
    np.testing.assert_allclose(d[above], mesh.coords[above, 1], rtol=1e-12, atol=1e-18)


def test_no_wall_faces():
    mesh = box_mesh("hex", 2)
    with pytest.raises(ValueError):
        wall_distance(mesh, [])
