"""Mesh motion by inverse-distance weighting and its transpose (milestone M13)."""

import numpy as np
import pytest

from rans_warp.mesh.generators import box_mesh, flat_plate_mesh, geometric_spacing, map_mesh
from rans_warp.mesh.geometry import cell_volumes
from rans_warp.mesh.motion import MeshMotion, displace_mesh, marker_planes


def _wing(n=(24, 6, 14), first=2e-5, kind="hex"):
    """Boundary-layer grid around the upper half of a 12 % thick elliptic wing (chord 1, span 2)."""
    # box coordinates: around the body, along the span, away from the wall
    m = box_mesh(kind, n)
    r = geometric_spacing(n[2], 1.0, first)

    def wrap(x):
        th = np.pi * x[:, 0]
        k = np.interp(x[:, 2], np.linspace(0, 1, n[2] + 1), r)
        a, b = 0.5 + 4 * k, 0.06 + 4 * k  # ellipse growing into a circle
        return np.stack([-a * np.cos(th), 2.0 * x[:, 1], b * np.sin(th)], 1)

    return map_mesh(m, wrap)



def _min_det(mesh):
    return min(float(d.numpy().min()) for _, d in cell_volumes(mesh.to_device("cpu")).values())


def _random(n, seed=0):
    return np.random.default_rng(seed).normal(size=(n, 3))


@pytest.mark.parametrize("kind", ["hex", "mixed", "tet"])
def test_transpose_and_linearity(kind, device):
    m = box_mesh(kind, 5, perturb=0.2, seed=2)
    names = [k.name for k in m.markers]
    mo = MeshMotion(m, [names[0]], symmetry=[names[2], names[3]], fixed=[names[1]], device=device)
    n = len(mo.nodes)
    u, v, y = _random(n), _random(n, 1), _random(m.n_nodes, 2)
    a = mo.displacement(u)
    assert np.sum(a * y) == pytest.approx(np.sum(u * mo.transpose(y)), rel=1e-11)
    np.testing.assert_allclose(mo.displacement(2 * u - v), 2 * a - mo.displacement(v), atol=1e-12)
    # boundary values: prescribed on the wall (in the symmetry planes), zero on the fixed boundary, in plane on symmetry
    for s in (2, 3):
        (normal, _, _), = marker_planes(m, names[s])
        np.testing.assert_allclose(a[m.boundary_nodes([names[s]])] @ normal, 0.0, atol=1e-13)
    inner = np.setdiff1d(mo.nodes, m.boundary_nodes([names[2], names[3]]))
    np.testing.assert_array_equal(a[inner], u[np.searchsorted(mo.nodes, inner)])
    fixed = np.setdiff1d(m.boundary_nodes([names[1]]), mo.nodes)
    np.testing.assert_array_equal(a[fixed], 0.0)
    assert mo.areas.sum() == pytest.approx(1.0)


def test_affine_motion_is_exact(device):
    """Translations, (linearized) rotations and stretching of all boundaries carry over to every node."""
    m = box_mesh("mixed", 5, perturb=0.2, seed=2)
    mo = MeshMotion(m, [k.name for k in m.markers], device=device)
    x = m.coords
    w = np.array([0.3, -0.2, 0.5])
    for u in (np.tile([0.1, 0.2, -0.3], (m.n_nodes, 1)), np.cross(w, x - 0.4)):
        np.testing.assert_allclose(mo.displacement(u[mo.nodes])[m.boundary_nodes()], u[m.boundary_nodes()], atol=1e-14)
    np.testing.assert_allclose(mo.displacement(np.tile([0.1, 0.2, -0.3], (len(mo.nodes), 1))),
                               np.tile([0.1, 0.2, -0.3], (m.n_nodes, 1)), atol=1e-13)
    # one planar wall and no fixed boundary: the surface gradient of the motion is the same everywhere
    mo = MeshMotion(m, [m.markers[0].name], fixed=[], device=device)
    u = np.cross(w, x - 0.4)
    np.testing.assert_allclose(mo.displacement(u[mo.nodes]), u, atol=1e-12)


@pytest.mark.parametrize("name, motion", [
    ("twist 10 deg", lambda x: _rotate(x, np.radians(10) * x[:, 1] / 2)),
    ("bending 15 % of the span", lambda x: np.stack([0 * x[:, 0], 0 * x[:, 0], 0.3 * (x[:, 1] / 2) ** 2], 1)),
    ("thickness +50 %", lambda x: np.stack([0 * x[:, 0], 0 * x[:, 0], 0.5 * x[:, 2]], 1)),
    ("bump", lambda x: np.stack([0 * x[:, 0], 0 * x[:, 0],
                                 0.02 * np.exp(-((x[:, 0] + 0.1) ** 2 + (x[:, 1] - 1) ** 2) / 0.05)], 1)),
])
def test_positive_volumes_and_boundary_layer(name, motion):
    """The gate: every cell stays valid, and the first cells keep their height."""
    m = _wing()
    mo = MeshMotion(m, ["zmin"], symmetry=["ymin"], fixed=["zmax"])
    dx = mo.displacement(motion(m.coords[mo.nodes]))
    new = displace_mesh(m, dx)
    before, after = _min_det(m), _min_det(new)
    # wall distance along the grid lines of the first layer
    nl = 7 * 25
    e0, e1 = m.coords[nl:2 * nl] - m.coords[:nl], new.coords[nl:2 * nl] - new.coords[:nl]
    h = np.linalg.norm(e1, axis=1) / np.linalg.norm(e0, axis=1)
    print(f"{name}: smallest determinant {before:.2e} -> {after:.2e}, first height x {h.min():.3f} .. {h.max():.3f}")
    assert after > 0.5 * before
    assert 0.9 < h.min() and h.max() < 1.6


def _rotate(x, a):
    c, s = np.cos(a), np.sin(a)
    return np.stack([(c - 1) * x[:, 0] + s * x[:, 2], 0 * a, -s * x[:, 0] + (c - 1) * x[:, 2]], 1)


def test_symmetry_plane_mirror(device):
    """Half a body with a symmetry plane moves like the whole body."""
    full = map_mesh(box_mesh("hex", (6, 8, 5)), lambda x: np.stack([x[:, 0], 2 * x[:, 1] - 1, x[:, 2]], 1))
    half = map_mesh(box_mesh("hex", (6, 4, 5)), lambda x: x)
    f = lambda x: np.stack([0.1 * x[:, 0], 0.2 * x[:, 1] ** 3, 0.1 * np.cos(x[:, 1]) * x[:, 0]], 1)  # noqa: E731
    out = []
    for m, sym in ((full, []), (half, ["ymin"])):
        mo = MeshMotion(m, ["zmin"], symmetry=sym, fixed=["zmax", "ymax"] + ([] if sym else ["ymin"]), transition=1.0, device=device)
        d = mo.displacement(f(m.coords[mo.nodes]))
        keep = m.coords[:, 1] > -1e-12
        order = np.lexsort(np.round(m.coords[keep], 9).T)
        out.append(d[keep][order])
    np.testing.assert_allclose(out[1], out[0], atol=1e-12)


def test_displace_mesh_detects_inverted_cells():
    m = box_mesh("tet", 3)
    dx = np.zeros_like(m.coords)
    with pytest.raises(ValueError, match="inverts"):
        displace_mesh(m, -2.0 * m.coords * [1, 0, 0])
    assert displace_mesh(m, dx).n_cells == m.n_cells
    assert displace_mesh(m, -2.0 * m.coords, check=False).coords.min() == -1.0


def test_arguments():
    m = flat_plate_mesh("hex", (3, 4, 4))
    with pytest.raises(ValueError, match="plane of symmetry marker"):
        MeshMotion(m, ["plate"], symmetry=["symmetry"])
    with pytest.raises(ValueError, match="more than one"):
        MeshMotion(m, ["plate"], fixed=["plate"])
    with pytest.raises(KeyError):
        MeshMotion(m, ["wing"])
    with pytest.raises(ValueError, match="transition"):
        MeshMotion(m, ["plate"], transition=0.0)
    mo = MeshMotion(m, ["plate"], symmetry=["side"])
    with pytest.raises(ValueError, match="shape"):
        mo.displacement(np.zeros((3, 3)))
    curved = map_mesh(m, lambda x: x + np.stack([0 * x[:, 0], 0 * x[:, 0], 0.1 * x[:, 0] ** 2], 1))
    assert marker_planes(curved, "side") is None
    with pytest.raises(ValueError, match="not planar"):
        MeshMotion(curved, ["plate"], symmetry=["side"])
    (n, c, nodes), = marker_planes(m, "top")
    np.testing.assert_array_equal(n, [0, 1, 0])
    assert c == pytest.approx(m.coords[:, 1].max()) and len(nodes) == len(m.boundary_nodes(["top"]))


def test_two_planes_in_one_marker(device):
    """Both side planes of a quasi-2-D mesh: a motion in the plane stays the same on both sides."""
    m = flat_plate_mesh("hex", (1, 6, 6))
    sides = marker_planes(m, "side")
    assert len(sides) == 2 and all(abs(abs(n[2]) - 1) < 1e-14 for n, _, _ in sides)
    mo = MeshMotion(m, ["plate"], symmetry=["side"], fixed=["inflow", "top", "symmetry"], device=device)
    x = m.coords[mo.nodes]
    d = mo.displacement(np.stack([0 * x[:, 0], 0.05 * np.sin(np.pi * x[:, 0]) ** 2, 0 * x[:, 0]], 1))
    a, b = (nodes[np.lexsort(np.round(m.coords[nodes][:, :2], 9).T)] for _, _, nodes in sides)
    np.testing.assert_allclose(d[a], d[b], atol=1e-13)
    assert np.abs(d[a]).max() > 0.04
