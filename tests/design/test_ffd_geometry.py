"""FFD box, design variables, thickness and volume (milestone M14)."""

import numpy as np
import pytest

from rans_warp.design.ffd import BoxSection, FFDBox, ShapeVariables, bernstein
from rans_warp.design.geometry import thickness_points, volume_weights
from rans_warp.io.mesh_io import read_mesh
from rans_warp.mesh.generators import box_mesh, map_mesh
from rans_warp.mesh.motion import displace_mesh
from rans_warp.mesh.topology import orient_boundary_faces


def _wing_points(rng, m=400):
    """Points inside a swept, tapered wing with span 1.2 to 3.2."""
    e, xi, zeta = rng.random((3, m))
    chord = 1.0 - 0.5 * e
    return np.stack([0.8 * e + chord * xi, 1.2 + 2.0 * e, 0.1 * e + 0.12 * chord * (zeta - 0.5)], axis=1)


def test_bernstein():
    t = np.linspace(-0.02, 1.02, 11)
    for n in (1, 2, 5):
        B = bernstein(n, t)
        assert B.shape == (11, n)
        assert B.sum(axis=1) == pytest.approx(1.0, abs=1e-14)
        if n > 1:  # linear precision
            assert B @ np.linspace(0.0, 1.0, n) == pytest.approx(t, abs=1e-14)


@pytest.mark.parametrize("shape", [(4, 1, 2), (6, 3, 2), (5, 4, 3)])
def test_box_reproduces_points(shape):
    """The undeformed lattice gives the points back, and the box fits tightly around the wall."""
    x = _wing_points(np.random.default_rng(1))
    box = FFDBox.around(x, shape, margin=0.1)
    c = box.coordinates(x)
    assert c.min() > -1e-12 and c.max() < 1.0 + 1e-12
    assert c[:, 0].min() < 1e-9 and c[:, 0].max() > 1.0 - 1e-9
    W = box.weights(x)
    if shape[1] > 1:  # trilinear corners, except for the product of sweep and taper with the thickness
        assert (W @ box.points.reshape(-1, 3))[:, 1] == pytest.approx(x[:, 1], abs=1e-12)
        assert W @ box.points[..., 0].ravel() == pytest.approx(x[:, 0], abs=2e-12 if shape[1] == 2 else 0.05)
    assert W.sum(axis=1) == pytest.approx(1.0, abs=1e-13)


def test_two_span_stations_are_trilinear():
    x = _wing_points(np.random.default_rng(2))
    box = FFDBox(BoxSection(1.0, (-0.1, 1.2), (-0.2, 0.2)), BoxSection(3.5, (0.7, 1.5), (-0.1, 0.3)), (5, 2, 3))
    with pytest.raises(ValueError, match="outside the FFD box"):
        box.weights(x + [0.0, 1.0, 0.0])
    eta, xi, zeta = 0.3, 0.6, 0.25
    y = 1.0 + 2.5 * eta
    p = np.array([[(-0.1 + 0.8 * eta) + xi * (1.3 - 0.5 * eta), y, (-0.2 + 0.1 * eta) + zeta * 0.4]])
    assert box.coordinates(p)[0] == pytest.approx([xi, eta, zeta], abs=1e-14)
    assert box.weights(p) @ box.points.reshape(-1, 3) == pytest.approx(p, abs=1e-14)


def test_variables():
    x = _wing_points(np.random.default_rng(3))
    box = FFDBox.around(x, (6, 3, 2))
    v = ShapeVariables(box, shape=True, twist=True)
    assert len(v.names) == 4 * 3 * 2 + 2 and v.names[-2:] == ["twist_1", "twist_2"]
    D = v.displacement_matrix(x)
    d = np.random.default_rng(4).normal(size=len(v.names)) * 0.01
    # the map of the control points and that of the nodes are the same deformation
    moved = box.weights(x) @ (v.control_points(d) - box.points).reshape(-1, 3)
    assert moved[:, 2] == pytest.approx(D @ d, abs=1e-15) and np.all(moved[:, :2] == 0.0)
    # leading and trailing edge of the box: moved by the twist only
    ends = box.points[[0, -1]].reshape(-1, 3)
    E = v.displacement_matrix(ends, 1e-9)
    assert np.all(np.abs(E[:, :-2]) < 1e-14)
    # one degree at the tip: a shear of -1 degree about the quarter chord, nose up
    tip = box.points[:, -1, 0]
    dz = v.displacement_matrix(tip, 1e-9)[:, -1]
    quarter = tip[0, 0] + 0.25 * box.chords[-1]
    assert dz == pytest.approx(-np.radians(1.0) * (tip[:, 0] - quarter), abs=1e-14) and dz[0] > 0.0
    with pytest.raises(ValueError, match="twist"):
        ShapeVariables(FFDBox.around(x, (6, 1, 2)), twist=True)
    with pytest.raises(ValueError, match="no shape variables"):
        ShapeVariables(box, shape=False)


@pytest.fixture(scope="module", params=["hex", "tet"])
def body(request):
    """A lens-shaped body cut out of a channel: the 'walls' are the lower and upper boundary of the fluid around it.

    The fluid is what is outside, so the box mesh is used inside out: its zmin and zmax faces, reoriented, bound the body.
    """
    m = box_mesh(request.param, (12, 3, 1), (1.0, 2.0, 1.0))

    def f(x):
        t = 0.02 + 0.4 * x[:, 0] * (1.0 - x[:, 0]) * (1.0 - 0.2 * x[:, 1])
        x[:, 2] = 0.05 * x[:, 0] + (x[:, 2] - 0.5) * t
        return x

    return map_mesh(m, f)


def _flipped(m):
    """The same mesh with its boundary faces pointing inward, as the walls of a body in a flow do."""
    from dataclasses import replace

    m, _ = orient_boundary_faces(m)
    return replace(m, faces={ft: f[:, ::-1].copy() for ft, f in m.faces.items()})


def test_volume_is_exact_and_linear(body):
    from rans_warp.mesh.geometry import cell_volumes

    def volume(m):
        return sum(float(v.numpy().sum()) for v, _ in cell_volumes(m.to_device("cpu")).values())

    # end faces x = const and side faces y = const have no part in the flux of z
    w = volume_weights(_flipped(body), ["zmin", "zmax"])
    assert w @ body.coords[:, 2] == pytest.approx(volume(body), rel=1e-12)
    dz = np.zeros_like(body.coords)
    dz[:, 2] = 0.03 * np.sin(3.0 * body.coords[:, 0]) * np.sign(body.coords[:, 2] - 0.05 * body.coords[:, 0])
    moved = displace_mesh(body, dz, "cpu")
    assert w @ moved.coords[:, 2] == pytest.approx(volume(moved), rel=1e-12)


def test_thickness(body):
    chord, span = [0.21, 0.5, 0.9], [0.1, 1.0 / 3.0, 0.8]  # 1/3 is a plane of nodes
    up, low = thickness_points(body, ["zmin", "zmax"], chord, span)
    t = (up - low).reshape(3, 3, 3)
    assert np.all(t[..., :2] == 0.0)
    x, y = up.reshape(3, 3, 3)[..., 0], up.reshape(3, 3, 3)[..., 1]
    assert x == pytest.approx(np.tile(chord, (3, 1)), abs=1e-12)
    assert y == pytest.approx(2.0 * np.array(span)[:, None] + 0.0 * x, abs=1e-12)
    exact = 0.02 + 0.4 * x * (1.0 - x) * (1.0 - 0.2 * y)
    assert t[1, :, 2] == pytest.approx(exact[1], abs=0.8 / 8.0 / 144)  # interpolated between nodes along x only
    assert t[..., 2] == pytest.approx(exact, abs=0.8 / 8.0 / 144 + 0.08 / 12.0 * (2.0 / 3.0) / 4.0)  # and across triangles
    with pytest.raises(ValueError, match="between 0 and 1"):
        thickness_points(body, ["zmin", "zmax"], [0.0], [0.5])
    with pytest.raises(ValueError, match="no thickness"):
        thickness_points(body, ["zmax"], [0.5], [0.5])


def test_read_2d_su2(tmp_path):
    """A triangle and a square with a hole-free boundary become a prism and a hexahedron with lift along z."""
    f = tmp_path / "plane.su2"
    f.write_text("NDIME= 2\nNELEM= 2\n9 0 1 2 3 0\n5 1 4 2 1\nNPOIN= 5\n0 0 0\n1 0 1\n1 1 2\n0 1 3\n2 0 4\n"
                 "NMARK= 2\nMARKER_TAG= low\nMARKER_ELEMS= 2\n3 0 1\n3 1 4\nMARKER_TAG= rest\nMARKER_ELEMS= 3\n3 4 2\n3 2 3\n3 3 0\n")
    with pytest.raises(ValueError, match="--width"):
        read_mesh(f)
    m = read_mesh(f, width=0.25)
    assert m.n_nodes == 10 and m.n_cells == 2
    assert m.marker_face_counts() == {"low": 2, "rest": 3, "SIDE": 4}
    from rans_warp.mesh.geometry import cell_volumes
    from rans_warp.mesh.topology import check_boundary

    assert sum(float(v.numpy().sum()) for v, _ in cell_volumes(m.to_device("cpu")).values()) == pytest.approx(1.5 * 0.25)
    r = check_boundary(m)
    assert r.ok, r
    assert np.ptp(m.coords, axis=0) == pytest.approx([2.0, 0.25, 1.0])
    from rans_warp.cli import main

    assert main(["convert", str(f), str(tmp_path / "out.su2"), "--width", "0.25"]) == 0
    assert read_mesh(tmp_path / "out.su2").marker_face_counts() == m.marker_face_counts()
    f.write_text(f.read_text().replace("low", "SIDE"))
    with pytest.raises(ValueError, match="side planes"):
        read_mesh(f, width=0.25)
