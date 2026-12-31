"""Tests of sectional cuts of surface solutions."""

import numpy as np
import pytest
import pyvista as pv

from rans_warp.post.sections import element_of_marker, element_sections, select_markers, surface_section


def _wing(n_theta=80, n_span=6):
    """Elliptic-section 'wing' along y with chord 2 starting at x = 1, plus a flat plate marker."""
    th = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    y = np.linspace(0.0, 1.0, n_span)
    T, Y = np.meshgrid(th, y, indexing="ij")
    X, Z = 1.0 + (1 + np.cos(T)), 0.1 * np.sin(T)
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    faces = []
    for i in range(n_theta):
        for j in range(n_span - 1):
            a, b = i * n_span + j, ((i + 1) % n_theta) * n_span + j
            faces += [4, a, b, b + 1, a + 1]
    wing = pv.PolyData(pts, faces=np.array(faces))
    wing.cell_data["marker"] = np.zeros(wing.n_cells, dtype=np.int32)
    plate = pv.Plane(center=(2, 0.5, -1), direction=(0, 0, 1), i_size=4, j_size=1)
    plate.cell_data["marker"] = np.ones(plate.n_cells, dtype=np.int32)
    surf = (wing + plate).extract_surface(algorithm=None)
    surf.point_data["cp"] = surf.points[:, 0] ** 2 - surf.points[:, 2]
    surf.field_data["marker_names"] = np.array(["wing", "plate"])
    return surf


def test_section_of_wing():
    wing = select_markers(_wing(), ["wing"])
    assert np.all(wing.cell_data["marker"] == 0)
    sec = surface_section(wing, origin=(0, 0.37, 0))
    assert np.allclose(sec.points[:, 1], 0.37)
    assert sec.x_c.min() == pytest.approx(0.0) and sec.x_c.max() == pytest.approx(1.0)
    np.testing.assert_allclose(sec.x_c, (sec.points[:, 0] - 1.0) / 2.0, atol=1e-12)
    # linear interpolation of a smooth field along the cut, ordered around the closed curve
    np.testing.assert_allclose(sec.values, sec.points[:, 0] ** 2 - sec.points[:, 2], atol=1e-3)
    steps = np.linalg.norm(np.diff(sec.points, axis=0), axis=1)
    assert len(sec.points) >= 80 and steps.max() < 0.1


def test_section_errors():
    surf = _wing()
    with pytest.raises(KeyError):
        select_markers(surf, ["fuselage"])
    with pytest.raises(ValueError, match="does not cut"):
        surface_section(select_markers(surf, ["wing"]), origin=(0, 5.0, 0))


# ---- elements of a high-lift wing ----------------------------------------------------------------------------------------

def _ellipse(x0, x1, z0, thick, n):
    """Points of an ellipse from the trailing edge over the upper side (counterclockwise, x right, z up)."""
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.stack([0.5 * (x0 + x1) + 0.5 * (x1 - x0) * np.cos(t), z0 + thick * np.sin(t)], axis=1)


def _high_lift(names, caps=False, sweep=0.5, bracket=True):
    """Slat, main wing with a flap cove and, on the inner half of the span, a bracket under its nose; flap.

    ``names`` gives the marker of each part: slat, main, cove, bracket, flap.
    """
    n = 60
    main = _ellipse(1.1, 5.0, 0.0, 0.4, n)
    part = np.array(["main"] * n, dtype=object)  # part of the edge from point k to k + 1
    mid = 0.5 * (main + np.roll(main, -1, axis=0))
    part[(mid[:, 0] > 4.2) & (mid[:, 1] < 0.0)] = "cove"
    held = np.nonzero((mid[:, 0] > 1.4) & (mid[:, 0] < 2.0) & (mid[:, 1] < 0.0))[0]
    parts = {"slat": (_ellipse(0.0, 1.0, -0.6, 0.15, n), np.array(["slat"] * n, dtype=object)),
             "main": (main, part), "flap": (_ellipse(4.9, 6.0, -0.7, 0.12, n), np.array(["flap"] * n, dtype=object))}
    pts, faces, marker = [], [], []
    y = np.linspace(0.0, 4.0, 9)
    for key, (xz, edge) in parts.items():
        first = sum(len(p) for p in pts)
        for k, yk in enumerate(y):
            ring = xz.copy()
            if key == "main" and bracket and yk <= 2.0:  # pull the bracket down from the wall
                ring[held[1:], 1] -= 0.5
            pts.append(np.column_stack([ring[:, 0] + sweep * yk, np.full(n, yk), ring[:, 1]]))
            if k:
                for i in range(n):
                    a, b = first + (k - 1) * n + i, first + (k - 1) * n + (i + 1) % n
                    faces += [4, a, b, b + n, a + n]
                    marker.append("bracket" if key == "main" and bracket and i in held and yk <= 2.0 else edge[i])
        if caps:
            for k in (0, len(y) - 1):
                for i in range(1, n - 1):
                    faces += [3, first + k * n, first + k * n + i, first + k * n + i + 1]
                    marker.append(edge[0])
    surf = pv.PolyData(np.concatenate(pts), faces=np.array(faces))
    order = list(names)
    surf.cell_data["marker"] = np.array([order.index(m) for m in marker], dtype=np.int32)
    surf.field_data["marker_names"] = np.array([names[k] for k in order])
    surf.point_data["cp"] = 2.0 * surf.points[:, 0] - surf.points[:, 2]
    return surf


NAMES = {"slat": "SLAT", "main": "WING", "cove": "FLAP_COVE", "bracket": "SLAT_BRACKETS", "flap": "FLAP"}


@pytest.mark.parametrize("name, element", [
    ("SLAT_UPPER", "slat"), ("SLAT_BRACKETS", "other"), ("SLAT_COVE", "slat"), ("WING_UNDER_SLAT", "main"), ("FLAP_COVE", "main"),
    ("FLAP_TE", "flap"), ("flap_upper", "flap"), ("Main-Element", "main"), ("5_WING_TE", "main"), ("WING_FUSE", "other"),
    ("FUSE_MID", "other"), ("NAC_INNER", "other"), ("FLAP_TRACK", "other"), ("Quad-4-Bndry", None), ("AIRFOIL", None)])
def test_element_of_marker(name, element):
    assert element_of_marker(name) == element


def _check_curve(c, y):
    """On the plane, without jumps, lower side first, and with the interpolated field."""
    assert np.allclose(c.points[:, 1], y, atol=1e-3)
    np.testing.assert_allclose(c.values["cp"], 2.0 * c.points[:, 0] - c.points[:, 2], atol=1e-9)
    assert np.linalg.norm(np.diff(c.points, axis=0), axis=1).max() < 0.3
    x, z = c.points[:, 0], c.points[:, 2]
    assert np.sum(x * np.roll(z, -1) - np.roll(x, -1) * z) < 0.0  # clockwise: trailing edge, lower side, nose, upper side
    if c.element != "other":
        assert z[c.upper].mean() > z[~c.upper].mean()


def test_elements_away_from_brackets():
    y = 3.3
    curves = element_sections(_high_lift(NAMES), y)
    assert [c.element for c in curves] == ["slat", "main", "flap"]
    for c, (x0, x1) in zip(curves, ((0.0, 1.0), (1.1, 5.0), (4.9, 6.0))):
        _check_curve(c, y)
        assert c.closed and c.by == "name" and np.array_equal(c.points[0], c.points[-1])
        assert c.points[0, 0] == pytest.approx(x1 + 0.5 * y, abs=1e-6)  # starts at the trailing edge
        assert c.points[:, 0].min() == pytest.approx(x0 + 0.5 * y, abs=0.02)
    assert set(curves[1].markers) == {"WING", "FLAP_COVE"}  # the cove is part of the main wing


def test_bracket_is_taken_out():
    curves = element_sections(_high_lift(NAMES), 1.1)
    assert [c.element for c in curves] == ["slat", "main", "flap", "other"]
    main, bracket = curves[1], curves[3]
    assert not main.closed and bracket.markers == ("SLAT_BRACKETS",)
    assert main.points[:, 2].min() > -0.41 and bracket.points[:, 2].min() < -0.8
    for c in curves[:3]:
        _check_curve(c, 1.1)


def test_elements_by_position_and_by_hand():
    plain = dict(zip(NAMES, ("s1", "s2", "s3", "s4", "s5")))
    curves = element_sections(_high_lift(plain, bracket=False), 3.3)
    assert [(c.element, c.by) for c in curves] == [("slat", "position"), ("main", "position"), ("flap", "position")]
    wrong = {**NAMES, "flap": "WING_AFT"}  # a name that misleads
    assert [c.element for c in element_sections(_high_lift(wrong), 3.3)] == ["slat", "main", "main"]
    assert [c.element for c in element_sections(_high_lift(wrong), 3.3, elements={"WING_AFT": "flap"})] == ["slat", "main", "flap"]
    with pytest.raises(ValueError, match="unknown elements"):
        element_sections(_high_lift(NAMES), 3.3, elements={"FLAP": "tail"})


def test_single_wing_is_one_curve():
    wing = select_markers(_wing(), ["wing"])
    wing.field_data["marker_names"] = np.array(["wing", "plate"])
    (c,) = element_sections(wing, 0.37)
    assert c.element == "main" and c.closed and c.points[:, 0].max() == pytest.approx(3.0)


@pytest.mark.parametrize("y", [0.0, 1.0, 4.0])
def test_stations_on_nodes_and_flat_ends(y):
    """Planes through node rows, the symmetry plane and flat end caps still give one closed curve per element."""
    curves = element_sections(_high_lift(NAMES, caps=True, bracket=False), y)
    assert [c.element for c in curves] == ["slat", "main", "flap"]
    for c in curves:
        assert c.closed
        _check_curve(c, y)


def test_station_outside():
    with pytest.raises(ValueError, match="outside the surface"):
        element_sections(_high_lift(NAMES), 4.5)
