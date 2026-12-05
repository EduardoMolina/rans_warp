"""Tests of sectional cuts of surface solutions."""

import numpy as np
import pytest
import pyvista as pv

from rans_warp.post.sections import select_markers, surface_section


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
