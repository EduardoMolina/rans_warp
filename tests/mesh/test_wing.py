"""Wing grids for the AGARD 445.6 case (milestone M16)."""

import json
from pathlib import Path

import numpy as np
import pytest

from rans_warp.mesh.geometry import cell_volumes
from rans_warp.mesh.topology import check_boundary
from rans_warp.mesh.wing import WingPlanform, section_grid, wing_mesh

DATA = json.loads((Path(__file__).resolve().parents[2] / "cases" / "agard445" / "experiment.json").read_text())
X, Z = np.array(DATA["airfoil"]).T
PLAN = WingPlanform(1.0, 0.66, 1.3661, 1.4511)


def test_section():
    """The first layer follows the ordinates; quadrilaterals are convex and nearly orthogonal at the wall."""
    g = section_grid(X, Z, DATA["nose_radius"], 160, 32, 15.0)
    wall = g[0]
    upper = wall[1:80]
    exact = np.interp(upper[:, 0], X, Z - Z[-1] * X)
    inside = upper[:, 0] > 0.0125  # linear interpolation of the table is poor at the nose
    assert np.abs(upper[inside, 1] - exact[inside]).max() < 3e-4
    np.testing.assert_allclose(wall[1:80, 1], -wall[:80:-1, 1], atol=1e-14)
    assert np.allclose(wall[0], [1.0, 0.0]) and np.allclose(wall[80], [0.0, 0.0], atol=1e-4)
    np.testing.assert_allclose(np.linalg.norm(g[-1] - g[-1].mean(axis=0), axis=1), 15.0, rtol=0.02)
    p = np.concatenate([g, g[:, :1]], axis=1)
    a, b = p[:-1, 1:] - p[:-1, :-1], p[1:, :-1] - p[:-1, :-1]
    assert np.all(np.abs(a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]) > 0.0)
    cos = np.sum(a[0] * b[0], axis=1) / np.linalg.norm(a[0], axis=1) / np.linalg.norm(b[0], axis=1)
    assert np.abs(cos[8:72]).max() < 0.2


@pytest.mark.parametrize("sizes", [(24, 8, 4, 3, 1), (48, 16, 10, 7, 2), (32, 10, 5, 4, 3)])
def test_wing(sizes):
    mesh = wing_mesh(PLAN, X, Z, DATA["nose_radius"], *sizes)
    assert check_boundary(mesh).ok
    volume = 0.0
    for v, det in cell_volumes(mesh.to_device("cpu")).values():
        assert det.numpy().min() > 0.0
        volume += v.numpy().sum()
    assert volume == pytest.approx(np.pi * 15.0**2 * (PLAN.semispan + 15.0), rel=0.08)
    y = mesh.coords[mesh.boundary_nodes(["wing"])]
    assert y[:, 1].max() == pytest.approx(PLAN.semispan) and y[:, 0].max() == pytest.approx(PLAN.sweep + 0.66)
    assert np.all(mesh.coords[mesh.boundary_nodes(["symmetry"]), 1] == 0.0)
    # the wing is closed but for the root section: its area vector is that of the root
    total = np.zeros(3)
    for f in mesh.marker_faces("wing").values():
        x = mesh.coords[f]
        total += 0.5 * np.cross(x[:, 2] - x[:, 0], x[:, -1] - x[:, 1]).sum(axis=0)
    assert abs(total[0]) < 1e-12 and abs(total[2]) < 1e-12
    root = mesh.coords[mesh.boundary_nodes(["wing"])]
    root = root[root[:, 1] == 0.0]
    assert abs(total[1]) == pytest.approx(2.0 * np.trapezoid(*_upper(root)), rel=1e-9)
    assert PLAN.area == pytest.approx(0.83 * 1.3661)


def _upper(root):
    up = root[root[:, 2] >= 0.0]
    order = np.argsort(up[:, 0])
    return up[order, 2], up[order, 0]


def test_errors():
    with pytest.raises(ValueError, match="even number"):
        section_grid(X, Z, 0.001, 31, 8, 15.0)
    with pytest.raises(ValueError, match="across the tip"):
        wing_mesh(PLAN, X, Z, 0.001, interior=0)
