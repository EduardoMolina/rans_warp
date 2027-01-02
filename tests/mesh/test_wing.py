"""Wing grids for the AGARD 445.6 case (milestone M16)."""

import json
from pathlib import Path

import numpy as np
import pytest

from rans_warp.mesh.geometry import cell_volumes
from rans_warp.mesh.topology import check_boundary
from rans_warp.mesh.wing import WingPlanform, section_grid, viscous_section_grid, viscous_wing_mesh, wing_mesh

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


@pytest.mark.parametrize("sizes", [(112, 24, 64, 2.5e-5), (24, 5, 12, 1e-3)])
def test_viscous_section(sizes):
    """The wall follows the ordinates, its spacing is the requested one, and every quadrilateral is convex and far from degenerate."""
    around, wake, layers, h = sizes
    g = viscous_section_grid(X, Z, DATA["nose_radius"], around, wake, layers, 15.0, h)
    assert g.shape == (layers + 1, 2 * wake + around + 1, 2)
    np.testing.assert_array_equal(g[:, ::-1] * [1.0, -1.0], g)  # symmetric, so both sides of the wake are the same points
    wall = g[0, wake:wake + around + 1]
    assert np.allclose(wall[[0, -1]], [1.0, 0.0], atol=1e-12) and np.allclose(wall[around // 2], 0.0, atol=1e-4)
    exact = np.interp(wall[:, 0], X, Z - Z[-1] * X)
    inside = wall[:, 0] > 0.0125
    assert np.abs(np.abs(wall[inside, 1]) - exact[inside]).max() < 3e-4
    np.testing.assert_allclose(np.linalg.norm(g[1] - g[0], axis=1), h, rtol=1e-3)
    assert np.all(g[0, :wake, 1] == 0.0) and g[0, 0, 0] == pytest.approx(16.0)
    a, b = np.diff(g[:-1], axis=1), np.diff(g[:, :-1], axis=0)
    c, d = np.diff(g[1:], axis=1), np.diff(g[:, 1:], axis=0)
    for u, v in ((a, b), (a, d), (c, b), (c, d)):
        sine = (u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]) / np.linalg.norm(u, axis=-1) / np.linalg.norm(v, axis=-1)
        assert sine.min() > np.sin(np.radians(55.0))


@pytest.mark.parametrize("sizes", [(112, 24, 64, 1e-6), (24, 5, 12, 1e-3)])
def test_wake_spread(sizes):
    """Thicker cells behind the trailing edge only, on straight lines of the same length and as smooth as at the wall."""
    around, wake, layers, h = sizes
    plain, spread = (viscous_section_grid(X, Z, DATA["nose_radius"], around, wake, layers, 15.0, h, wake_spread=s) for s in (0.0, 2e-3))
    np.testing.assert_array_equal(spread[:, wake:wake + around + 1], plain[:, wake:wake + around + 1])
    np.testing.assert_array_equal(spread[:, ::-1] * [1.0, -1.0], spread)
    np.testing.assert_allclose(spread[..., 0], plain[..., 0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(spread[-1], plain[-1], rtol=1e-12)
    behind = spread[0, :wake, 0] - 1.0
    size, before = (-np.diff(g[:, :wake, 1], axis=0) for g in (spread, plain))
    assert np.all(size > 0.9 * 2e-3 * behind) and np.all(size > 0.9 * before)
    assert (size[1:] / size[:-1]).max() < (before[1:] / before[:-1]).max() * (1.0 + 1e-9)
    slope = np.diff(spread[:, :wake + 1, 1], axis=1) / np.diff(spread[:, :wake + 1, 0], axis=1)
    assert np.abs(slope).max() < 2e-3 * layers


@pytest.mark.parametrize("wake_spread", [-1e-3, 0.2])
def test_wake_spread_out_of_range(wake_spread):
    with pytest.raises(ValueError, match="wake_spread"):
        viscous_section_grid(X, Z, DATA["nose_radius"], 24, 5, 12, 15.0, 1e-3, wake_spread=wake_spread)


@pytest.mark.parametrize("sizes", [(24, 5, 12, 5, 8, 3), (48, 10, 28, 8, 12, 4), (16, 3, 8, 3, 6, 1)])
def test_viscous_wing(sizes):
    h = 1e-3
    mesh = viscous_wing_mesh(PLAN, X, Z, DATA["nose_radius"], h, *sizes, tip_step=0.01)
    assert check_boundary(mesh).ok
    assert len(np.unique(mesh.coords, axis=0)) == mesh.n_nodes  # the wake is not a slit
    volume = 0.0
    for v, det in cell_volumes(mesh.to_device("cpu")).values():
        assert det.numpy().min() > 0.0
        volume += v.numpy().sum()
    # half disk and rectangle behind it, scaled with the chord along the span
    chord2 = PLAN.semispan * (1.0 + 0.66 + 0.66**2) / 3.0 + 15.0 * 0.66**2
    assert volume == pytest.approx((0.5 * np.pi * 15.0**2 + 30.0 * 16.0) * chord2, rel=0.05)
    wing = mesh.coords[mesh.boundary_nodes(["wing"])]
    assert wing[:, 1].max() == pytest.approx(PLAN.semispan) and wing[:, 0].max() == pytest.approx(PLAN.sweep + 0.66)
    assert np.all(mesh.coords[mesh.boundary_nodes(["symmetry"]), 1] == 0.0)
    beyond = np.unique(mesh.coords[mesh.coords[:, 1] > PLAN.semispan, 1])
    assert beyond[0] - PLAN.semispan == pytest.approx(h, rel=1e-6)
    total = np.zeros(3)  # closed but for the root section
    for f in mesh.marker_faces("wing").values():
        x = mesh.coords[f]
        total += 0.5 * np.cross(x[:, 2] - x[:, 0], x[:, -1] - x[:, 1]).sum(axis=0)
    root = wing[wing[:, 1] == 0.0]
    assert abs(total[0]) < 1e-12 and abs(total[2]) < 1e-12
    assert abs(total[1]) == pytest.approx(2.0 * np.trapezoid(*_upper(root)), rel=1e-9)


@pytest.mark.parametrize("sizes", [(24, 5, 12, 5, 6), (48, 10, 28, 8, 9), (16, 3, 8, 3, 2)])
def test_round_tip(sizes):
    """Half a body of revolution at the tip: valid cells, its volume, and the wall spacing all around it."""
    h, (around, wake, layers, span, interior) = 1e-3, sizes
    mesh = viscous_wing_mesh(PLAN, X, Z, DATA["nose_radius"], h, around, wake, layers, span, interior=interior, tip_step=0.01, tip="round")
    assert check_boundary(mesh).ok
    assert len(np.unique(mesh.coords, axis=0)) == mesh.n_nodes
    volume = 0.0
    for v, det in cell_volumes(mesh.to_device("cpu")).values():
        assert det.numpy().min() > 0.0
        volume += v.numpy().sum()
    unit = viscous_section_grid(X, Z, DATA["nose_radius"], around, wake, layers, 15.0, h)
    x, z = np.moveaxis(unit[:, wake + around // 2:], -1, 0)
    a, b, c, d = (np.stack([x[i], z[i]], axis=-1) for i in
                  (np.s_[:-1, :-1], np.s_[:-1, 1:], np.s_[1:, 1:], np.s_[1:, :-1]))
    cross = lambda u, v: 0.5 * np.abs(u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0])  # noqa: E731
    half = moment = 0.0  # area of the upper half of the section grid and its moment about the chord line
    for p, q, r in ((a, b, c), (a, c, d)):
        t = cross(q - p, r - p)
        half, moment = half + t.sum(), moment + (t * (p + q + r)[..., 1] / 3.0).sum()
    inboard = 2.0 * half * PLAN.semispan * (1.0 + 0.66 + 0.66**2) / 3.0
    turned = moment * 0.66**3 * interior * np.sin(np.pi / interior)  # triangles instead of sectors
    assert volume == pytest.approx(inboard + turned, rel=2e-3 if interior > 2 else 0.05)
    wing = mesh.coords[mesh.boundary_nodes(["wing"])]
    tip = wing[wing[:, 1] >= PLAN.semispan - 1e-12]
    np.testing.assert_allclose(np.hypot(tip[:, 1] - PLAN.semispan, tip[:, 2]), np.interp(tip[:, 0], *_side(tip)), atol=1e-12)
    total = np.zeros(3)  # closed but for the root section
    for f in mesh.marker_faces("wing").values():
        x = mesh.coords[f]
        total += 0.5 * np.cross(x[:, 2] - x[:, 0], x[:, -1] - x[:, 1]).sum(axis=0)
    root = wing[wing[:, 1] == 0.0]
    assert abs(total[0]) < 1e-12 and abs(total[2]) < 1e-12
    assert abs(total[1]) == pytest.approx(2.0 * np.trapezoid(*_upper(root)), rel=1e-9)


def test_round_tip_without_cells_beyond():
    """``beyond`` is not used with a round tip, so 0 is as good as any number."""
    a, b = (viscous_wing_mesh(PLAN, X, Z, DATA["nose_radius"], 1e-3, 16, 3, 8, 3, beyond=n, interior=3, tip_step=0.01, tip="round") for n in (0, 6))
    np.testing.assert_array_equal(a.coords, b.coords)


def _side(tip):
    """Upper side of the section at the tip."""
    up = tip[(np.abs(tip[:, 1] - PLAN.semispan) < 1e-12) & (tip[:, 2] >= 0.0)]
    order = np.argsort(up[:, 0])
    return up[order, 0], up[order, 2]


def _upper(root):
    up = root[root[:, 2] >= 0.0]
    order = np.argsort(up[:, 0])
    return up[order, 2], up[order, 0]


def test_errors():
    with pytest.raises(ValueError, match="even number"):
        section_grid(X, Z, 0.001, 31, 8, 15.0)
    with pytest.raises(ValueError, match="across the tip"):
        wing_mesh(PLAN, X, Z, 0.001, interior=0)
    with pytest.raises(ValueError, match="across the tip"):
        viscous_wing_mesh(PLAN, X, Z, 0.001, interior=0)
    with pytest.raises(ValueError, match="beyond it"):
        viscous_wing_mesh(PLAN, X, Z, 0.001, beyond=0)
    with pytest.raises(ValueError, match="around it"):
        viscous_wing_mesh(PLAN, X, Z, 0.001, interior=1, tip="round")
    with pytest.raises(ValueError, match="'flat' or 'round'"):
        viscous_wing_mesh(PLAN, X, Z, 0.001, tip="square")
    with pytest.raises(ValueError, match="even number"):
        viscous_section_grid(X, Z, 0.001, 24, 0, 8, 15.0, 1e-3)
    with pytest.raises(ValueError, match="wall spacing"):
        viscous_section_grid(X, Z, 0.001, 24, 4, 8, 15.0, 3.0)
