"""Tests for element definitions and reference elements (shape functions, quadrature)."""

from itertools import product
from math import factorial

import numpy as np
import pytest

from rans_warp.mesh.elements import (
    CELL_INFO, FACE_INFO, CellType, FaceType, cell_type_from_vtk, face_type_from_vtk,
)
from rans_warp.mesh.reference import (
    REFERENCE_NODES, REFERENCE_VOLUME, quadrature, reference_element, shape_functions, shape_gradients,
)

ALL = list(CellType)


def _interior_points(ct, n=25, seed=0):
    """Random points strictly inside the reference cell."""
    rng = np.random.default_rng(seed)
    pts = []
    while len(pts) < n:
        p = rng.uniform(-1, 1, 3)
        if ct == CellType.TET:
            p = np.abs(p) * 0.9
            if p.sum() >= 0.95:
                continue
        elif ct == CellType.PRISM:
            p[:2] = np.abs(p[:2]) * 0.9
            if p[0] + p[1] >= 0.95:
                continue
        elif ct == CellType.PYR:
            p[2] = abs(p[2]) * 0.9
            if max(abs(p[0]), abs(p[1])) >= 0.95 * (1 - p[2]):
                continue
        pts.append(p)
    return np.array(pts)


# -- element tables -----------------------------------------------------------
def test_cell_info_consistency():
    for ct, info in CELL_INFO.items():
        assert info.cell_type == ct
        assert len(REFERENCE_NODES[ct]) == info.n_nodes
        assert sorted(info.mirror) == list(range(info.n_nodes))
        used = sorted({n for _, f in info.faces for n in f})
        assert used == list(range(info.n_nodes))
        for ft, f in info.faces:
            assert len(f) == FACE_INFO[ft].n_nodes
    assert [len(CELL_INFO[ct].faces) for ct in ALL] == [4, 5, 5, 6]


@pytest.mark.parametrize("ct", ALL)
def test_reference_faces_point_outward(ct):
    """Sum of outward area vectors of a closed cell is zero, and each points away from the centroid."""
    x = REFERENCE_NODES[ct]
    c = x.mean(axis=0)
    total = np.zeros(3)
    for ft, f in CELL_INFO[ct].faces:
        p = x[list(f)]
        if ft == FaceType.TRI:
            a = 0.5 * np.cross(p[1] - p[0], p[2] - p[0])
        else:
            a = 0.5 * np.cross(p[2] - p[0], p[3] - p[1])
        assert np.dot(a, p.mean(axis=0) - c) > 0
        total += a
    np.testing.assert_allclose(total, 0, atol=1e-14)


def test_faces_of_type():
    assert CELL_INFO[CellType.HEX].faces_of_type(FaceType.TRI).shape == (0, 3)
    assert CELL_INFO[CellType.PRISM].faces_of_type(FaceType.QUAD).shape == (3, 4)
    assert CELL_INFO[CellType.PYR].faces_of_type(FaceType.TRI).shape == (4, 3)


def test_vtk_lookup():
    assert cell_type_from_vtk(10) == CellType.TET and cell_type_from_vtk(14) == CellType.PYR
    assert cell_type_from_vtk(13) == CellType.PRISM and cell_type_from_vtk(12) == CellType.HEX
    assert face_type_from_vtk(5) == FaceType.TRI and face_type_from_vtk(9) == FaceType.QUAD
    assert cell_type_from_vtk(5) is None and face_type_from_vtk(10) is None


# -- shape functions ------------------------------------------------------------
@pytest.mark.parametrize("ct", ALL)
def test_kronecker_at_nodes(ct):
    nodes = REFERENCE_NODES[ct]
    np.testing.assert_allclose(shape_functions(ct, nodes), np.eye(len(nodes)), atol=1e-14)


@pytest.mark.parametrize("ct", ALL)
def test_partition_of_unity_and_linear_reproduction(ct):
    p = _interior_points(ct)
    N = shape_functions(ct, p)
    np.testing.assert_allclose(N.sum(axis=1), 1.0, atol=1e-14)
    np.testing.assert_allclose(N @ REFERENCE_NODES[ct], p, atol=1e-14)


@pytest.mark.parametrize("ct", ALL)
def test_gradient_identities(ct):
    p = _interior_points(ct)
    G = shape_gradients(ct, p)
    np.testing.assert_allclose(G.sum(axis=1), 0.0, atol=1e-13)
    # sum_a x_a (x) dN_a = identity
    np.testing.assert_allclose(np.einsum("ai,paj->pij", REFERENCE_NODES[ct], G), np.broadcast_to(np.eye(3), (len(p), 3, 3)),
                               atol=1e-13)


@pytest.mark.parametrize("ct", ALL)
def test_gradients_match_finite_differences(ct):
    p = _interior_points(ct, n=10, seed=3)
    G = shape_gradients(ct, p)
    h = 1e-6
    for j in range(3):
        dp = np.zeros(3)
        dp[j] = h
        fd = (shape_functions(ct, p + dp) - shape_functions(ct, p - dp)) / (2 * h)
        np.testing.assert_allclose(G[:, :, j], fd, atol=1e-8)


def test_pyramid_apex():
    np.testing.assert_allclose(shape_functions(CellType.PYR, [0, 0, 1]), [[0, 0, 0, 0, 1]], atol=1e-14)
    with pytest.raises(ValueError):
        shape_gradients(CellType.PYR, [0, 0, 1])


def test_bad_points_and_types():
    with pytest.raises(ValueError):
        shape_functions(CellType.TET, [0.1, 0.2])
    with pytest.raises(ValueError):
        shape_functions(7, [0, 0, 0])
    with pytest.raises(ValueError):
        shape_gradients(7, [0, 0, 0])
    with pytest.raises(ValueError):
        quadrature(CellType.TET, -1)


# -- quadrature -----------------------------------------------------------------
def _odd_zero(k):
    return 0.0 if k % 2 else 2.0 / (k + 1)


def _exact_monomial(ct, a, b, c):
    if ct == CellType.TET:
        return factorial(a) * factorial(b) * factorial(c) / factorial(a + b + c + 3)
    if ct == CellType.HEX:
        return _odd_zero(a) * _odd_zero(b) * _odd_zero(c)
    if ct == CellType.PRISM:
        return factorial(a) * factorial(b) / factorial(a + b + 2) * _odd_zero(c)
    # pyramid: int (1-z)^(a+b+2) z^c dz * I(a) I(b)
    return _odd_zero(a) * _odd_zero(b) * factorial(c) * factorial(a + b + 2) / factorial(a + b + c + 3)


@pytest.mark.parametrize("ct", ALL)
@pytest.mark.parametrize("degree", range(0, 7))
def test_quadrature_exactness(ct, degree):
    pts, w = quadrature(ct, degree)
    assert np.all(w > 0)
    np.testing.assert_allclose(w.sum(), REFERENCE_VOLUME[ct], rtol=1e-14)
    for a, b, c in product(range(degree + 1), repeat=3):
        if a + b + c > degree:
            continue
        approx = np.sum(w * pts[:, 0] ** a * pts[:, 1] ** b * pts[:, 2] ** c)
        assert approx == pytest.approx(_exact_monomial(ct, a, b, c), abs=1e-13), (a, b, c)


@pytest.mark.parametrize("ct", ALL)
def test_quadrature_points_inside(ct):
    pts, _ = quadrature(ct, 5)
    N = shape_functions(ct, pts)
    assert np.all(N > -1e-12)  # P1 functions are non-negative inside the cell


def test_tet_rule_sizes():
    assert len(quadrature(CellType.TET, 1)[1]) == 1
    assert len(quadrature(CellType.TET, 2)[1]) == 4
    assert len(quadrature(CellType.HEX, 2)[1]) == 8
    assert len(quadrature(CellType.PRISM, 2)[1]) == 8
    assert len(quadrature(CellType.PYR, 2)[1]) == 8


@pytest.mark.parametrize("ct", ALL)
def test_reference_element_tables(ct):
    ref = reference_element(ct, 2)
    assert ref.n_nodes == CELL_INFO[ct].n_nodes
    assert ref.N.shape == (ref.n_points, ref.n_nodes)
    assert ref.dN.shape == (ref.n_points, ref.n_nodes, 3)
    assert reference_element(ct, 2) is ref  # cached
    with pytest.raises(ValueError):
        ref.N[0, 0] = 1.0  # read-only


@pytest.mark.parametrize("ct", ALL)
def test_reference_centroid_is_volume_centroid(ct):
    from rans_warp.mesh.reference import REFERENCE_CENTROID

    pts, w = quadrature(ct, 2)
    np.testing.assert_allclose(w @ pts / w.sum(), REFERENCE_CENTROID[ct], atol=1e-14)
