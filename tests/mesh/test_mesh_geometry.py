"""Tests for geometric kernels, orientation fixing and boundary area vectors."""

import numpy as np
import pytest
import warp as wp

from rans_warp.mesh.elements import CELL_INFO, CellType, FaceType
from rans_warp.mesh.generators import box_mesh
from rans_warp.mesh.geometry import (
    boundary_face_area_vectors, cell_volume_to_surface, cell_volumes, cell_volumes_numpy, device_reference, fix_orientation,
    nodal_volumes, quadrature_gradients, quadrature_points,
)
from rans_warp.mesh.mesh import UnstructuredMesh
from rans_warp.mesh.reference import (
    REFERENCE_CENTROID, REFERENCE_NODES, REFERENCE_VOLUME, reference_element, shape_functions, shape_gradients,
)

KINDS = ["hex", "tet", "prism", "pyramid", "mixed"]


def _single_cell(ct, A, b):
    coords = REFERENCE_NODES[ct] @ A.T + b
    return UnstructuredMesh(coords, {ct: np.arange(len(coords))[None, :]})


@pytest.mark.parametrize("ct", list(CellType))
def test_affine_cell_volume(ct, device):
    rng = np.random.default_rng(int(ct))
    A = np.eye(3) + 0.3 * rng.standard_normal((3, 3))
    if np.linalg.det(A) < 0:
        A[:, 0] *= -1
    m = _single_cell(ct, A, rng.standard_normal(3))
    vol, mdet = cell_volumes(m.to_device(device))[ct]
    assert vol.numpy()[0] == pytest.approx(np.linalg.det(A) * REFERENCE_VOLUME[ct], rel=1e-13)
    assert mdet.numpy()[0] == pytest.approx(np.linalg.det(A), rel=1e-13)


@pytest.mark.parametrize("kind", KINDS)
def test_kernel_matches_numpy(kind, device):
    m = box_mesh(kind, (3, 2, 2), perturb=0.15, seed=1)
    out = cell_volumes(m.to_device(device))
    for ct, conn in m.cells.items():
        v_np, d_np = cell_volumes_numpy(m.coords, conn, ct)
        np.testing.assert_allclose(out[ct][0].numpy(), v_np, rtol=1e-12)
        np.testing.assert_allclose(out[ct][1].numpy(), d_np, rtol=1e-12)


@pytest.mark.parametrize("kind", KINDS)
def test_volumes_are_consistent(kind, device):
    m = box_mesh(kind, (3, 2, 2), lengths=(1.0, 2.0, 0.5), perturb=0.15)
    d = m.to_device(device)
    vols = cell_volumes(d)
    total = sum(v.numpy().sum() for v, _ in vols.values())
    assert min(md.numpy().min() for _, md in vols.values()) > 0
    assert nodal_volumes(d).numpy().sum() == pytest.approx(total, rel=1e-13)
    # divergence theorem on the closed boundary: V = 1/3 sum_f x_f . A_f
    av = boundary_face_area_vectors(m)
    div = sum((m.coords[m.faces[ft]].mean(axis=1) * av[ft]).sum() for ft in FaceType) / 3.0
    assert div == pytest.approx(total, rel=1e-12)
    if kind != "mixed":
        assert total == pytest.approx(1.0, rel=1e-12)


@pytest.mark.parametrize("kind", KINDS)
def test_linear_field_gradient_exact(kind, device):
    """P1 (isoparametric) elements reproduce the gradient of a linear field exactly, even when distorted."""
    m = box_mesh(kind, (3, 3, 2), perturb=0.2, seed=4)
    d = m.to_device(device)
    g = np.array([0.7, -1.3, 2.1])
    f = wp.array(1.5 + m.coords @ g, dtype=wp.float64, device=device)
    for ct in m.cells:
        grads = quadrature_gradients(d, ct, f).numpy()
        np.testing.assert_allclose(grads.reshape(-1, 3), np.broadcast_to(g, (grads.size // 3, 3)), atol=1e-11)


def test_fix_orientation_flips_mirrored_cells(device):
    m = box_mesh("mixed", (3, 2, 2))
    rng = np.random.default_rng(0)
    cells, expected = {}, {}
    for ct, c in m.cells.items():
        c = c.copy()
        flip = rng.random(len(c)) < 0.5
        c[flip] = c[flip][:, list(CELL_INFO[ct].mirror)]
        cells[ct], expected[ct] = c, int(flip.sum())
    bad = UnstructuredMesh(m.coords, cells, m.faces, m.face_markers, m.markers)
    for ct, (v, _) in cell_volumes(bad.to_device(device)).items():
        assert (v.numpy() < 0).sum() == expected[ct]
    fixed, report = fix_orientation(bad, device)
    assert report.flipped == expected and report.n_invalid == 0
    assert report.n_flipped == sum(expected.values())
    for ct, (v, md) in cell_volumes(fixed.to_device(device)).items():
        assert np.all(v.numpy() > 0) and np.all(md.numpy() > 0)


def test_fix_orientation_reports_invalid(device):
    # a "tangled" hexahedron: two top nodes swapped -> self-intersecting cell
    x = REFERENCE_NODES[CellType.HEX].copy()
    x[[6, 7]] = x[[7, 6]]
    m = UnstructuredMesh(x, {CellType.HEX: np.arange(8)[None, :]})
    _, report = fix_orientation(m, device)
    assert report.n_invalid == 1


def test_device_reference_cached(device):
    a = device_reference(CellType.PYR, 2, device)
    assert device_reference(CellType.PYR, 2, device) is a
    assert a.N.shape == (8, 5) and a.dN.shape == (8, 5, 3)


def test_boundary_area_vectors_unit_cube():
    m = box_mesh("prism", 2)
    av = boundary_face_area_vectors(m)
    total_area = sum(np.linalg.norm(a, axis=1).sum() for a in av.values())
    assert total_area == pytest.approx(6.0)
    for ft in FaceType:
        np.testing.assert_allclose(np.abs(av[ft]).sum(axis=1), np.linalg.norm(av[ft], axis=1))  # axis-aligned


@pytest.mark.parametrize("ct", list(CellType))
def test_quadrature_points_affine_map(ct, device):
    A = np.array([[1.2, 0.3, -0.1], [0.0, 0.9, 0.2], [0.1, -0.2, 1.1]])
    b = np.array([0.5, -1.0, 2.0])
    m = _single_cell(ct, A, b)
    xq = quadrature_points(m.to_device(device), ct, degree=2).numpy()
    expected = reference_element(ct, 2).points @ A.T + b
    assert xq.shape == (1, len(expected), 3)
    np.testing.assert_allclose(xq[0], expected, atol=1e-14)


@pytest.mark.parametrize("ct", list(CellType))
def test_device_reference_center_gradients(ct, device):
    ref = device_reference(ct, 2, device)
    expected = shape_gradients(ct, REFERENCE_CENTROID[ct][None, :])
    assert ref.dN_center.shape == (1, CELL_INFO[ct].n_nodes, 3)
    np.testing.assert_allclose(ref.dN_center.numpy(), expected, atol=1e-15)
    np.testing.assert_allclose(ref.N_center.numpy(), shape_functions(ct, REFERENCE_CENTROID[ct][None, :]), atol=1e-15)


def test_cell_volume_to_surface():
    """V/S: h/6 for a cube of side h, h/(6 sqrt 6) for a regular tetrahedron; invariant to translation."""
    m = box_mesh("hex", 4, lengths=(2.0, 2.0, 2.0), origin=(3.0, -1.0, 7.0))
    np.testing.assert_allclose(cell_volume_to_surface(m.coords, m.cells[CellType.HEX], CellType.HEX), 0.5 / 6, rtol=1e-12)
    h = 0.3
    tet = h * np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(8.0)  # edge h
    conn = np.array([[0, 1, 2, 3]])
    if cell_volumes_numpy(tet, conn, CellType.TET)[0][0] < 0:
        conn = conn[:, [0, 2, 1, 3]]
    np.testing.assert_allclose(cell_volume_to_surface(tet, conn, CellType.TET), h / (6 * np.sqrt(6.0)), rtol=1e-12)
    # an affine prism: compare with the exact volume and face areas
    A = np.diag([2.0, 1.0, 0.5])
    one = _single_cell(CellType.PRISM, A, np.zeros(3))
    x = one.coords
    tri = 0.5 * np.linalg.norm(np.cross(x[1] - x[0], x[2] - x[0]))
    quads = [np.linalg.norm(x[b] - x[a]) * np.linalg.norm(x[3] - x[0]) for a, b in ((0, 1), (1, 2), (2, 0))]
    expected = tri * np.linalg.norm(x[3] - x[0]) / (2 * tri + sum(quads))
    np.testing.assert_allclose(cell_volume_to_surface(x, one.cells[CellType.PRISM], CellType.PRISM), expected,
                               rtol=1e-12)
