"""Tests for boundary-face reference elements, face quadrature and face area vectors."""

import numpy as np
import pytest
import warp as wp

from rans_warp.mesh.elements import CELL_INFO, CellType, FaceType
from rans_warp.mesh.generators import box_mesh
from rans_warp.mesh.geometry import boundary_face_area_vectors, device_face_reference, face_area_vector
from rans_warp.mesh.reference import (
    REFERENCE_FACE_AREA, REFERENCE_FACE_NODES, REFERENCE_NODES, face_quadrature, face_shape_functions,
    face_shape_gradients, reference_face, shape_functions,
)

FACES = list(FaceType)


@pytest.mark.parametrize("ft", FACES)
def test_face_shape_functions(ft):
    nodes = REFERENCE_FACE_NODES[ft]
    np.testing.assert_allclose(face_shape_functions(ft, nodes), np.eye(len(nodes)), atol=1e-15)
    pts, _ = face_quadrature(ft, 4)
    N = face_shape_functions(ft, pts)
    np.testing.assert_allclose(N.sum(axis=1), 1.0)
    np.testing.assert_allclose(N @ nodes, pts, atol=1e-14)  # linear reproduction
    g = face_shape_gradients(ft, pts)
    h = 1e-6
    for k in range(2):
        e = np.zeros(2)
        e[k] = h
        fd = (face_shape_functions(ft, pts + e) - face_shape_functions(ft, pts - e)) / (2 * h)
        np.testing.assert_allclose(g[:, :, k], fd, atol=1e-9)


def _face_monomial_exact(ft, a, b):
    from math import factorial

    if ft == FaceType.TRI:
        return factorial(a) * factorial(b) / factorial(a + b + 2)
    one = lambda k: 0.0 if k % 2 else 2.0 / (k + 1)  # noqa: E731
    return one(a) * one(b)


@pytest.mark.parametrize("ft", FACES)
@pytest.mark.parametrize("degree", [0, 1, 2, 3, 4, 5])
def test_face_quadrature_exactness(ft, degree):
    pts, w = face_quadrature(ft, degree)
    assert w.sum() == pytest.approx(REFERENCE_FACE_AREA[ft])
    assert np.all(w > 0)
    for a in range(degree + 1):
        for b in range(degree + 1 - a):
            val = w @ (pts[:, 0] ** a * pts[:, 1] ** b)
            assert val == pytest.approx(_face_monomial_exact(ft, a, b), abs=1e-14)


def test_face_errors():
    with pytest.raises(ValueError):
        face_quadrature(FaceType.TRI, -1)
    with pytest.raises(ValueError):
        face_shape_functions(FaceType.TRI, np.zeros((2, 3)))


@pytest.mark.parametrize("ct", list(CellType))
def test_cell_basis_traces_are_face_basis(ct):
    """On each face, the cell basis equals the face basis on the face nodes and vanishes elsewhere."""
    info = CELL_INFO[ct]
    for ft, local in info.faces:
        pts, _ = face_quadrature(ft, 3)
        Nf = face_shape_functions(ft, pts)
        xi = Nf @ REFERENCE_NODES[ct][list(local)]
        xi[:, 2] = np.minimum(xi[:, 2], 1.0 - 1e-12)  # stay off the pyramid apex
        Nc = shape_functions(ct, xi)
        np.testing.assert_allclose(Nc[:, list(local)], Nf, atol=1e-12)
        others = [k for k in range(info.n_nodes) if k not in local]
        np.testing.assert_allclose(Nc[:, others], 0.0, atol=1e-12)


@wp.kernel
def _area_kernel(coords: wp.array(dtype=wp.vec3d), faces: wp.array2d(dtype=wp.int32),
                 w: wp.array(dtype=wp.float64), dN: wp.array3d(dtype=wp.float64), out: wp.array(dtype=wp.vec3d)):
    f = wp.tid()
    s = wp.vec3d()
    for q in range(w.shape[0]):
        s += w[q] * face_area_vector(coords, faces, f, dN, q)
    out[f] = s


@pytest.mark.parametrize("kind", ["tet", "hex", "mixed", "pyramid", "prism"])
def test_face_area_vectors_match_host(kind, device):
    m = box_mesh(kind, 3, perturb=0.2, seed=7)
    # move boundary nodes in-plane too? box faces stay planar; distort the whole mesh with a smooth map
    m.coords[:] = m.coords + 0.1 * np.sin(2.0 * m.coords[:, [1, 2, 0]])
    dm = m.to_device(device)
    host = boundary_face_area_vectors(m)
    total = np.zeros(3)
    for ft, faces in dm.faces.items():
        ref = device_face_reference(ft, 2, device)
        out = wp.zeros(faces.shape[0], dtype=wp.vec3d, device=device)
        wp.launch(_area_kernel, dim=faces.shape[0], inputs=[dm.coords, faces, ref.weights, ref.dN], outputs=[out],
                  device=device)
        np.testing.assert_allclose(out.numpy(), host[ft], atol=1e-14)
        total += out.numpy().sum(axis=0)
        assert ref.N.shape == (len(reference_face(ft, 2).weights), faces.shape[1])
    np.testing.assert_allclose(total, 0.0, atol=1e-13)  # closed surface


def test_device_mesh_faces(cpu_device):
    m = box_mesh("mixed", 2)
    dm = m.to_device(cpu_device)
    for ft, f in m.faces.items():
        if len(f):
            np.testing.assert_array_equal(dm.faces[ft].numpy(), f)
            np.testing.assert_array_equal(dm.face_markers[ft].numpy(), m.face_markers[ft])
        else:
            assert ft not in dm.faces
