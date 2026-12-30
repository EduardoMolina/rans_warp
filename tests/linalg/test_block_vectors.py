"""Tests of the operations on many Krylov vectors at once and of the orthogonalization built on them."""

import numpy as np
import pytest
import warp as wp
from warp.optim.linear import LinearOperator

from rans_warp.linalg import block_vectors as bv
from rans_warp.linalg.bsr_tools import block_entries
from rans_warp.linalg.krylov import LOCAL_SPACE, ComplexSpace, ComplexVector, VectorSpace, fgmres, fgmres_core
from rans_warp.types import mat66d, vec6d


def _basis(data, device, owned=None):
    """Basis on one device with the rows of ``data`` (``(m, n)`` or ``(m, n, 6)``)."""
    dtype = wp.float64 if data.ndim == 2 else vec6d
    like = wp.zeros(data.shape[1], dtype=dtype, device=device)
    V = bv.Basis([like], len(data), lambda parts: parts[0], owned)
    V.data[0].assign(data)
    return V


@pytest.mark.parametrize("shape", [(11, 5), (20, 3000), (17, 700, 6)])
@pytest.mark.parametrize("k", [1, 8, 10])
def test_dots_and_updates_match_numpy(device, shape, k):
    rng = np.random.default_rng(k)
    X = rng.normal(size=shape)
    flat = X.reshape(shape[0], -1)
    V = _basis(X, device)
    got = LOCAL_SPACE.dots(V, V[k], k)
    np.testing.assert_allclose(got, flat[:k] @ flat[k], rtol=0, atol=1e-13 * flat.shape[1])
    h = rng.normal(size=k)
    LOCAL_SPACE.subtract(V, k, h, V[k], 0.3)
    np.testing.assert_allclose(V[k].numpy().ravel(), 0.3 * (flat[k] - h @ flat[:k]), rtol=1e-12, atol=1e-13)
    np.testing.assert_array_equal(V.data[0].numpy()[:k], X[:k])  # the other vectors are only read
    np.testing.assert_array_equal(V.data[0].numpy()[k + 1:], X[k + 1:])


@pytest.mark.parametrize("n", [50, 1000])
def test_gpu_variants_of_the_kernels(cpu_device, n):
    # what a GPU runs: many lanes (more than entries for n = 50), a reduction on the device, one entry per update thread
    rng = np.random.default_rng(n)
    X, w, k = rng.normal(size=(12, n)), rng.normal(size=n), 11
    V, x = (wp.array(a, dtype=wp.float64, device=cpu_device) for a in (X, w))
    lanes, few = 256, 64
    sums = wp.full((12, lanes), 7.0, dtype=wp.float64, device=cpu_device)
    out = wp.zeros((12, few), dtype=wp.float64, device=cpu_device)
    wp.launch(bv._dots_kernel, dim=(2, lanes), inputs=[V, x, k, n, lanes], outputs=[sums], device=cpu_device)
    wp.launch(bv._reduce_kernel, dim=(k, few), inputs=[sums, lanes // few], outputs=[out], device=cpu_device)
    np.testing.assert_allclose(bv.read_sums([out[:k]]), X[:k] @ w, rtol=0, atol=1e-13 * n)
    h = rng.normal(size=k)
    wp.launch(bv._update_kernel, dim=n, inputs=[V, wp.array(h, dtype=wp.float64, device=cpu_device), k, wp.float64(2.0), 1],
              outputs=[x], device=cpu_device)
    np.testing.assert_allclose(x.numpy(), 2.0 * (w - h @ X[:k]), rtol=1e-12, atol=1e-13)


def test_only_owned_entries_count(device):
    X = np.random.default_rng(0).normal(size=(3, 40, 6))
    V = _basis(X, device, owned=[25])
    np.testing.assert_allclose(LOCAL_SPACE.dots(V, V[2], 2), np.einsum("inr,nr->i", X[:2, :25], X[2, :25]), rtol=1e-12)


def test_all_entries_of_an_array_with_two_axes_count(device):
    X = np.random.default_rng(1).normal(size=(3, 40, 6))
    V = bv.Basis([wp.zeros((40, 6), dtype=wp.float64, device=device)], 3, lambda parts: parts[0])
    V.data[0].assign(X)
    np.testing.assert_allclose(LOCAL_SPACE.dots(V, V[2], 2), np.einsum("inr,nr->i", X[:2], X[2]), rtol=1e-12)


class _Weighted(VectorSpace):
    """Inner product of its own: four times the Euclidean one."""

    def inner(self, a, b):
        return 4.0 * super().inner(a, b)


def test_a_space_with_its_own_inner_product(device):
    """The basis is orthonormal in that inner product, in real and complex arithmetic."""
    assert LOCAL_SPACE.batched and ComplexSpace(LOCAL_SPACE).batched
    space = _Weighted()
    assert not space.batched and not ComplexSpace(space).batched
    X = np.random.default_rng(5).normal(size=(2, 6, 50))
    V = _basis(X[0], device)
    _orthonormalize(space, V, 6)
    Q = V.data[0].numpy()
    np.testing.assert_allclose(4.0 * Q @ Q.T, np.eye(6), rtol=0, atol=1e-14)
    zero = [wp.zeros(50, dtype=wp.float64, device=device) for _ in range(2)]
    Z = ComplexSpace(space).basis(ComplexVector(*zero), 6)
    Z.re.data[0].assign(X[0])
    Z.im.data[0].assign(X[1])
    _orthonormalize(ComplexSpace(space), Z, 6)
    Q = Z.re.data[0].numpy() + 1j * Z.im.data[0].numpy()
    np.testing.assert_allclose(4.0 * Q.conj() @ Q.T, np.eye(6), rtol=0, atol=1e-14)

    # the identity needs one iteration in any inner product
    def identity(x, y, z, alpha, beta):
        out = alpha * x.numpy()
        z.assign(out + beta * y.numpy() if beta else out)

    b = wp.array(X[0, 0], dtype=wp.float64, device=device)
    x = wp.zeros_like(b)
    op = LinearOperator(shape=(50, 50), dtype=wp.float64, device=device, matvec=identity)
    res = fgmres_core(op, b, x, None, 1e-12, 0.0, 5, 5, space)
    assert res.converged and res.iterations == 1
    np.testing.assert_allclose(x.numpy(), X[0, 0], rtol=1e-14)


def test_rejects_other_dtypes(cpu_device):
    with pytest.raises(ValueError, match="float64"):
        bv.Basis([wp.zeros(4, dtype=wp.float32, device=cpu_device)], 2, lambda parts: parts[0])


def _orthonormalize(space, V, m):
    """QR factorization of the first ``m`` vectors; returns the triangular factor."""
    R = np.zeros((m, m), dtype=complex)
    R[0, 0] = space.norm(V[0])
    space.axpy(V[0], V[0], 0.0, 1.0 / R[0, 0].real)
    for j in range(1, m):
        R[:j, j], R[j, j] = space.orthonormalize(V, j)
    return R


def test_orthogonal_to_round_off_for_nearly_dependent_vectors(device):
    # condition number about 1e12: modified Gram-Schmidt alone would lose orthogonality to about 1e-4
    rng = np.random.default_rng(2)
    n, m = 400, 12
    Q1, Q2 = np.linalg.qr(rng.normal(size=(n, m)))[0], np.linalg.qr(rng.normal(size=(m, m)))[0]
    A = (Q1 * np.logspace(0, -12, m)) @ Q2
    V = _basis(A.T, device)
    R = _orthonormalize(LOCAL_SPACE, V, m).real
    Q = V.data[0].numpy()
    np.testing.assert_allclose(Q @ Q.T, np.eye(m), rtol=0, atol=1e-14)
    np.testing.assert_allclose(Q.T @ R, A, rtol=0, atol=1e-14)


def test_vector_in_the_span_and_zero_vector(device):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(4, 300))
    X[:2] = np.linalg.qr(X[:2].T)[0].T
    X[2] = 2.0 * X[0] - 3.0 * X[1]
    X[3] = 0.0
    V = _basis(X, device)
    h, norm = LOCAL_SPACE.orthonormalize(V, 2)
    np.testing.assert_allclose(h, [2.0, -3.0], rtol=1e-14)
    assert norm < 1e-14
    assert np.isfinite(V[2].numpy()).all()
    V[2].assign(X[3])
    h, norm = LOCAL_SPACE.orthonormalize(V, 2)
    assert norm == 0.0 and not h.any() and not V[2].numpy().any()


def test_complex_vectors(device):
    rng = np.random.default_rng(4)
    n, m = 200, 9
    A = rng.normal(size=(m, n)) + 1j * rng.normal(size=(m, n))
    A[5] = A[4] + 1e-9 * A[5]
    space = ComplexSpace(LOCAL_SPACE)
    zero = [wp.zeros(n, dtype=wp.float64, device=device) for _ in range(2)]
    V = space.basis(ComplexVector(*zero), m)
    V.re.data[0].assign(A.real)
    V.im.data[0].assign(A.imag)
    assert space.dots(V, V[3], 3) == pytest.approx([space.inner(V[3], V[i]) for i in range(3)], rel=1e-12)
    np.testing.assert_allclose(space.dots(V, V[3], 3), A[:3].conj() @ A[3], rtol=1e-12)
    R = _orthonormalize(space, V, m)
    Q = V.re.data[0].numpy() + 1j * V.im.data[0].numpy()
    np.testing.assert_allclose(Q.conj() @ Q.T, np.eye(m), rtol=0, atol=1e-14)
    np.testing.assert_allclose(Q.T @ R, A.T, rtol=0, atol=1e-13)


def test_fgmres_stops_at_an_exact_breakdown(device):
    # the Krylov space of the identity has dimension one
    b = wp.array(np.random.default_rng(5).normal(size=(30, 6)), dtype=vec6d, device=device)

    def identity(x, y, z, alpha, beta):
        z.assign(alpha * x.numpy() + (beta * y.numpy() if beta else 0.0))

    x = wp.zeros_like(b)
    result = fgmres(LinearOperator((180, 180), wp.float64, b.device, matvec=identity), b, x, tol=1e-12, restart=10)
    assert result.converged and result.iterations == 1
    np.testing.assert_allclose(x.numpy(), b.numpy(), rtol=1e-14)


def test_block_entries_share_the_memory(device):
    values = wp.zeros(3, dtype=mat66d, device=device)
    view = block_entries(values)
    data = np.arange(108.0).reshape(3, 6, 6)
    view.assign(data)
    np.testing.assert_array_equal(values.numpy(), data)
