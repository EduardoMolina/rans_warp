"""Tests for the sparse helpers and the GMRES wrapper."""

import numpy as np
import pytest
import scipy.sparse as sps
import warp as wp
import warp.sparse as wps

from rans_warp.linalg.bsr_tools import apply_dirichlet_rows, csr_to_scipy
from warp.optim.linear import LinearOperator, aslinearoperator, preconditioner

from rans_warp.linalg.krylov import KrylovResult, fgmres, solve_gmres
from rans_warp.types import mat66d, vec6d


def _warp_csr(M, device, dtype=wp.float64):
    M = sps.coo_matrix(M)
    A = wps.bsr_zeros(M.shape[0], M.shape[1], block_type=dtype, device=device)
    wps.bsr_set_from_triplets(
        A,
        wp.array(M.row.astype(np.int32), dtype=wp.int32, device=device),
        wp.array(M.col.astype(np.int32), dtype=wp.int32, device=device),
        wp.array(M.data, dtype=dtype, device=device),
    )
    return A


def _nonsymmetric(n=60, seed=0):
    rng = np.random.default_rng(seed)
    M = sps.diags([-1.3, 2.5 + rng.random(n), -0.7], [-1, 0, 1], shape=(n, n)).tolil()
    for _ in range(3 * n):
        i, j = rng.integers(n, size=2)
        M[i, j] += 0.05 * rng.standard_normal()
    return M.tocsr()


def test_csr_round_trip(device):
    M = _nonsymmetric(20)
    back = csr_to_scipy(_warp_csr(M, device))
    assert (back != M).nnz == 0


def test_apply_dirichlet_rows(device):
    M = _nonsymmetric(10)
    A = _warp_csr(M, device)
    rhs = wp.array(np.arange(10.0), dtype=wp.float64, device=device)
    apply_dirichlet_rows(A, rhs, [2, 7], [5.0, -1.0])
    out = csr_to_scipy(A).toarray()
    ref = M.toarray()
    for i, v in ((2, 5.0), (7, -1.0)):
        ref[i] = 0.0
        ref[i, i] = 1.0
    np.testing.assert_array_equal(out, ref)
    np.testing.assert_array_equal(rhs.numpy(), [0, 1, 5, 3, 4, 5, 6, -1, 8, 9])
    # an empty list is a no-op
    apply_dirichlet_rows(A, rhs, [], [])


def test_apply_dirichlet_rows_errors(cpu_device):
    A = _warp_csr(_nonsymmetric(5), cpu_device)
    rhs = wp.zeros(5, dtype=wp.float64, device=cpu_device)
    with pytest.raises(ValueError, match="same length"):
        apply_dirichlet_rows(A, rhs, [0, 1], [1.0])
    A32 = _warp_csr(_nonsymmetric(5), cpu_device, dtype=wp.float32)
    with pytest.raises(ValueError, match="scalar float64"):
        apply_dirichlet_rows(A32, rhs, [0], [1.0])


@pytest.mark.parametrize("method", ["fgmres", "warp"])
@pytest.mark.parametrize("precond", ["diag", "diag_abs", "id"])
def test_solve_gmres(precond, method, device):
    M = _nonsymmetric()
    x_ref = np.linspace(-1.0, 2.0, M.shape[0])
    b = wp.array(M @ x_ref, dtype=wp.float64, device=device)
    x, res = solve_gmres(_warp_csr(M, device), b, tol=1e-12, restart=20, maxiter=400, precond=precond, method=method)
    assert isinstance(res, KrylovResult) and res.converged
    if method == "warp":
        assert res.iterations % 20 == 0  # Warp's GMRES runs whole restart cycles
    np.testing.assert_allclose(x.numpy(), x_ref, atol=1e-9)
    # the reported residual is the true one
    np.testing.assert_allclose(np.linalg.norm(M @ x.numpy() - b.numpy()), res.residual, rtol=1e-3, atol=1e-14)


def test_fgmres_matches_full_gmres_iterations(cpu_device):
    # without restarts, GMRES converges in at most n iterations
    M = _nonsymmetric(25, seed=3)
    b = wp.array(np.ones(25), dtype=wp.float64, device=cpu_device)
    x = wp.zeros_like(b)
    res = fgmres(_warp_csr(M, cpu_device), b, x, tol=1e-13, restart=25, maxiter=25)
    assert res.converged and res.iterations <= 25
    np.testing.assert_allclose(M @ x.numpy(), 1.0, atol=1e-11)


def test_fgmres_restarts_and_initial_guess(cpu_device):
    M = _nonsymmetric(80, seed=5)
    x_ref = np.cos(np.arange(80.0))
    b = wp.array(M @ x_ref, dtype=wp.float64, device=cpu_device)
    x = wp.array(x_ref + 1e-3, dtype=wp.float64, device=cpu_device)
    res = fgmres(_warp_csr(M, cpu_device), b, x, tol=1e-12, restart=5, maxiter=2000)
    assert res.converged and res.iterations > 5
    np.testing.assert_allclose(x.numpy(), x_ref, atol=1e-9)
    # exact initial guess: nothing to do
    res0 = fgmres(_warp_csr(M, cpu_device), b, x, tol=1e-6)
    assert res0.iterations == 0 and res0.converged


def test_fgmres_flexible_preconditioner(cpu_device):
    """A preconditioner that changes at every application (FGMRES must still converge)."""
    M = _nonsymmetric(40, seed=6)
    A = _warp_csr(M, cpu_device)
    diag = M.diagonal()
    calls = {"n": 0}

    def matvec(x, y, z, alpha, beta):
        calls["n"] += 1
        scale = 1.0 + 0.3 * np.sin(calls["n"])  # varies with every call
        zz = alpha * scale * x.numpy() / diag + beta * y.numpy()
        wp.copy(z, wp.array(zz, dtype=wp.float64, device=cpu_device))

    P = LinearOperator(A.shape, wp.float64, cpu_device, matvec)
    x_ref = np.linspace(0.0, 1.0, 40)
    b = wp.array(M @ x_ref, dtype=wp.float64, device=cpu_device)
    x = wp.zeros_like(b)
    res = fgmres(A, b, x, M=P, tol=1e-12, restart=40, maxiter=40)
    assert res.converged and calls["n"] >= res.iterations
    np.testing.assert_allclose(x.numpy(), x_ref, atol=1e-9)


def test_fgmres_block_system(device):
    """6x6 blocks with block-Jacobi, against SciPy's direct solve."""
    import scipy.sparse.linalg as spla

    rng = np.random.default_rng(7)
    n = 30
    S = (sps.random(n, n, density=0.1, random_state=8) + sps.eye(n)).tocoo()
    blocks = rng.standard_normal((S.nnz, 6, 6)) * 0.2
    blocks[S.row == S.col] += 3.0 * np.eye(6)
    A = wps.bsr_zeros(n, n, block_type=mat66d, device=device)
    wps.bsr_set_from_triplets(A, wp.array(S.row.astype(np.int32), dtype=wp.int32, device=device),
                              wp.array(S.col.astype(np.int32), dtype=wp.int32, device=device),
                              wp.array(blocks, dtype=mat66d, device=device))
    dense = np.zeros((6 * n, 6 * n))
    for k, (i, j) in enumerate(zip(S.row, S.col)):
        dense[6 * i:6 * i + 6, 6 * j:6 * j + 6] += blocks[k]
    rhs = rng.standard_normal(6 * n)
    b = wp.array(rhs.reshape(n, 6), dtype=vec6d, device=device)
    x, res = solve_gmres(A, b, tol=1e-12, restart=30, maxiter=500, precond="block_jacobi_direct")
    assert res.converged
    np.testing.assert_allclose(x.numpy().ravel(), spla.spsolve(sps.csr_matrix(dense), rhs), atol=1e-9)


def test_solve_gmres_reports_non_convergence(cpu_device):
    M = _nonsymmetric()
    b = wp.array(np.ones(M.shape[0]), dtype=wp.float64, device=cpu_device)
    for method in ("fgmres", "warp"):
        _, res = solve_gmres(_warp_csr(M, cpu_device), b, tol=1e-14, restart=2, maxiter=2, precond="id",
                             method=method)
        assert not res.converged
        assert res.residual > res.target
    with pytest.raises(ValueError, match="method"):
        solve_gmres(_warp_csr(M, cpu_device), b, method="bicg")
    # a ready-made preconditioner operator is accepted
    A = _warp_csr(M, cpu_device)
    _, res = solve_gmres(A, b, tol=1e-10, precond=preconditioner(A, "diag"))
    assert res.converged
    assert aslinearoperator(A).shape == A.shape


def test_krylov_result_converged_flag():
    assert KrylovResult(3, 1e-9, 1e-8).converged
    assert not KrylovResult(3, 1e-7, 1e-8).converged
