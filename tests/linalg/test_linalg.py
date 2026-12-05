"""Tests for the sparse helpers and the GMRES wrapper."""

import numpy as np
import pytest
import scipy.sparse as sps
import warp as wp
import warp.sparse as wps

from rans_warp.linalg.bsr_tools import apply_dirichlet_rows, csr_to_scipy
from rans_warp.linalg.krylov import KrylovResult, solve_gmres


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


@pytest.mark.parametrize("precond", ["diag", "diag_abs", "id"])
def test_solve_gmres(precond, device):
    M = _nonsymmetric()
    x_ref = np.linspace(-1.0, 2.0, M.shape[0])
    b = wp.array(M @ x_ref, dtype=wp.float64, device=device)
    x, res = solve_gmres(_warp_csr(M, device), b, tol=1e-12, restart=20, maxiter=400, precond=precond)
    assert isinstance(res, KrylovResult) and res.converged
    assert res.iterations % 20 == 0  # Warp's GMRES runs whole restart cycles
    np.testing.assert_allclose(x.numpy(), x_ref, atol=1e-9)


def test_solve_gmres_reports_non_convergence(cpu_device):
    M = _nonsymmetric()
    b = wp.array(np.ones(M.shape[0]), dtype=wp.float64, device=cpu_device)
    _, res = solve_gmres(_warp_csr(M, cpu_device), b, tol=1e-14, restart=2, maxiter=2, precond="id")
    assert not res.converged
    assert res.residual > res.target


def test_krylov_result_converged_flag():
    assert KrylovResult(3, 1e-9, 1e-8).converged
    assert not KrylovResult(3, 1e-7, 1e-8).converged
