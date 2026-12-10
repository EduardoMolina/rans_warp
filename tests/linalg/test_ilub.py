"""Tests of the block-ILU smoother with a dual-CFL matrix (ILUB)."""

import numpy as np
import pytest
import warp as wp

from rans_warp.linalg.krylov import fgmres
from rans_warp.linalg.precond import BlockILU0, BlockILUSmoother, Preconditioner
from rans_warp.types import mat66d, vec6d
from rans_warp.mesh.connectivity import SparsityPattern


def _pattern_from_csr(offsets, columns, device):
    return SparsityPattern(len(offsets) - 1, len(columns), wp.array(np.asarray(offsets, np.int32), dtype=wp.int32,
                           device=device), wp.array(np.asarray(columns, np.int32), dtype=wp.int32, device=device),
                           {}, wp.get_device(device))


def _tridiagonal_pattern(n, device):
    offsets, columns = [0], []
    for i in range(n):
        columns += [j for j in (i - 1, i, i + 1) if 0 <= j < n]
        offsets.append(len(columns))
    return _pattern_from_csr(offsets, columns, device)


def _random_matrix(pattern, seed=0, dominance=8.0):
    """Random mat66d matrix on a pattern, block diagonally dominant."""
    rng = np.random.default_rng(seed)
    offs, cols = pattern.offsets.numpy(), pattern.columns.numpy()
    vals = rng.uniform(-1, 1, (pattern.nnz, 6, 6))
    for i in range(pattern.n_rows):
        for p in range(offs[i], offs[i + 1]):
            if cols[p] == i:
                vals[p] += dominance * np.eye(6)
    A = pattern.make_matrix(mat66d)
    A.values.assign(wp.array(vals, dtype=mat66d, device=pattern.device))
    return A, vals


def _dense(pattern, vals):
    n = pattern.n_rows
    offs, cols = pattern.offsets.numpy(), pattern.columns.numpy()
    D = np.zeros((6 * n, 6 * n))
    for i in range(n):
        for p in range(offs[i], offs[i + 1]):
            D[6 * i:6 * i + 6, 6 * cols[p]:6 * cols[p] + 6] = vals[p]
    return D


def _vec(n, device, seed=1):
    return wp.array(np.random.default_rng(seed).normal(size=(n, 6)), dtype=vec6d, device=device)


def test_single_sweep_is_one_ilu_application(cpu_device):
    pattern = _tridiagonal_pattern(12, cpu_device)
    A, _ = _random_matrix(pattern)
    b = _vec(12, cpu_device)
    ilu = BlockILU0(pattern).factorize(A)
    x_ilu = wp.zeros_like(b)
    ilu.apply(b, x_ilu)
    s = BlockILUSmoother(pattern, sweeps=1, relaxation=1.0).factorize(A)
    x = wp.zeros_like(b)
    s.apply(b, x)
    np.testing.assert_allclose(x.numpy(), x_ilu.numpy(), rtol=1e-14, atol=1e-14)


def test_richardson_converges_to_the_solution(cpu_device):
    """With P = A on a tridiagonal pattern ILU(0) is exact; on a general pattern the iteration converges."""
    pattern = _tridiagonal_pattern(10, cpu_device)
    A, vals = _random_matrix(pattern, dominance=3.0)
    b = _vec(10, cpu_device)
    xd = np.linalg.solve(_dense(pattern, vals), b.numpy().ravel()).reshape(-1, 6)
    s = BlockILUSmoother(pattern, sweeps=40, relaxation=0.5).factorize(A)
    x = wp.zeros_like(b)
    s.apply(b, x)
    np.testing.assert_allclose(x.numpy(), xd, atol=1e-10 * np.abs(xd).max())
    assert s.last_iterations == 40


def test_dual_matrix_and_early_stop(cpu_device):
    """Preconditioned by a shifted matrix P = A + cI, the iteration still converges to A^{-1} b."""
    pattern = _tridiagonal_pattern(10, cpu_device)
    A, vals = _random_matrix(pattern, dominance=3.0)
    Pvals = vals.copy()
    offs, cols = pattern.offsets.numpy(), pattern.columns.numpy()
    for i in range(10):
        for p in range(offs[i], offs[i + 1]):
            if cols[p] == i:
                Pvals[p] += 2.0 * np.eye(6)
    P = pattern.make_matrix(mat66d)
    P.values.assign(wp.array(Pvals, dtype=mat66d, device=cpu_device))
    b = _vec(10, cpu_device)
    xd = np.linalg.solve(_dense(pattern, vals), b.numpy().ravel()).reshape(-1, 6)
    s = BlockILUSmoother(pattern, sweeps=500, relaxation=1.0, tol=1e-12).factorize(A, P)
    x = wp.zeros_like(b)
    s.apply(b, x)
    np.testing.assert_allclose(x.numpy(), xd, atol=1e-10 * np.abs(xd).max())
    assert 2 < s.last_iterations < 500  # stopped by tol_C


def test_divergence_stop(cpu_device):
    """An over-relaxed iteration that diverges stops at the divergence tolerance."""
    pattern = _tridiagonal_pattern(10, cpu_device)
    A, vals = _random_matrix(pattern, dominance=3.0)
    Pvals = vals * 0.0
    offs, cols = pattern.offsets.numpy(), pattern.columns.numpy()
    for i in range(10):
        for p in range(offs[i], offs[i + 1]):
            if cols[p] == i:
                Pvals[p] = 0.05 * np.eye(6)  # far too small: x grows ~20x per iteration
    P = pattern.make_matrix(mat66d)
    P.values.assign(wp.array(Pvals, dtype=mat66d, device=cpu_device))
    s = BlockILUSmoother(pattern, sweeps=50, relaxation=1.0, divergence=1e3).factorize(A, P)
    x = wp.zeros(10, dtype=vec6d, device=cpu_device)
    s.apply(_vec(10, cpu_device), x)
    assert s.diverged == 1 and s.last_iterations < 50 and np.all(np.isfinite(x.numpy()))


def test_ilub_preconditions_fgmres(cpu_device):
    pattern = _tridiagonal_pattern(30, cpu_device)
    A, _ = _random_matrix(pattern, dominance=2.0)
    b = _vec(30, cpu_device)
    M = Preconditioner("ilub", pattern, ilub_sweeps=5, ilub_relaxation=0.8).update(A)
    x = wp.zeros_like(b)
    res = fgmres(A, b, x, M=M, tol=1e-10, restart=30, maxiter=30)
    plain = fgmres(A, b, wp.zeros_like(b), tol=1e-10, restart=30, maxiter=30)
    assert res.converged and res.iterations < plain.iterations


def test_smoother_validates():
    with pytest.raises(ValueError, match="sweeps"):
        BlockILUSmoother.__init__(object.__new__(BlockILUSmoother), None, sweeps=0)
    with pytest.raises(ValueError, match="relaxation"):
        BlockILUSmoother.__init__(object.__new__(BlockILUSmoother), None, relaxation=2.5)
