"""Tests of the block ILU(k) preconditioner and of the matrix transpose (milestone M11)."""

import numpy as np
import pytest
import warp as wp

from rans_warp.linalg.bsr_tools import BlockTranspose
from rans_warp.linalg.krylov import fgmres
from rans_warp.linalg.precond import BlockILU0, BlockILUK, Preconditioner, fill_pattern
from rans_warp.mesh.connectivity import SparsityPattern, build_sparsity
from rans_warp.mesh.generators import box_mesh
from rans_warp.types import mat66d, vec6d


def _pattern(mask, device):
    """Pattern of a boolean matrix."""
    rows, cols = np.nonzero(mask)
    off = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=len(mask)))]).astype(np.int32)
    return SparsityPattern(len(mask), len(cols), wp.array(off, dtype=wp.int32, device=device),
                           wp.array(cols.astype(np.int32), dtype=wp.int32, device=device), {}, wp.get_device(device))


def _mask(pattern):
    m = np.zeros((pattern.n_rows, pattern.n_rows), dtype=bool)
    m[np.repeat(np.arange(pattern.n_rows), pattern.row_lengths()), pattern.columns.numpy()] = True
    return m


def _random_symmetric_mask(n, density, seed):
    m = np.random.default_rng(seed).random((n, n)) < density
    return m | m.T | np.eye(n, dtype=bool)


def _levels_of_fill(mask, k):
    """Textbook rule: lev(i, j) = min over m < min(i, j) of lev(i, m) + lev(m, j) + 1, dropped above k."""
    n = len(mask)
    lev = np.where(mask, 0, 10**6)
    for i in range(n):
        for m in range(i):
            if lev[i, m] <= k:
                lev[i, m + 1:] = np.minimum(lev[i, m + 1:], lev[i, m] + lev[m, m + 1:] + 1)
        lev[i][lev[i] > k] = 10**6
    return lev <= k


def _random_matrix(pattern, seed=0, dominance=8.0):
    vals = np.random.default_rng(seed).uniform(-1, 1, (pattern.nnz, 6, 6))
    vals[pattern.diagonal_blocks().numpy()] += dominance * np.eye(6)
    A = pattern.make_matrix(mat66d)
    A.values.assign(vals)
    return A, vals


def _dense(pattern, vals):
    n = pattern.n_rows
    D = np.zeros((n, n, 6, 6))
    D[np.repeat(np.arange(n), pattern.row_lengths()), pattern.columns.numpy()] = vals
    return D.transpose(0, 2, 1, 3).reshape(6 * n, 6 * n)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("level", [0, 1, 2, 3])
def test_fill_pattern(level, seed, device):
    mask = _random_symmetric_mask(40, 0.05, seed)
    pat = _pattern(mask, device)
    filled, blocks = fill_pattern(pat, level)
    np.testing.assert_array_equal(_mask(filled), _levels_of_fill(mask, level))
    np.testing.assert_array_equal(filled.columns.numpy()[blocks.numpy()], pat.columns.numpy())
    for i in range(filled.n_rows):  # sorted columns, as the ILU kernels need
        row = filled.columns.numpy()[filled.offsets.numpy()[i]:filled.offsets.numpy()[i + 1]]
        assert np.all(np.diff(row) > 0)


def test_level_zero_is_ilu0(device):
    pat = build_sparsity(box_mesh("mixed", 3).to_device(device))
    A, _ = _random_matrix(pat)
    a, b = BlockILU0(pat).factorize(A), BlockILUK(pat, 0).factorize(A)
    assert b.fill_ratio == 1.0
    np.testing.assert_array_equal(a.LU.numpy(), b.LU.numpy())
    np.testing.assert_array_equal(a.Dinv.numpy(), b.Dinv.numpy())


def test_full_fill_is_a_direct_solver(device):
    pat = _pattern(_random_symmetric_mask(30, 0.06, 5), device)
    A, vals = _random_matrix(pat, dominance=4.0)
    ilu = BlockILUK(pat, 30)
    b = np.random.default_rng(1).normal(size=(30, 6))
    for scale in (1.0, 2.0):  # refactorization clears the old fill
        A.values.assign(scale * vals)
        x = wp.zeros(30, dtype=vec6d, device=device)
        ilu.factorize(A).apply(wp.array(b, dtype=vec6d, device=device), x)
        ref = np.linalg.solve(scale * _dense(pat, vals), b.ravel()).reshape(-1, 6)
        np.testing.assert_allclose(x.numpy(), ref, rtol=0, atol=1e-11 * np.abs(ref).max())


def test_fill_reduces_iterations(device):
    pat = build_sparsity(box_mesh("hex", 5).to_device(device))
    A, _ = _random_matrix(pat, dominance=12.0)
    b = wp.array(np.random.default_rng(2).normal(size=(pat.n_rows, 6)), dtype=vec6d, device=device)
    its = []
    for k in (0, 1, 2):
        x = wp.zeros_like(b)
        M = Preconditioner("iluk", pat, ilu_fill=k).update(A)
        r = fgmres(A, b, x, M, tol=1e-9, restart=60, maxiter=200)
        assert r.converged
        its.append(r.iterations)
    print("iterations for k = 0, 1, 2:", its)
    assert its[0] > its[1] > its[2]


def test_block_transpose(device):
    pat = build_sparsity(box_mesh("mixed", 3).to_device(device))
    A, vals = _random_matrix(pat)
    T = BlockTranspose(pat)
    At = T(A)
    np.testing.assert_array_equal(_dense(pat, At.values.numpy()[: pat.nnz]), _dense(pat, vals).T)
    np.testing.assert_array_equal(T(At).values.numpy()[: pat.nnz], vals)


def test_rejects_bad_input(cpu_device):
    mask = np.eye(4, dtype=bool)
    mask[0, 2] = True
    pat = _pattern(mask, cpu_device)
    with pytest.raises(ValueError, match="symmetric"):
        fill_pattern(pat, 1)
    with pytest.raises(ValueError, match="symmetric"):
        BlockTranspose(pat)
    with pytest.raises(ValueError, match="non-negative"):
        fill_pattern(_pattern(np.eye(3, dtype=bool), cpu_device), -1)
