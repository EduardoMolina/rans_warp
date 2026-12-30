"""Tests of the block ILU(k) preconditioner and of the matrix transpose (milestone M11)."""

import numpy as np
import pytest
import warp as wp

from rans_warp.linalg.bsr_tools import BlockTranspose
from rans_warp.linalg.krylov import fgmres
from rans_warp.linalg.precond import BlockILU0, BlockILUK, Preconditioner, fill_pattern, multicolor_order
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


@pytest.mark.parametrize("distance", [1, 2, 3])
def test_multicolor_order(distance, device):
    pat = _pattern(_random_symmetric_mask(60, 0.03, 5), device)
    order, color = multicolor_order(pat, distance)
    near = np.linalg.matrix_power(_mask(pat).astype(int), distance) > 0
    np.fill_diagonal(near, False)
    assert not np.any(near & (color[:, None] == color[None, :]))
    np.testing.assert_array_equal(np.sort(order), np.arange(60))
    assert np.all(np.diff(color[order]) >= 0)


@pytest.mark.parametrize("level", [0, 1, 2])
def test_multicolor_factors(level, device):
    """The factors are those of the renumbered matrix, with at most one level per color."""
    pat = build_sparsity(box_mesh("mixed", 4).to_device(device))
    A, vals = _random_matrix(pat, dominance=14.0)
    ilu = BlockILUK(pat, level, "multicolor").factorize(A)
    order, color = multicolor_order(pat, level + 1)
    assert max(ilu.schedule.n_lower, ilu.schedule.n_upper) <= color.max() + 1 < BlockILUK(pat, level).schedule.n_lower
    n = pat.n_rows
    blocks = _dense(pat, vals).reshape(n, 6, n, 6)[order][:, :, order]
    renumbered = _pattern(_mask(pat)[np.ix_(order, order)], device)
    B = renumbered.make_matrix(mat66d)
    r, c = np.repeat(np.arange(n), renumbered.row_lengths()), renumbered.columns.numpy()
    B.values.assign(blocks[r, :, c])
    ref = BlockILUK(renumbered, level).factorize(B)
    np.testing.assert_array_equal(ilu.LU.numpy(), ref.LU.numpy())
    b = np.random.default_rng(3).standard_normal((n, 6))
    x, y = (wp.zeros(n, dtype=vec6d, device=device) for _ in range(2))
    ilu.apply(wp.array(b, dtype=vec6d, device=device), x)
    ref.apply(wp.array(b[order], dtype=vec6d, device=device), y)
    np.testing.assert_array_equal(x.numpy()[order], y.numpy())


def test_multicolor_staged_matrix(device):
    """Changes to the staged copy reach the right blocks."""
    pat = build_sparsity(box_mesh("tet", 3).to_device(device))
    A, vals = _random_matrix(pat)
    B, vb = _random_matrix(pat, seed=1, dominance=2.0)
    diag = pat.diagonal_blocks().numpy()
    C = pat.make_matrix(mat66d)
    shift = np.arange(1.0, pat.n_rows + 1.0)[:, None, None] * np.eye(6)
    vc = vals + 0.5 * vb
    vc[diag] += shift
    C.values.assign(vc)
    ref = BlockILUK(pat, 1, "multicolor").factorize(C)
    pre = Preconditioner("iluk", pat, ilu_ordering="multicolor")
    P = pre.stage(A)
    P.add(B, 0.5)
    v, d = P.values.numpy(), P.diag.numpy()
    v[d] += shift
    P.values.assign(v)
    pre.update(A, P)
    np.testing.assert_allclose(pre.ilu.LU.numpy(), ref.LU.numpy(), rtol=1e-12, atol=1e-12)


def test_rejects_unknown_ordering(cpu_device):
    pat = build_sparsity(box_mesh("tet", 1).to_device(cpu_device))
    with pytest.raises(ValueError, match="ordering"):
        BlockILUK(pat, 1, "nope")


@pytest.mark.parametrize("ordering", ["mesh", "multicolor"])
def test_single_precision_with_every_option(ordering, cpu_device):
    """Stored in single precision, the sweeps of a level, of a component and of all rows still agree to the last bit."""
    pat = build_sparsity(box_mesh("tet", 3).to_device(cpu_device))
    A, _ = _random_matrix(pat, dominance=14.0)
    b = wp.array(np.random.default_rng(3).standard_normal((pat.n_rows, 6)), dtype=vec6d, device=cpu_device)
    out = []
    for precision, options in (("double", {}), ("single", {}), ("single", {"sequential": False}), ("single", {"component_threads": True})):
        x = wp.zeros(pat.n_rows, dtype=vec6d, device=cpu_device)
        ilu = BlockILUK(pat, 1, ordering, precision=precision, **options).factorize(A)
        assert ilu.LU.numpy().dtype == {"double": np.float64, "single": np.float32}[precision]
        ilu.apply(b, x)
        out.append(x.numpy())
    np.testing.assert_allclose(out[1], out[0], rtol=1e-4, atol=1e-7 * np.abs(out[0]).max())
    assert not np.array_equal(out[1], out[0])
    np.testing.assert_array_equal(out[2], out[1])
    np.testing.assert_allclose(out[3], out[1], rtol=1e-10, atol=1e-13 * np.abs(out[0]).max())


@pytest.mark.parametrize("level", [0, 1])
def test_sequential_sweeps_are_the_levels(level, cpu_device):
    """One thread over all rows gives the level-scheduled factors and solution bit by bit."""
    pat = build_sparsity(box_mesh("mixed", 4).to_device(cpu_device))
    A, _ = _random_matrix(pat)
    b = wp.array(np.random.default_rng(3).standard_normal((pat.n_rows, 6)), dtype=vec6d, device=cpu_device)
    out = []
    for sequential in (False, True):
        ilu = BlockILUK(pat, level, sequential=sequential, component_threads=False).factorize(A)
        x = wp.zeros_like(b)
        ilu.apply(b, x)
        out.append((ilu.LU.numpy(), ilu.Dinv.numpy(), x.numpy()))
    assert BlockILUK(pat, level).sequential
    assert not BlockILUK(pat, level, component_threads=True).sequential  # the kernels of the GPU, tested on the CPU
    for levels, one in zip(*out):
        np.testing.assert_array_equal(levels, one)
