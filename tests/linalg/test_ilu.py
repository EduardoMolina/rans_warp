"""Tests of the block ILU(0) preconditioner (milestone M4)."""

import numpy as np
import pytest
import warp as wp

from rans_warp.discretization.euler import EulerDiscretization
from rans_warp.linalg.krylov import fgmres
from rans_warp.linalg.precond import BlockILU0, Preconditioner, level_schedule
from rans_warp.mesh.connectivity import SparsityPattern, build_sparsity
from rans_warp.mesh.generators import box_mesh
from rans_warp.physics.gas import FreeStream, primitive_to_conservative
from rans_warp.solver.ptc import PTCSettings, _add_pseudo_time_kernel
from rans_warp.types import mat66d, vec6d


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


def _factors(pattern, LU):
    """Dense unit-lower L and upper U from the packed factors (upper blocks stored as U_ii^{-1} U_ij)."""
    n = pattern.n_rows
    offs, cols = pattern.offsets.numpy(), pattern.columns.numpy()
    diag = pattern.diagonal_blocks().numpy()
    L, U = np.eye(6 * n), np.zeros((6 * n, 6 * n))
    for i in range(n):
        for p in range(offs[i], offs[i + 1]):
            j = cols[p]
            block = LU[diag[i]] @ LU[p] if j > i else LU[p]
            (L if j < i else U)[6 * i:6 * i + 6, 6 * j:6 * j + 6] = block
    return L, U


def _mesh_pattern(kind, n, device, perturb=0.0):
    return build_sparsity(box_mesh(kind, n, perturb=perturb).to_device(device))


def _apply(ilu, b_np, device):
    b = wp.array(b_np, dtype=vec6d, device=device)
    x = wp.zeros_like(b)
    ilu.apply(b, x)
    return x.numpy()


# ----------------------------------------------------------------------------
def test_level_schedule_is_valid(cpu_device):
    pat = _mesh_pattern("mixed", 3, cpu_device)
    offs, cols = pat.offsets.numpy(), pat.columns.numpy()
    s = level_schedule(offs, cols)
    for rows, lo, upper in ((s.lower_rows, s.lower_offsets, False), (s.upper_rows, s.upper_offsets, True)):
        assert sorted(rows.tolist()) == list(range(pat.n_rows))  # every row exactly once
        level = np.empty(pat.n_rows, dtype=int)
        for k in range(len(lo) - 1):
            level[rows[lo[k]:lo[k + 1]]] = k
        for i in range(pat.n_rows):
            deps = [j for j in cols[offs[i]:offs[i + 1]] if (j > i if upper else j < i)]
            assert all(level[j] < level[i] for j in deps)  # dependencies are in earlier levels


def test_level_schedule_of_a_chain():
    offs, cols = [0], []
    n = 7
    for i in range(n):
        cols += [j for j in (i - 1, i, i + 1) if 0 <= j < n]
        offs.append(len(cols))
    s = level_schedule(np.array(offs), np.array(cols))
    assert s.n_lower == n and s.n_upper == n  # fully sequential
    assert s.lower_rows.tolist() == list(range(n)) and s.upper_rows.tolist() == list(range(n))[::-1]


@pytest.mark.parametrize("component_threads", [False, True], ids=["row-threads", "component-threads"])
@pytest.mark.parametrize("kind", ["tet", "hex", "mixed"])
def test_ilu0_matches_matrix_on_pattern(kind, component_threads, device):
    """Defining property of ILU(0): (LU)_ij = A_ij on every stored block."""
    pat = _mesh_pattern(kind, 2, device, perturb=0.1)
    A, vals = _random_matrix(pat, seed=1)
    ilu = BlockILU0(pat, component_threads=component_threads).factorize(A)
    L, U = _factors(pat, ilu.LU.numpy())
    LU = L @ U
    offs, cols = pat.offsets.numpy(), pat.columns.numpy()
    for i in range(pat.n_rows):
        for p in range(offs[i], offs[i + 1]):
            j = cols[p]
            np.testing.assert_allclose(LU[6 * i:6 * i + 6, 6 * j:6 * j + 6], vals[p], atol=1e-12)
    diag = pat.diagonal_blocks().numpy()
    for i in range(pat.n_rows):
        np.testing.assert_allclose(ilu.Dinv.numpy()[i] @ ilu.LU.numpy()[diag[i]], np.eye(6), atol=1e-12)
    # and the triangular solves invert the product L U
    b = np.random.default_rng(2).normal(size=(pat.n_rows, 6))
    np.testing.assert_allclose(_apply(ilu, b, device).ravel(), np.linalg.solve(LU, b.ravel()), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("component_threads", [False, True], ids=["row-threads", "component-threads"])
def test_ilu0_is_exact_on_block_tridiagonal(component_threads, device):
    pat = _tridiagonal_pattern(12, device)
    A, vals = _random_matrix(pat, seed=3, dominance=2.0)
    ilu = BlockILU0(pat, component_threads=component_threads).factorize(A)
    x = np.random.default_rng(4).normal(size=(12, 6))
    b = (_dense(pat, vals) @ x.ravel()).reshape(12, 6)
    np.testing.assert_allclose(_apply(ilu, b, device), x, rtol=1e-11, atol=1e-11)


def test_thread_layouts_agree(device):
    """Six threads per row (GPU default) and one (CPU default) give the same solves to round-off."""
    pat = _mesh_pattern("mixed", 3, device, perturb=0.1)
    A, _ = _random_matrix(pat, seed=11)
    b = np.random.default_rng(12).normal(size=(pat.n_rows, 6))
    rows = _apply(BlockILU0(pat, component_threads=False).factorize(A), b, device)
    comps = _apply(BlockILU0(pat, component_threads=True).factorize(A), b, device)
    np.testing.assert_allclose(comps, rows, rtol=1e-13, atol=1e-14 * np.abs(rows).max())


def test_iterative_ilu_converges_to_exact(cpu_device):
    pat = _mesh_pattern("hex", 2, cpu_device, perturb=0.1)
    A, _ = _random_matrix(pat, seed=5)
    exact = BlockILU0(pat).factorize(A)
    levels = exact.schedule.n_lower
    errs = []
    for sweeps in (1, 2, 4, 2 * levels):
        it = BlockILU0(pat, "iterative", "levels", sweeps=sweeps).factorize(A)
        errs.append(np.abs(it.LU.numpy() - exact.LU.numpy()).max())
    assert errs[0] > errs[1] > errs[2]
    assert errs[-1] < 1e-12  # exact after a finite number of sweeps (here < 2x the levels)


def test_jacobi_trisolve_converges_to_exact(cpu_device):
    pat = _mesh_pattern("tet", 2, cpu_device, perturb=0.1)
    A, _ = _random_matrix(pat, seed=6)
    exact = BlockILU0(pat).factorize(A)
    b = np.random.default_rng(7).normal(size=(pat.n_rows, 6))
    x_exact = _apply(exact, b, cpu_device)
    errs = []
    for sweeps in (1, 3, max(exact.schedule.n_lower, exact.schedule.n_upper)):
        jac = BlockILU0(pat, "levels", "jacobi", trisolve_sweeps=sweeps).factorize(A)
        errs.append(np.abs(_apply(jac, b, cpu_device) - x_exact).max())
    assert errs[0] > errs[1] and errs[-1] < 1e-12


def test_operator_interface(cpu_device):
    pat = _mesh_pattern("prism", 2, cpu_device)
    A, _ = _random_matrix(pat, seed=8)
    ilu = BlockILU0(pat).factorize(A)
    rng = np.random.default_rng(9)
    x, y = rng.normal(size=(pat.n_rows, 6)), rng.normal(size=(pat.n_rows, 6))
    z = wp.zeros(pat.n_rows, dtype=vec6d, device=cpu_device)
    op = ilu.as_operator()
    assert op.shape == (6 * pat.n_rows, 6 * pat.n_rows)
    op.matvec(wp.array(x, dtype=vec6d, device=cpu_device), wp.array(y, dtype=vec6d, device=cpu_device), z, 2.0, -0.5)
    np.testing.assert_allclose(z.numpy(), 2.0 * _apply(ilu, x, cpu_device) - 0.5 * y, rtol=1e-12)
    # beta = 0 must not read y (Krylov solvers pass uninitialized buffers; 0 * nan = nan)
    y_nan = wp.array(np.full((pat.n_rows, 6), np.nan), dtype=vec6d, device=cpu_device)
    op.matvec(wp.array(x, dtype=vec6d, device=cpu_device), y_nan, y_nan, 1.0, 0.0)
    np.testing.assert_allclose(y_nan.numpy(), _apply(ilu, x, cpu_device), rtol=1e-12)


def test_options_validation(cpu_device):
    pat = _tridiagonal_pattern(3, cpu_device)
    with pytest.raises(ValueError):
        BlockILU0(pat, factorization="ilut")
    with pytest.raises(ValueError):
        BlockILU0(pat, trisolve="gs")
    with pytest.raises(ValueError):
        BlockILU0(pat, sweeps=0)
    with pytest.raises(ValueError):
        Preconditioner("amg", pat)
    with pytest.raises(ValueError):
        PTCSettings(preconditioner="amg")
    no_diag = _pattern_from_csr([0, 1, 2], [1, 0], cpu_device)
    with pytest.raises(ValueError, match="diagonal"):
        BlockILU0(no_diag)


def _euler_system(device, cfl):
    """Pseudo-time Euler Jacobian of a smooth flow on a distorted mixed mesh."""
    m = box_mesh("mixed", 5, perturb=0.15, seed=2)
    fs = FreeStream(mach=0.6, alpha=4.0)
    disc = EulerDiscretization(m, fs, {mk.name: "farfield" for mk in m.markers}, device=device)
    x = m.coords
    U = primitive_to_conservative(1 + 0.1 * np.sin(2 * x[:, 0]), np.stack(
        [0.6 + 0.1 * x[:, 1], 0.05 * np.cos(x[:, 2]), 0.04 + 0 * x[:, 0]], 1), (1 + 0.1 * x[:, 2]) / 1.4, 0 * x[:, 0])
    U = wp.array(U, dtype=vec6d, device=device)
    co = disc.coefficients(U)
    A = disc.jacobian(U, co)
    wp.launch(_add_pseudo_time_kernel, dim=m.n_nodes, inputs=[disc.pattern.diagonal_blocks(), disc.volumes,
              disc.nodal_time_scale(co), wp.float64(1.0 / cfl)], outputs=[A.values], device=device)
    return disc, A


@pytest.mark.parametrize("cfl", [100.0, 1.0e4])
def test_gmres_iterations_against_block_jacobi(cfl, cpu_device):
    disc, A = _euler_system(cpu_device, cfl)
    b = wp.array(np.random.default_rng(0).normal(size=(disc.mesh.n_nodes, 6)), dtype=vec6d, device=cpu_device)
    its = {}
    for kind in ("block_jacobi_direct", "ilu0_iterative", "ilu0"):
        M = Preconditioner(kind, disc.pattern).update(A)
        res = fgmres(A, b, wp.zeros_like(b), M=M, tol=1e-8, restart=60, maxiter=600)
        assert res.converged
        its[kind] = res.iterations
    assert its["ilu0"] < its["ilu0_iterative"] < its["block_jacobi_direct"]
    assert its["ilu0"] <= 0.5 * its["block_jacobi_direct"]
