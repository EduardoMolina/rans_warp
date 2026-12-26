"""Incomplete factors stored in single precision (``ilu_precision = "single"``).

* only the stored numbers are rounded: the factorization is the block ILU(0) in
  double precision with rounded storage, and the triangular solves with the
  stored factors are exact to double-precision round-off;
* matrices built in that storage (pseudo-time term, residual smoothing, added
  matrices, scaling of the turbulence unknown) are the double-precision ones up
  to rounding, serial and partitioned;
* linear and nonlinear solves reach the same tolerances and the same solution in
  as many iterations, with every kind that has such factors.
"""

import dataclasses

import numpy as np
import pytest
import warp as wp

from rans_warp.discretization.distributed import DistributedDiscretization, rans_factory
from rans_warp.discretization.euler import EulerSettings
from rans_warp.discretization.rans import RANSDiscretization
from rans_warp.discretization.smoothing import ResidualSmoothing
from rans_warp.linalg.distributed import AdditiveSchwarz
from rans_warp.linalg.precond import ILU_KINDS, KINDS, BlockILU0, BlockILUK, BlockILUSmoother, Preconditioner
from rans_warp.mesh.connectivity import build_sparsity
from rans_warp.mesh.generators import box_mesh, flat_plate_mesh
from rans_warp.mesh.ordering import rcm_order, renumber_nodes
from rans_warp.mesh.partition import partition_mesh
from rans_warp.physics.gas import FreeStream
from rans_warp.physics.viscous import ViscousGas
from rans_warp.solver.backend import make_backend
from rans_warp.solver.frequency import FrequencySolver
from rans_warp.solver.linearized import LinearizedSettings, LinearizedSolver
from rans_warp.solver.ptc import PTCSettings, _add_pseudo_time_matrix, _Scaling, solve_ptc
from rans_warp.types import mat66d, mat66f, vec6d

EPS = float(np.finfo(np.float32).eps)
SCALE = 1000.0


# ----------------------------------------------------------------------------
# Factors and triangular solves
# ----------------------------------------------------------------------------
def _random_system(device, seed=0):
    """A random block matrix on the pattern of a small mesh, and a right-hand side."""
    pattern = build_sparsity(box_mesh("tet", 3, perturb=0.2).to_device(device))
    rng = np.random.default_rng(seed)
    vals = rng.uniform(-1, 1, (pattern.nnz, 6, 6))
    vals[pattern.diagonal_blocks().numpy()] += 8.0 * np.eye(6)
    A = pattern.make_matrix(mat66d)
    A.values.assign(vals)
    return pattern, A, vals, rng.normal(size=(pattern.n_rows, 6))


def _reference(pattern, vals):
    """Sequential block ILU(0), computed in double and stored in single precision: factors and inverse diagonal blocks."""
    offs, cols, diag = (a.numpy() for a in (pattern.offsets, pattern.columns, pattern.diagonal_blocks()))
    LU, Dinv = vals.astype(np.float32), np.zeros((pattern.n_rows, 6, 6), np.float32)
    up = lambda B: B.astype(np.float64)  # noqa: E731
    for i in range(pattern.n_rows):
        row = {cols[p]: p for p in range(offs[i], offs[i + 1])}
        for p in range(offs[i], diag[i]):
            k = cols[p]
            L = up(LU[p]) @ up(Dinv[k])
            LU[p] = L
            for q in range(diag[k] + 1, offs[k + 1]):
                if cols[q] in row:
                    LU[row[cols[q]]] = up(LU[row[cols[q]]]) - L @ up(LU[q])
        Dinv[i] = np.linalg.inv(up(LU[diag[i]]))
    for i in range(pattern.n_rows):
        for p in range(diag[i] + 1, offs[i + 1]):
            LU[p] = up(Dinv[i]) @ up(LU[p])
    return LU, Dinv


def _solve_with(pattern, LU, Dinv, b):
    """Triangular solves with stored factors in double precision (dense)."""
    n = pattern.n_rows
    offs, cols = pattern.offsets.numpy(), pattern.columns.numpy()
    L, U, D = np.eye(6 * n), np.eye(6 * n), np.zeros((6 * n, 6 * n))
    for i in range(n):
        D[6 * i:6 * i + 6, 6 * i:6 * i + 6] = Dinv[i]
        for p in range(offs[i], offs[i + 1]):
            if cols[p] != i:
                (L if cols[p] < i else U)[6 * i:6 * i + 6, 6 * cols[p]:6 * cols[p] + 6] = LU[p]
    return np.linalg.solve(U, D @ np.linalg.solve(L, b.ravel())).reshape(n, 6)


@pytest.mark.parametrize("threads", [False, True])
def test_only_the_storage_is_single(device, threads):
    pattern, A, vals, b = _random_system(device)
    ilu = BlockILU0(pattern, component_threads=threads, precision="single")
    assert ilu.LU.dtype is mat66f and ilu.Dinv.dtype is mat66f
    x, wb = (wp.array(a, dtype=vec6d, device=device) for a in (np.zeros_like(b), b))
    for _ in range(3):  # on a GPU: direct, captured, replayed
        ilu.factorize(A).apply(wb, x)
    LU, Dinv = _reference(pattern, vals)
    # the same numbers, except where a last digit in double precision changes the rounding
    np.testing.assert_allclose(ilu.LU.numpy(), LU, rtol=0, atol=2 * EPS * np.abs(LU).max())
    np.testing.assert_allclose(ilu.Dinv.numpy(), Dinv, rtol=0, atol=2 * EPS * np.abs(Dinv).max())
    assert np.mean(ilu.LU.numpy() == LU) > 0.99
    want = _solve_with(pattern, ilu.LU.numpy().astype(float), ilu.Dinv.numpy().astype(float), b)
    np.testing.assert_allclose(x.numpy(), want, rtol=0, atol=1e-14 * np.abs(want).max())
    # and not the solution with the factors in double precision
    y = wp.zeros_like(x)
    BlockILU0(pattern, component_threads=threads).factorize(A).apply(wb, y)
    assert 1e-3 * EPS < np.abs(y.numpy() - x.numpy()).max() / np.abs(want).max() < 100 * EPS


def test_capture_and_component_threads(device):
    pattern, A, _, b = _random_system(device, seed=2)
    wb, got = wp.array(b, dtype=vec6d, device=device), []
    for make in (BlockILU0, BlockILUK, lambda p, **k: BlockILU0(p, "iterative", "jacobi", **k),
                 lambda p, **k: BlockILUSmoother(p, sweeps=3, **k)):
        for options in ({}, {"capture": True}, {"component_threads": True}):
            pre, x = make(pattern, precision="single", **options), wp.zeros_like(wb)
            for _ in range(3):
                pre.factorize(A).apply(wb, x)
            got.append(x.numpy())
        # six threads per row sum in another order
        np.testing.assert_array_equal(got[-2], got[-3])
        np.testing.assert_allclose(got[-1], got[-3], rtol=0, atol=1e-14 * np.abs(got[-3]).max())


# ----------------------------------------------------------------------------
# Solver
# ----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def mesh():
    m = flat_plate_mesh("hex", (3, 8, 10), length=2.0, upstream=0.33, height=1.0, beta_x=2.0, first_spacing=1e-4)
    return renumber_nodes(m, rcm_order(m))


def _rans(mesh, device, parts=1, variables="primitive"):
    kw = dict(freestream=FreeStream(mach=0.2), gas=ViscousGas(reynolds=1e5, reference_temperature=300.0),
              bcs={"outflow": "pressure_outlet", "top": "pressure_outlet"},
              settings=EulerSettings(shock_capturing=False, variables=variables, viscous_strong_residual=False))
    if parts == 1:
        return RANSDiscretization(mesh, kw["freestream"], kw["gas"], None, kw["bcs"], kw["settings"], device=device)
    return DistributedDiscretization(partition_mesh(mesh, parts, overlap=2), rans_factory(mesh, device, **kw), [device])


SETTINGS = PTCSettings(rel_tol=1e-9, max_iterations=60, controller="ahrabi", cfl_initial=30.0, cfl_beta=2.0, cfl_cap=1000.0,
                       linear_tol=1e-3, linear_restart=60, linear_maxiter=120, turbulence_scale=SCALE, ilub_sweeps=5)


@pytest.fixture(scope="module")
def developed(mesh, cpu_device):
    """A state away from the free stream."""
    disc = _rans(mesh, cpu_device)
    return solve_ptc(disc, disc.freestream_state(), dataclasses.replace(SETTINGS, rel_tol=1e-3)).U.numpy()


@pytest.mark.parametrize("term", ["matrix", "mask", "plain"])
@pytest.mark.parametrize("kind,parts", [(k, p) for k in ("ilu0", "iluk", "ilub") for p in (1, 3)])
def test_matrices_built_in_the_factors(mesh, developed, cpu_device, kind, parts, term):
    disc = _rans(mesh, cpu_device, parts)
    U = wp.array(developed, dtype=vec6d, device=cpu_device) if parts == 1 else disc.from_global(developed)
    bk, coeffs = make_backend(disc, U), disc.coefficients(U)
    J, dts = disc.jacobian(U, coeffs), disc.nodal_time_scale(coeffs)
    mask = None if term == "plain" else bk.ones_mask()
    Tm = disc.time_matrix(U) if term == "matrix" else None
    values = []
    for precision in ("double", "single"):
        if parts == 1:
            pre = Preconditioner(kind, disc.pattern, ilu_precision=precision)
        else:
            pre = AdditiveSchwarz(kind, disc.patterns, disc.layout, overlap=1, ilu_precision=precision)
        S = pre.stage(J)
        _add_pseudo_time_matrix(bk, S.diag, dts, 50.0, mask, Tm, S, S.n_rows)
        if parts == 1:
            ResidualSmoothing(disc, 0.5).add_matrix(S, coeffs.dt, 50.0, mask, Tm)
        if parts == 1:
            S.add(J, 0.25)
        else:
            for M, B in zip(S.mats, J.mats):
                M.add(B, 0.25)
        _Scaling(SCALE, bk, U).matrix(S)
        blocks = [S.values] if parts == 1 else [M.values for M in S.mats]
        assert all(v.dtype is (mat66f if precision == "single" else mat66d) for v in blocks)
        values.append(np.concatenate([v.numpy() for v in blocks]).astype(float))
    double, single = values
    assert np.any(single != double)
    # entry by entry: the few roundings are relative to the largest term of a sum
    size = np.abs(double).max(axis=0)
    assert np.all(np.abs(single - double) <= 20 * EPS * np.maximum(np.abs(double), 1e-3 * size))


# the inexact kind does not work at the high CFL numbers of the others: a few steps with accurate linear solves
FEW_STEPS = dict(cfl_initial=1.0, cfl_max=1.0, cfl_cap=0.5, max_iterations=4, linear_tol=1e-9, ilu_sweeps=5,
                 ilu_trisolve_sweeps=5)


@pytest.mark.parametrize("kind,parts", [(k, 1) for k in ILU_KINDS] + [("ilu0", 3), ("ilu0_iterative", 3)])
def test_same_convergence(mesh, cpu_device, kind, parts):
    disc = _rans(mesh, cpu_device, parts)
    inexact, runs = kind == "ilu0_iterative", []
    for precision in ("double", "single"):
        st = dataclasses.replace(SETTINGS, preconditioner=kind, ilu_precision=precision, **(FEW_STEPS if inexact else {}))
        runs.append(solve_ptc(disc, disc.freestream_state(), st))
    double, single = runs
    vectors = [sum(h.linear.iterations for h in r.history) for r in runs]
    print(kind, parts, "steps", [len(r.history) for r in runs], "vectors", vectors, "drop",
          [r.history[-1].residual / r.initial_residual for r in runs])
    assert all(all(h.linear.converged for h in r.history) if inexact else r.converged for r in runs)
    assert len(single.history) == len(double.history)
    assert abs(vectors[1] - vectors[0]) <= 0.03 * vectors[0]
    assert single.history[-1].residual == pytest.approx(double.history[-1].residual, rel=0.05)
    U, V = double.U.numpy(), single.U.numpy()
    assert np.any(U != V)
    assert np.all(np.abs(V - U).max(axis=0) < 1e-7 * np.abs(U).max(axis=0))


@pytest.mark.parametrize("parts", [1, 3])
@pytest.mark.parametrize("kind", ["ilu0", "iluk", "ilub"])
def test_linearized_solves(mesh, developed, cpu_device, kind, parts):
    """Solves without time term (adjoint) and in the frequency domain, to a tolerance far below single precision."""
    disc = _rans(mesh, cpu_device, parts)
    U = wp.array(developed, dtype=vec6d, device=cpu_device) if parts == 1 else disc.from_global(developed)
    vec = (lambda a: wp.array(a, dtype=vec6d, device=cpu_device)) if parts == 1 else disc.from_global
    b = np.random.default_rng(1).normal(size=developed.shape)
    found = []
    for precision in ("double", "single"):
        st = LinearizedSettings(linear_tol=1e-11, linear_restart=200, linear_maxiter=400, turbulence_scale=SCALE,
                                preconditioner=kind, ilu_precision=precision, ilub_sweeps=1)
        steady, unsteady = LinearizedSolver(disc, U, st), FrequencySolver(disc, U, st)
        runs = [steady.solve(vec(b)), steady.solve_transpose(vec(b)), unsteady.solve(0.2j, b + 0.5j * b[::-1])]
        assert all(r.converged for _, r in runs)
        found.append([(x if isinstance(x, np.ndarray) else x.numpy(), r.iterations) for x, r in runs])
    for (x, nx), (y, ny) in zip(*found):
        assert abs(ny - nx) <= 2 + 0.02 * nx
        assert np.all(np.abs(y - x).max(axis=0) < 1e-6 * np.abs(x).max(axis=0))


# ----------------------------------------------------------------------------
# Options
# ----------------------------------------------------------------------------
def test_options_are_checked(cpu_device):
    pattern = build_sparsity(box_mesh("tet", 2).to_device(cpu_device))
    with pytest.raises(ValueError, match="precision"):
        BlockILU0(pattern, precision="half")
    for kind in KINDS:
        for settings in (PTCSettings, LinearizedSettings):
            assert settings(preconditioner=kind).ilu_precision == "double"
            with pytest.raises(ValueError, match="ilu_precision"):
                settings(preconditioner=kind, ilu_precision="float32")
            if kind in ILU_KINDS:
                assert settings(preconditioner=kind, ilu_precision="single").ilu_precision == "single"
            else:  # it would save nothing: say so
                with pytest.raises(ValueError, match="ilu_precision"):
                    settings(preconditioner=kind, ilu_precision="single")
        if kind not in ILU_KINDS:
            with pytest.raises(ValueError, match="ilu_precision"):
                Preconditioner(kind, pattern, ilu_precision="single")
