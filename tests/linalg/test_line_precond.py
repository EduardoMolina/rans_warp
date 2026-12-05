"""Tests of the line-implicit preconditioner (milestone M4)."""

import numpy as np
import pytest
import warp as wp

from rans_warp.discretization.euler import EulerDiscretization
from rans_warp.linalg.krylov import fgmres
from rans_warp.linalg.precond import LinePreconditioner, Preconditioner
from rans_warp.mesh.connectivity import build_sparsity
from rans_warp.mesh.generators import box_mesh, cluster_toward_wall
from rans_warp.mesh.lines import LineSet, build_lines
from rans_warp.physics.gas import FreeStream
from rans_warp.solver.ptc import PTCSettings, _add_pseudo_time_kernel, solve_ptc
from rans_warp.types import vec6d

from test_ilu import _dense, _pattern_from_csr, _random_matrix


def _chains_pattern(n_chains, length, device):
    """Block-diagonal pattern of independent tridiagonal chains."""
    offsets, columns = [0], []
    for c in range(n_chains):
        for s in range(length):
            i = c * length + s
            columns += [c * length + t for t in (s - 1, s, s + 1) if 0 <= t < length]
            offsets.append(len(columns))
    return _pattern_from_csr(offsets, columns, device)


def _apply(pc, b, device):
    x = wp.zeros(len(b), dtype=vec6d, device=device)
    pc.apply(wp.array(b, dtype=vec6d, device=device), x)
    return x.numpy()


def test_line_solve_is_exact_on_chains(device):
    """Lines that cover tridiagonal chains invert the matrix exactly, in any node order along the line."""
    n_chains, length = 3, 9
    pat = _chains_pattern(n_chains, length, device)
    A, vals = _random_matrix(pat, seed=11, dominance=2.0)
    # chain 1 traversed backwards: the line order need not be the node order
    lines = [list(range(c * length, (c + 1) * length)) for c in range(n_chains)]
    lines[1] = lines[1][::-1]
    pc = LinePreconditioner(pat, LineSet.from_lists(lines, n_chains * length)).factorize(A)
    x = np.random.default_rng(12).normal(size=(n_chains * length, 6))
    b = (_dense(pat, vals) @ x.ravel()).reshape(-1, 6)
    np.testing.assert_allclose(_apply(pc, b, device), x, rtol=1e-11, atol=1e-11)


def _line_tridiagonal(pat, vals, ls):
    """Dense T: the blocks of A that couple consecutive nodes of a line (and the diagonal)."""
    A = _dense(pat, vals)
    T = np.zeros_like(A)
    n = pat.n_rows
    for k in range(ls.n_lines):
        ln = ls.nodes[ls.offsets[k]:ls.offsets[k + 1]]
        for s, i in enumerate(ln):
            for j in [i] + ([ln[s - 1]] if s > 0 else []) + ([ln[s + 1]] if s < len(ln) - 1 else []):
                T[6 * i:6 * i + 6, 6 * j:6 * j + 6] = A[6 * i:6 * i + 6, 6 * j:6 * j + 6]
    assert T.shape == (6 * n, 6 * n)
    return A, T


@pytest.mark.parametrize("kind", ["hex", "prism", "mixed"])
def test_line_jacobi_inverts_the_line_tridiagonal_part(kind, cpu_device):
    m = cluster_toward_wall(box_mesh(kind, (2, 6, 2)), beta=2.5)
    pat = build_sparsity(m.to_device(cpu_device))
    ls = build_lines(m.coords, pat)
    assert ls.coverage() > 0.3
    A, vals = _random_matrix(pat, seed=13)
    Ad, T = _line_tridiagonal(pat, vals, ls)
    b = np.random.default_rng(14).normal(size=(pat.n_rows, 6))
    pc = LinePreconditioner(pat, ls).factorize(A)
    np.testing.assert_allclose(_apply(pc, b, cpu_device).ravel(), np.linalg.solve(T, b.ravel()), rtol=1e-10,
                               atol=1e-12)


def _gs_reference(Ad, T, ls, colors, b, sweeps):
    """Symmetric multicolor line Gauss-Seidel in dense NumPy."""
    x = np.zeros_like(b)
    blocks = [np.concatenate([np.arange(6 * i, 6 * i + 6) for i in ls.nodes[ls.offsets[k]:ls.offsets[k + 1]]])
              for k in range(ls.n_lines)]
    order = list(range(colors.max() + 1))
    for _ in range(sweeps):
        for c in order + order[::-1]:
            x_old = x.copy()  # lines of one color are independent
            for k in np.nonzero(colors == c)[0]:
                r = blocks[k]
                rhs = b[r] - (Ad[r] - T[r]) @ x_old
                x[r] = np.linalg.solve(T[np.ix_(r, r)], rhs)
    return x


@pytest.mark.parametrize("kind", ["hex", "tet"])
def test_line_gauss_seidel_matches_reference(kind, cpu_device):
    m = cluster_toward_wall(box_mesh(kind, (2, 6, 2)), beta=2.5)
    pat = build_sparsity(m.to_device(cpu_device))
    ls = build_lines(m.coords, pat)
    A, vals = _random_matrix(pat, seed=17)
    Ad, T = _line_tridiagonal(pat, vals, ls)
    b = np.random.default_rng(18).normal(size=(pat.n_rows, 6))
    for sweeps in (1, 2):
        pc = LinePreconditioner(pat, ls, "gs", sweeps=sweeps).factorize(A)
        ref = _gs_reference(Ad, T, ls, pc.colors, b.ravel(), sweeps)
        np.testing.assert_allclose(_apply(pc, b, cpu_device).ravel(), ref, rtol=1e-9, atol=1e-12)
    # coupled lines have different colors
    line_of = ls.line_of()
    offs, cols = pat.offsets.numpy(), pat.columns.numpy()
    for i in range(pat.n_rows):
        for j in cols[offs[i]:offs[i + 1]]:
            if line_of[i] != line_of[j]:
                assert pc.colors[line_of[i]] != pc.colors[line_of[j]]
    assert pc.n_colors >= 2


def test_line_operator_and_validation(cpu_device):
    pat = _chains_pattern(2, 4, cpu_device)
    A, _ = _random_matrix(pat, seed=15)
    ls = LineSet.from_lists([[0, 1, 2, 3], [4, 5, 6, 7]], 8)
    pc = LinePreconditioner(pat, ls).factorize(A)
    op = pc.as_operator()
    x = np.random.default_rng(16).normal(size=(8, 6))
    y = wp.array(np.full((8, 6), np.nan), dtype=vec6d, device=cpu_device)
    op.matvec(wp.array(x, dtype=vec6d, device=cpu_device), y, y, 2.0, 0.0)
    np.testing.assert_allclose(y.numpy(), 2.0 * _apply(pc, x, cpu_device), rtol=1e-12)
    with pytest.raises(ValueError, match="coupled"):
        LinePreconditioner(pat, LineSet.from_lists([[0, 4]], 8))  # nodes 0 and 4 are not coupled
    with pytest.raises(ValueError, match="exactly once"):
        LinePreconditioner(pat, LineSet(np.array([0, 2]), np.array([0, 1])))
    with pytest.raises(ValueError):
        LinePreconditioner(pat, ls, "gs", sweeps=0)
    with pytest.raises(ValueError):
        LinePreconditioner(pat, ls, "sor")
    with pytest.raises(ValueError, match="coordinates"):
        Preconditioner("line", pat)


def _stretched_euler_system(device, cfl, beta=3.0):
    """Pseudo-time Euler Jacobian on a wall-clustered mixed box (cells up to aspect ratio ~70)."""
    m = cluster_toward_wall(box_mesh("prism", (6, 10, 6)), beta=beta)
    disc = EulerDiscretization(m, FreeStream(mach=0.5, alpha=3.0),
                               {mk.name: ("slip_wall" if mk.name == "ymin" else "farfield") for mk in m.markers},
                               device=device)
    U = disc.freestream_state()
    co = disc.coefficients(U)
    A = disc.jacobian(U, co)
    wp.launch(_add_pseudo_time_kernel, dim=m.n_nodes, inputs=[disc.pattern.diagonal_blocks(), disc.volumes,
              disc.nodal_time_scale(co), wp.float64(1.0 / cfl)], outputs=[A.values], device=device)
    return disc, A


@pytest.mark.parametrize("cfl", [1.0e2, 1.0e4])
def test_line_preconditioners_on_stretched_cells(cfl, cpu_device):
    disc, A = _stretched_euler_system(cpu_device, cfl)
    b = wp.array(np.random.default_rng(0).normal(size=(disc.mesh.n_nodes, 6)), dtype=vec6d, device=cpu_device)
    its = {}
    for kind in ("block_jacobi_direct", "line", "line_gs", "ilu0"):
        M = Preconditioner(kind, disc.pattern, coords=disc.mesh.coords).update(A)
        res = fgmres(A, b, wp.zeros_like(b), M=M, tol=1e-8, restart=100, maxiter=1000)
        assert res.converged
        its[kind] = res.iterations
    assert its["line"] <= 0.7 * its["block_jacobi_direct"]
    assert its["line_gs"] <= 0.4 * its["line"]
    assert its["ilu0"] < its["line_gs"]  # ILU(0) remains the strongest on inviscid systems


@pytest.mark.parametrize("pc", ["line", "line_gs"])
def test_ptc_with_line_preconditioner(pc, cpu_device):
    m = cluster_toward_wall(box_mesh("hex", (4, 8, 4)), beta=2.5)
    disc = EulerDiscretization(m, FreeStream(mach=0.5, alpha=3.0),
                               {mk.name: ("slip_wall" if mk.name == "ymin" else "farfield") for mk in m.markers},
                               device=cpu_device)
    # start from a disturbed free stream
    U0 = disc.freestream_state().numpy()
    U0[:, 0] *= 1.0 + 0.05 * np.sin(3 * m.coords[:, 0])
    res = solve_ptc(disc, wp.array(U0, dtype=vec6d, device=cpu_device),
                    PTCSettings(preconditioner=pc, rel_tol=1e-8, max_iterations=60))
    assert res.converged
