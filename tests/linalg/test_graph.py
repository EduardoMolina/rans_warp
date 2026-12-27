"""Tests of graph replay (GraphRunner) and of the captured ILU(0) and ILUB preconditioners.

Warp 1.19 captures on the CPU device too, so the replay logic is tested on a
CPU-only machine; with ``RANS_WARP_TEST_DEVICE=cuda:0`` (or the ``device``
fixture) the same tests run CUDA graphs.
"""

import gc
import weakref

import numpy as np
import pytest
import warp as wp

from rans_warp.linalg.graph import GraphRunner, capture_default
from rans_warp.linalg.krylov import fgmres
from rans_warp.linalg.precond import BlockILU0, BlockILUK, BlockILUSmoother
from rans_warp.mesh.connectivity import build_sparsity
from rans_warp.mesh.generators import box_mesh
from rans_warp.types import mat66d, vec6d


@wp.kernel
def _add_kernel(a: wp.array(dtype=wp.float64), s: wp.float64):
    a[wp.tid()] += s


def _random_matrix(pattern, seed=0, dominance=8.0):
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


def _vec(n, device, seed):
    return wp.array(np.random.default_rng(seed).normal(size=(n, 6)), dtype=vec6d, device=device)


def _pattern(kind, device):
    return build_sparsity(box_mesh(kind, 3, perturb=0.1, seed=4).to_device(device))


# ----------------------------------------------------------------------------
def test_runner_runs_eagerly_then_replays(cpu_device):
    a = wp.zeros(3, dtype=wp.float64, device=cpu_device)
    calls = []

    def body():
        calls.append(1)
        wp.launch(_add_kernel, dim=3, inputs=[a, wp.float64(1.0)], device=cpu_device)

    g = GraphRunner(cpu_device, body, enabled=True)
    for _ in range(4):
        g(("k",))
    # eager, capture (+ launch), launch, launch: the body ran in Python twice only
    assert len(calls) == 2 and g.captures == 1
    np.testing.assert_allclose(a.numpy(), 4.0)
    g(("other",))  # new key: eager again, then a new capture
    g(("other",))
    assert len(calls) == 4 and g.captures == 2
    np.testing.assert_allclose(a.numpy(), 6.0)


def test_runner_disabled_and_fallback(cpu_device, monkeypatch):
    a = wp.zeros(1, dtype=wp.float64, device=cpu_device)
    g = GraphRunner(cpu_device, lambda: wp.launch(_add_kernel, dim=1, inputs=[a, wp.float64(1.0)],
                                                  device=cpu_device), enabled=False)
    g()
    g()
    assert g.captures == 0 and a.numpy()[0] == 2.0

    class Broken:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            raise RuntimeError("no capture here")

        def __exit__(self, *exc):
            return False

    g = GraphRunner(cpu_device, lambda: wp.launch(_add_kernel, dim=1, inputs=[a, wp.float64(1.0)],
                                                  device=cpu_device), enabled=True)
    monkeypatch.setattr(wp, "ScopedCapture", Broken)
    g()
    with pytest.warns(RuntimeWarning, match="graph capture failed"):
        g()
    g()
    assert not g.enabled and a.numpy()[0] == 5.0


def test_capture_default(monkeypatch):
    monkeypatch.delenv("RANS_WARP_CAPTURE", raising=False)
    assert capture_default("cpu") is False
    monkeypatch.setenv("RANS_WARP_CAPTURE", "1")
    assert capture_default("cpu") is True
    monkeypatch.setenv("RANS_WARP_CAPTURE", "0")
    for d in wp.get_cuda_devices():
        assert capture_default(d) is False


@pytest.mark.parametrize("kind,factorization,trisolve,sweeps,threads", [
    ("mixed", "levels", "levels", 3, False),
    ("mixed", "levels", "levels", 3, True),
    ("hex", "iterative", "jacobi", 3, None),   # odd sweeps: the result is copied back to the fixed buffer
    ("tet", "iterative", "jacobi", 2, None),
])
def test_captured_ilu_matches_eager(kind, factorization, trisolve, sweeps, threads, device):
    pat = _pattern(kind, device)
    eager = BlockILU0(pat, factorization, trisolve, sweeps=sweeps, capture=False, component_threads=threads)
    graph = BlockILU0(pat, factorization, trisolve, sweeps=sweeps, capture=True, component_threads=threads)
    for seed in range(3):  # new matrix values each time: the replayed graphs must see them
        A, _ = _random_matrix(pat, seed=seed)
        eager.factorize(A)
        graph.factorize(A)
        np.testing.assert_array_equal(graph.LU.numpy(), eager.LU.numpy())
        for k in range(3):
            b = _vec(pat.n_rows, device, 10 * seed + k)
            xe, xg = wp.zeros_like(b), wp.zeros_like(b)
            eager.apply(b, xe)
            graph.apply(b, xg)
            np.testing.assert_array_equal(xg.numpy(), xe.numpy())
    assert graph.capture and graph._solve_graph.captures == 1


def test_captured_ilu_follows_the_matrix_buffer(cpu_device):
    """The iterative factorization reads the matrix inside the graph: a new matrix buffer captures again."""
    pat = _pattern("prism", cpu_device)
    graph = BlockILU0(pat, "iterative", "jacobi", capture=True)
    eager = BlockILU0(pat, "iterative", "jacobi", capture=False)
    A, _ = _random_matrix(pat, seed=1)
    B, _ = _random_matrix(pat, seed=2)
    for M in (A, A, A, B, B, A):
        graph.factorize(M)
        eager.factorize(M)
        np.testing.assert_array_equal(graph.LU.numpy(), eager.LU.numpy())


@pytest.mark.parametrize("threads", [False, True], ids=["row-threads", "component-threads"])
@pytest.mark.parametrize("tol,divergence", [(0.0, 1.0e6), (1.0e-2, 1.0e6)])
def test_captured_ilub_matches_eager(tol, divergence, threads, device):
    pat = _pattern("mixed", device)
    A, _ = _random_matrix(pat, seed=3, dominance=20.0)
    P, _ = _random_matrix(pat, seed=3, dominance=22.0)
    opts = dict(sweeps=8, relaxation=0.7, tol=tol, divergence=divergence, component_threads=threads)
    eager = BlockILUSmoother(pat, capture=False, **opts)
    graph = BlockILUSmoother(pat, capture=True, **opts)
    eager.factorize(A, P)
    graph.factorize(A, P)
    for k in range(4):
        b = _vec(pat.n_rows, device, k)
        xe, xg = wp.zeros_like(b), wp.zeros_like(b)
        eager.apply(b, xe)
        graph.apply(b, xg)
        np.testing.assert_array_equal(xg.numpy(), xe.numpy())
        assert graph.last_iterations == eager.last_iterations
    if tol > 0.0:
        assert eager.last_iterations < 8  # the early stop happened inside the graph too
    assert graph._graph.captures == 1
    # a GMRES solve with the captured operator gives the eager result
    b = _vec(pat.n_rows, device, 9)
    xe, xg = wp.zeros_like(b), wp.zeros_like(b)
    re = fgmres(A, b, xe, M=eager.as_operator(), tol=1e-10, restart=40, maxiter=40)
    rg = fgmres(A, b, xg, M=graph.as_operator(), tol=1e-10, restart=40, maxiter=40)
    assert re.converged and rg.iterations == re.iterations
    np.testing.assert_allclose(xg.numpy(), xe.numpy(), rtol=1e-12, atol=1e-14)


def test_captured_ilub_divergence_stop(cpu_device):
    """The divergence test in the graph returns the last iterate before it, as the eager path does."""
    pat = _pattern("hex", cpu_device)
    A, vals = _random_matrix(pat, seed=5, dominance=3.0)
    P = pat.make_matrix(mat66d)
    diag = pat.diagonal_blocks().numpy()
    Pvals = np.zeros_like(vals)
    Pvals[diag] = 0.05 * np.eye(6)  # far too small: the iteration blows up
    P.values.assign(wp.array(Pvals, dtype=mat66d, device=cpu_device))
    out = {}
    for capture in (False, True):
        s = BlockILUSmoother(pat, sweeps=30, relaxation=1.0, divergence=1e3, capture=capture).factorize(A, P)
        for _ in range(3):
            x = wp.zeros(pat.n_rows, dtype=vec6d, device=cpu_device)
            s.apply(_vec(pat.n_rows, cpu_device, 6), x)
        out[capture] = (x.numpy(), s.last_iterations, s.diverged)
    assert out[True][1] == out[False][1] < 30 and out[True][2] == out[False][2] == 3
    assert np.all(np.isfinite(out[True][0]))
    np.testing.assert_array_equal(out[True][0], out[False][0])


def test_captured_ilub_follows_the_system_matrix(cpu_device):
    pat = _pattern("tet", cpu_device)
    A, _ = _random_matrix(pat, seed=7)
    B, _ = _random_matrix(pat, seed=8)
    graph = BlockILUSmoother(pat, sweeps=4, capture=True)
    eager = BlockILUSmoother(pat, sweeps=4, capture=False)
    b = _vec(pat.n_rows, cpu_device, 1)
    for M in (A, A, A, B, B, B):
        graph.factorize(M)
        eager.factorize(M)
        xe, xg = wp.zeros_like(b), wp.zeros_like(b)
        eager.apply(b, xe)
        graph.apply(b, xg)
        np.testing.assert_array_equal(xg.numpy(), xe.numpy())
    assert graph._graph.captures == 2


@pytest.mark.parametrize("make", [lambda p: BlockILU0(p), lambda p: BlockILUK(p, 1), lambda p: BlockILUSmoother(p)],
                         ids=["ilu0", "iluk", "ilub"])
def test_preconditioners_are_freed_without_the_garbage_collector(cpu_device, make):
    """No reference cycle through the graph runners: Newton's method builds a preconditioner per step."""
    m = box_mesh("tet", (2, 2, 2)).to_device(cpu_device)
    pattern = build_sparsity(m)
    A, _ = _random_matrix(pattern)
    x, b = _vec(m.n_nodes, cpu_device, 1), _vec(m.n_nodes, cpu_device, 2)
    gc.collect()
    gc.disable()
    try:
        M = make(pattern)
        M.factorize(A)
        (M.apply if isinstance(M, BlockILUSmoother) else M.solve)(b, x)
        ref = weakref.ref(M)
        del M
        assert ref() is None
    finally:
        gc.enable()
