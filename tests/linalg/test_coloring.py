"""Tests of the colored-cluster ordering for ILU(0) (``ilu0_colored``) and of launching graphs together."""

import threading
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sps
import warp as wp

from rans_warp.discretization.distributed import DistributedDiscretization
from rans_warp.discretization.euler import EulerDiscretization
from rans_warp.linalg import graph
from rans_warp.linalg.distributed import AdditiveSchwarz, DistributedLayout, DistributedMatrix, prefix_pattern
from rans_warp.linalg.precond import BlockILU0, Preconditioner, cluster_ordering, level_schedule
from rans_warp.linalg.precond.coloring import compact_clusters
from rans_warp.mesh.connectivity import SparsityPattern, build_sparsity
from rans_warp.mesh.generators import box_mesh
from rans_warp.mesh.ordering import node_graph, rcm_order, renumber_nodes
from rans_warp.mesh.partition import partition_mesh
from rans_warp.physics.gas import FreeStream
from rans_warp.solver.backend import make_backend
from rans_warp.solver.ptc import PTCSettings
from rans_warp.types import mat66d, vec6d


def _mesh(kind="mixed", n=(7, 6, 8)):
    mesh = box_mesh(kind, n)
    return renumber_nodes(mesh, rcm_order(mesh))


def _matrix(pattern, seed=0):
    """Random blocks with a dominant diagonal."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(pattern.nnz, 6, 6))
    v[pattern.diagonal_blocks().numpy()] += 60.0 * np.eye(6)
    A = pattern.make_matrix(mat66d)
    wp.copy(A.values, wp.array(v, dtype=mat66d, device=pattern.device), count=pattern.nnz)
    return A, v


@pytest.mark.parametrize("size", [1, 20, 128, 10**6])
@pytest.mark.parametrize("with_coords", [True, False])
def test_cluster_ordering(size, with_coords):
    mesh = _mesh()
    g = node_graph(mesh)
    o = cluster_ordering(g.indptr, g.indices, mesh.coords if with_coords else None, size)
    np.testing.assert_array_equal(np.sort(o.rows), np.arange(mesh.n_nodes))
    # the renumbered pattern and where its blocks were
    values = np.arange(1, g.nnz + 1)
    B = sps.csr_matrix((values, g.indices, g.indptr), shape=g.shape)[o.rows][:, o.rows]
    B.sort_indices()
    np.testing.assert_array_equal(o.offsets, B.indptr)
    np.testing.assert_array_equal(o.columns, B.indices)
    np.testing.assert_array_equal(values[o.blocks], B.data)
    assert o.n_clusters >= mesh.n_nodes / size and (size < 10**6 or o.n_colors == 1)
    with pytest.raises(ValueError):
        cluster_ordering(g.indptr, g.indices, None, 0)


def test_compact_clusters():
    x = np.random.default_rng(1).random((1000, 3)) * [100.0, 1.0, 0.001]  # a thin layer is not cut across
    c, n = compact_clusters(x, 20)
    counts = np.bincount(c)
    assert len(counts) == n and counts.max() <= 20 and counts.min() >= 10
    height = [np.ptp(x[c == k, 2]) for k in range(n)]
    assert min(height) > 0.5e-3
    with pytest.raises(ValueError):
        compact_clusters(x, 0)


@pytest.mark.parametrize("n", [0, 1, 33, 4097, 9001])
@pytest.mark.parametrize("size", [1, 32, 5000])
def test_compact_clusters_halve_one_by_one(n, size):
    """The pieces halved together are those of plain recursion, in the same order."""
    x = np.random.default_rng(n).random((n, 3)) * [3.0, 1.0, 0.01]
    expected, count, todo = np.empty(n, dtype=int), 0, [np.arange(n)] if n else []
    while todo:
        i = todo.pop()
        if len(i) <= size:
            expected[i] = count
            count += 1
            continue
        i = i[np.argsort(x[i, np.argmax(np.ptp(x[i], axis=0))])]
        todo += [i[len(i) // 2:], i[:len(i) // 2]]
    c, k = compact_clusters(x, size)
    assert k == count
    np.testing.assert_array_equal(c, expected)


def test_levels_do_not_grow_with_the_grid():
    levels = {}
    for m in (10, 20, 30):
        mesh = _mesh("hex", (m, m, m))
        g = node_graph(mesh)
        o = cluster_ordering(g.indptr, g.indices, mesh.coords)
        levels[m] = level_schedule(g.indptr, g.indices).n_lower, level_schedule(o.offsets, o.columns).n_lower
    small = cluster_ordering(g.indptr, g.indices, mesh.coords, 16)
    assert level_schedule(small.offsets, small.columns).n_lower < 0.6 * levels[30][1]
    assert levels[30][0] > 2.5 * levels[10][0]  # RCM
    assert levels[30][1] < 1.5 * levels[20][1] and levels[30][1] < levels[30][0]


@pytest.mark.parametrize("precision", ["double", "single"])
@pytest.mark.parametrize("leading", [False, True])
@pytest.mark.parametrize("capture", ["0", "1"])
def test_colored_is_ilu0_of_the_renumbered_matrix(device, precision, leading, capture, monkeypatch):
    monkeypatch.setenv("RANS_WARP_CAPTURE", capture)
    mesh = _mesh()
    full = build_sparsity(mesh.to_device(device))
    n = 300 if leading else mesh.n_nodes  # the leading nodes: a subdomain of additive Schwarz
    sub, source = prefix_pattern(full, n) if leading else (full, None)
    A, v = _matrix(full)
    pre = Preconditioner("ilu0_colored", sub, coords=mesh.coords[:n], ilu_precision=precision, source=source)
    b = np.random.default_rng(2).normal(size=(n, 6))
    shift = np.arange(1.0, n + 1)

    def apply(M):
        x = wp.zeros(n, dtype=vec6d, device=device)
        rhs = wp.array(b, dtype=vec6d, device=device)
        for _ in range(3):  # eager, captured, replayed
            M.matvec(rhs, x, x, 1.0, 0.0)
        return x.numpy()

    # by hand: renumber matrix and vectors, then plain ILU(0)
    o = cluster_ordering(sub.offsets.numpy(), sub.columns.numpy(), mesh.coords[:n])
    pat = SparsityPattern(n, sub.nnz, wp.array(o.offsets, dtype=wp.int32, device=device),
                          wp.array(o.columns, dtype=wp.int32, device=device), {}, device)
    v = v if source is None else v[source.numpy()]
    for staged in (False, True):
        if staged:  # a term for the diagonal block of every node, numbered as the matrix
            P = pre.stage(A)
            values, diag = P.values.numpy(), P.diag.numpy()
            values[diag] += shift[:, None, None] * np.eye(6)
            P.values.assign(values)
            M = pre.update(A, P)
            v[sub.diagonal_blocks().numpy()] += shift[:, None, None] * np.eye(6)
        else:
            M = pre.update(A)
        B = pat.make_matrix(mat66d)
        wp.copy(B.values, wp.array(v[o.blocks], dtype=mat66d, device=device), count=pat.nnz)
        ilu, x = BlockILU0(pat, precision=precision).factorize(B), wp.zeros(n, dtype=vec6d, device=device)
        ilu.apply(wp.array(b[o.rows], dtype=vec6d, device=device), x)
        expected = np.empty((n, 6))
        expected[o.rows] = x.numpy()
        np.testing.assert_allclose(apply(M), expected, rtol=1e-12, atol=1e-8 if staged and precision == "single" else 0.0)


def _fake_graph(alias, log, barrier=None):
    device = SimpleNamespace(alias=alias, is_cuda=True, make_current=lambda: log.append(("current", alias, threading.get_ident())))
    return SimpleNamespace(device=device, barrier=barrier)


def _runner(g):
    r = graph.GraphRunner("cpu", lambda: pytest.fail("the body must not run"), enabled=True)
    r._graph, r._key = g, ()
    return r


def test_launch_together(monkeypatch):
    """Graphs of several devices are launched at the same time, each device in its own order and thread."""
    log = []

    def launch(g):
        if g.barrier is not None:
            g.barrier.wait(timeout=20)  # passes only if all devices launch at the same time
        log.append(("launch", g.device.alias, threading.get_ident()))

    monkeypatch.setattr(wp, "capture_launch", launch)
    barrier = threading.Barrier(3)
    runners = [_runner(_fake_graph(f"cuda:{d}", log, barrier)) for d in range(3)]
    with graph.launch_together():
        for r in runners:
            r()
        assert not log  # nothing before the end of the block
    threads = {alias: t for kind, alias, t in log if kind == "launch"}
    assert len(threads) == 3 and len(set(threads.values())) == 3
    for alias, t in threads.items():  # the context is made current in the launching thread, before the launch
        assert [e[0] for e in log if e[1:] == (alias, t)] == ["current", "launch"]
    # one after the other on request, and outside the block at once
    log.clear()
    monkeypatch.setenv("RANS_WARP_LAUNCH_THREADS", "0")
    with graph.launch_together():
        for r in [_runner(_fake_graph(f"cuda:{d}", log)) for d in range(3)]:
            r()
    assert [e[1] for e in log if e[0] == "launch"] == ["cuda:0", "cuda:1", "cuda:2"]
    assert {e[2] for e in log} == {threading.get_ident()}
    log.clear()
    _runner(_fake_graph("cuda:0", log))()
    assert [e[0] for e in log] == ["launch"]


def test_launch_together_errors(monkeypatch):
    monkeypatch.setattr(wp, "capture_launch", lambda g: (_ for _ in ()).throw(RuntimeError("launch failed")))
    with pytest.raises(RuntimeError, match="launch failed"), graph.launch_together():
        for d in range(2):
            _runner(_fake_graph(f"cuda:{d}", []))()
    with pytest.raises(RuntimeError, match="nested"), graph.launch_together(), graph.launch_together():
        pass
    with pytest.raises(KeyError), graph.launch_together():  # an error inside: nothing is launched
        _runner(_fake_graph("cuda:0", []))()
        raise KeyError
    assert graph._waiting is None


@pytest.mark.parametrize("devices", ["cpu", pytest.param("cuda", marks=pytest.mark.multigpu)])
@pytest.mark.parametrize("kind", ["ilu0", "ilu0_colored"])
def test_schwarz_launched_together(devices, kind, monkeypatch):
    """Additive Schwarz on all GPUs: launched together, one after the other and on the CPU alike, over several matrices."""
    gpus = [d.alias for d in wp.get_cuda_devices()] if devices == "cuda" else ["cpu"]
    pmesh = partition_mesh(_mesh(), max(3, len(gpus)), overlap=2)
    b = np.random.default_rng(3).normal(size=(pmesh.mesh.n_nodes, 6))

    def run(devs, capture, threads):
        monkeypatch.setenv("RANS_WARP_CAPTURE", capture)
        monkeypatch.setenv("RANS_WARP_LAUNCH_THREADS", threads)
        layout = DistributedLayout(pmesh, devs)
        patterns = [build_sparsity(part.mesh.to_device(dev)) for part, dev in zip(pmesh.parts, layout.devices)]
        schwarz = AdditiveSchwarz(kind, patterns, layout, overlap=1, ilu_precision="single")
        rhs, out = layout.from_global(b), []
        for step in range(4):  # eager, captured, replayed twice
            mats = [_matrix(pat, seed=10 * step + p)[0] for p, pat in enumerate(patterns)]
            M = schwarz.update(DistributedMatrix(mats, layout))
            z = layout.zeros()
            for _ in range(2):
                M.matvec(rhs, z, z, 1.0, 0.0)
            out.append(layout.to_global(z))
        return np.array(out)

    together = run(gpus, "1", "1")
    np.testing.assert_array_equal(run(gpus, "1", "0"), together)
    np.testing.assert_allclose(run(["cpu"], "0", "0"), together, rtol=0.0, atol=1e-6 * np.abs(together).max())
    assert not np.allclose(together[2], together[3])  # every matrix has its own factors


@pytest.mark.parametrize("partitions", [1, 3])
def test_cluster_size_setting(partitions):
    """``PTCSettings.ilu_cluster_size`` reaches the ordering of every partition."""
    mesh = _mesh()
    fs = FreeStream(mach=0.5)
    bcs = {m.name: "farfield" for m in mesh.markers}
    if partitions == 1:
        disc = EulerDiscretization(mesh, fs, bcs, device="cpu")
    else:
        disc = DistributedDiscretization(partition_mesh(mesh, partitions),
                                         lambda part, dev: EulerDiscretization(part.mesh, fs, bcs, device=dev), ["cpu"])
    levels = {}
    for size in (8, 128):
        st = PTCSettings(preconditioner="ilu0_colored", ilu_cluster_size=size)
        pre = make_backend(disc, disc.freestream_state()).preconditioner(st)
        levels[size] = [p.ilu.schedule.n_lower for p in (getattr(pre, "local", None) or [pre])]
    assert len(levels[8]) == partitions
    assert all(a < b for a, b in zip(levels[8], levels[128]))
    with pytest.raises(ValueError, match="ilu_cluster_size"):
        PTCSettings(ilu_cluster_size=0)
