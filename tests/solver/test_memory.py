"""Memory of the implicit solvers: no matrix is stored twice, and one set of Krylov vectors is enough.

* the dual-CFL matrix takes no memory with preconditioners that factor in place
  (peak allocation and number of matrices, serial and partitioned), and the
  progress lines report it;
* the shifted matrix of the frequency-domain preconditioner takes none either;
* factors in single precision take half the memory;
* a volume source that is not there takes one element;
* the frozen cell coefficients of the Jacobian are freed before the linear solve;
* the buffer of the Jacobian assembly is not there during the linear solve;
* a Krylov vector takes one nodal array, two with ``ilub`` (twice that for the
  complex solves of the frequency domain).
"""

import dataclasses
import gc
import re
import weakref
from functools import partial

import numpy as np
import pytest
import warp as wp

from rans_warp.discretization import element_matrix
from rans_warp.discretization.distributed import DistributedDiscretization, rans_factory
from rans_warp.discretization.euler import EulerSettings
from rans_warp.discretization.rans import RANSDiscretization
from rans_warp.linalg import block_vectors
from rans_warp.linalg.precond import ILU_KINDS
from rans_warp.mesh.connectivity import SparsityPattern
from rans_warp.mesh.generators import flat_plate_mesh
from rans_warp.mesh.partition import partition_mesh
from rans_warp.physics.gas import FreeStream
from rans_warp.physics.sa_neg import SAModel
from rans_warp.physics.viscous import ViscousGas
from rans_warp.solver.backend import make_backend
from rans_warp.solver.frequency import FrequencySolver
from rans_warp.solver.linearized import LinearizedSettings
from rans_warp.solver.ptc import PTCSettings, solve_ptc

BLOCK = 288  # bytes of a 6x6 float64 block
VECTOR = 48  # bytes per node of a nodal array


@pytest.fixture(scope="module")
def mesh():
    return flat_plate_mesh("hex", (3, 8, 8))


@pytest.fixture(autouse=True)
def small_buffer(monkeypatch):
    """On this mesh the buffer of the Jacobian assembly would be larger than all else, and hide it in the peaks."""
    default = dict(element_matrix.BUFFER_BYTES)
    monkeypatch.setattr(element_matrix, "BUFFER_BYTES", dict.fromkeys(default, 1 << 16))
    return default


def _rans(mesh, device, parts):
    bcs = {"plate": "no_slip_adiabatic", "symmetry": "slip_wall", "side": "slip_wall", "inflow": "farfield",
           "outflow": "pressure_outlet", "top": "farfield"}
    kw = dict(freestream=FreeStream(mach=0.3), gas=ViscousGas(reynolds=2.0e4), turbulence=SAModel(), bcs=bcs,
              settings=EulerSettings(variables="primitive", shock_capturing=False, viscous_strong_residual=False))
    if parts == 1:
        return RANSDiscretization(mesh, **kw, device=device)
    return DistributedDiscretization(partition_mesh(mesh, parts, overlap=2), rans_factory(mesh, **kw), [device])


def _peak(run) -> int:
    """Peak of the bytes that ``run()`` allocates."""
    core = wp._src.context.runtime.core
    gc.collect()
    with wp.ScopedMemoryTracker("peak", print=False):
        core.wp_alloc_tracker_reset()  # Warp keeps the largest value of the process otherwise
        run()
        return int(core.wp_alloc_tracker_get_peak_bytes())


def test_peak_is_that_of_one_run(cpu_device):
    def run(n):
        a = wp.zeros(n, dtype=wp.float64, device=cpu_device)
        del a
        wp.zeros(10, dtype=wp.float64, device=cpu_device)

    assert [_peak(partial(run, n)) for n in (1000, 100000, 1000)] == [8000, 800000, 8000]


@pytest.fixture
def matrices(monkeypatch):
    """Rows of every matrix allocated on a sparsity pattern."""
    made = []
    make = SparsityPattern.make_matrix

    def counted(self, block_type):
        made.append(self.n_rows)
        return make(self, block_type)

    monkeypatch.setattr(SparsityPattern, "make_matrix", counted)
    return made


SETTINGS = PTCSettings(controller="ahrabi", cfl_initial=200.0, linear_restart=5, linear_maxiter=5, max_iterations=2,
                       linear_accept_tol=1e3, turbulence_scale=100.0)


@pytest.mark.parametrize("parts", [1, 3])
@pytest.mark.parametrize("kind", ["ilu0", "iluk", "ilub"])
def test_dual_cfl_matrix_takes_no_memory(mesh, cpu_device, matrices, kind, parts):
    disc = _rans(mesh, cpu_device, parts)
    one = BLOCK * (disc.pattern.nnz if parts == 1 else min(p.nnz for p in disc.patterns))
    rows = [mesh.n_nodes] if parts == 1 else list(disc.layout.n_local)
    U0 = disc.freestream_state()
    peaks, histories = [], []
    for cap in (float("inf"), float("inf"), 10.0):  # the first run also fills caches
        st = dataclasses.replace(SETTINGS, preconditioner=kind, cfl_cap=cap)
        matrices.clear()
        peaks.append(_peak(lambda s=st: histories.append(solve_ptc(disc, U0, s).history)))
        # one Jacobian per partition; ILUB on partitions also iterates on the subdomain matrix
        assert matrices[: len(rows)] == rows
        assert len(matrices) == len(rows) * (2 if kind == "ilub" and parts > 1 else 1)
    assert histories[2][0].linear.residual != histories[1][0].linear.residual  # the cap was active
    assert abs(peaks[2] - peaks[1]) < 0.1 * one


def test_progress_lines_with_dual_cfl(mesh, cpu_device, capsys):
    disc = _rans(mesh, cpu_device, 1)
    for cap, dual in ((10.0, True), (float("inf"), False)):
        solve_ptc(disc, disc.freestream_state(), dataclasses.replace(SETTINGS, cfl_cap=cap, verbose=True))
        steps = [line for line in capsys.readouterr().out.splitlines() if re.match(r"\s+[12] ", line)]
        assert len(steps) == 2 and all(("dual" in line) == dual for line in steps)


@pytest.mark.parametrize("parts", [1, 3])
@pytest.mark.parametrize("kind", ILU_KINDS)
def test_single_precision_factors_take_half(mesh, cpu_device, matrices, kind, parts):
    disc = _rans(mesh, cpu_device, parts)
    U0 = disc.freestream_state()
    peaks, made, saved = [], [], 0
    for precision in ("double", "double", "single"):  # the first run fills caches
        st = dataclasses.replace(SETTINGS, preconditioner=kind, cfl_cap=10.0, linear_restart=200, max_iterations=1,
                                 ilu_precision=precision)
        matrices.clear()
        peaks.append(_peak(lambda s=st: solve_ptc(disc, U0, s)))
        made.append(list(matrices))
    assert made[2] == made[1]  # no conversion through another matrix
    pre = make_backend(disc, U0).preconditioner(st)
    for p in [pre] if parts == 1 else pre.local:
        ilu = p.ilub.ilu if kind == "ilub" else p.ilu
        copies = 2 if kind == "ilu0_iterative" else 1  # its sweeps keep the previous factors
        saved += BLOCK // 2 * (copies * ilu.pattern.nnz + ilu.pattern.n_rows)
    assert peaks[1] - peaks[2] == saved > 0


@pytest.mark.parametrize("parts", [1, 3])
def test_one_set_of_coefficients_in_matrix_free_products(mesh, cpu_device, monkeypatch, parts):
    """The products of JFNK evaluate coefficients of their own; those of the Jacobian must not exist next to them."""
    disc = _rans(mesh, cpu_device, parts)
    alive, sets = [], []
    evaluate = RANSDiscretization.coefficients

    def counted(self, U):
        alive.append(sum(ref() is not None for ref in sets))
        c = evaluate(self, U)
        sets.append(weakref.ref(c))
        return c

    U0 = disc.freestream_state()
    monkeypatch.setattr(RANSDiscretization, "coefficients", counted)
    h = solve_ptc(disc, U0, dataclasses.replace(SETTINGS, jfnk_below=float("inf"), max_iterations=1)).history
    assert h[0].operator == "jfnk" and h[0].linear.iterations == 5
    assert max(alive[parts:6 * parts]) == 0  # five products, one partition after the other


@pytest.mark.parametrize("parts", [1, 3])
def test_assembly_buffer_is_not_there_during_the_solve(mesh, cpu_device, monkeypatch, small_buffer, parts):
    """With as many vectors as on a real grid (more than the buffer), its size does not change the peak of two steps."""
    disc = _rans(mesh, cpu_device, parts)
    U0 = disc.freestream_state()
    st = dataclasses.replace(SETTINGS, linear_restart=1500)
    peaks = []
    for size in (1 << 16, 1 << 16, small_buffer["cpu"]):  # the first run fills caches
        monkeypatch.setattr(element_matrix, "BUFFER_BYTES", dict.fromkeys(small_buffer, size))
        peaks.append(_peak(lambda: solve_ptc(disc, U0, st)))
    assert peaks[2] == peaks[1] > 1500 * VECTOR * mesh.n_nodes


@pytest.mark.parametrize("parts", [1, 3])
def test_shifted_frequency_matrix_takes_no_memory(mesh, cpu_device, matrices, parts):
    disc = _rans(mesh, cpu_device, parts)
    st = LinearizedSettings(preconditioner="iluk", linear_restart=5, linear_maxiter=5, turbulence_scale=100.0)
    solver = FrequencySolver(disc, disc.freestream_state(), st)
    b = np.random.default_rng(1).normal(size=(mesh.n_nodes, 6))
    matrices.clear()
    for w in (0.1, 0.2):
        solver.solve(1j * w, b)
    assert matrices == []


@pytest.mark.parametrize("parts", [1, 3])
@pytest.mark.parametrize("kind", ["ilu0", "iluk", "line", "block_jacobi_direct", "ilub"])
def test_arrays_per_krylov_vector(mesh, cpu_device, kind, parts):
    """The peak grows with ``linear_restart`` by one array per vector, two if the preconditioner may vary.

    Besides, the inner products with each vector are summed in one number per partition on the CPU, in more on a GPU (four times
    as many in complex arithmetic).
    """
    number = 8 * (block_vectors._LANES + block_vectors._HOST_SUMS if cpu_device.is_cuda else 1)
    disc = _rans(mesh, cpu_device, parts)
    array = VECTOR * (mesh.n_nodes if parts == 1 else sum(disc.layout.n_local))
    U0, few, many = disc.freestream_state(), 600, 1000  # enough for the peak to be in GMRES, not in the assembly

    def steady(m):
        solve_ptc(disc, U0, dataclasses.replace(SETTINGS, preconditioner=kind, linear_restart=m, max_iterations=1))

    solver = FrequencySolver(disc, U0, LinearizedSettings(preconditioner=kind, linear_maxiter=5, turbulence_scale=100.0))
    b = np.random.default_rng(1).normal(size=(mesh.n_nodes, 6))

    def frequency(m):
        solver.settings = dataclasses.replace(solver.settings, linear_restart=m)
        solver.solve(0.1j, b)

    sets = 2 if kind == "ilub" else 1
    for run, arrays, sums in ((steady, sets, parts), (frequency, 2 * sets, 4 * parts)):
        run(few)  # fills caches
        small, large = (_peak(partial(run, m)) for m in (few, many))
        assert large - small == (arrays * array + number * sums) * (many - few)


def test_absent_source_takes_one_element(mesh, cpu_device):
    disc = _rans(mesh, cpu_device, 1)
    U = disc.freestream_state()
    R = disc.residual(U).numpy()

    def stored():
        return [a.strides == (0,) * a.ndim for s in (disc._source_q, disc._source_c, disc._source_zero) for a in s.values()]

    assert all(stored())
    for ct, conn in disc.dmesh.cells.items():
        assert disc._source_q[ct].shape == disc._source_zero[ct].shape and disc._source_c[ct].shape == (conn.shape[0],)
        assert not np.any(disc._source_q[ct].numpy())
    atol = 0.0 if cpu_device.is_cpu else 1e-13 * np.abs(R).max()  # a GPU adds the cells in any order
    disc.set_source(lambda x: np.zeros((len(x), 6)))  # the same source, stored
    assert not any(stored()[: 2 * len(disc.dmesh.cells)])
    np.testing.assert_allclose(disc.residual(U).numpy(), R, rtol=0.0, atol=atol)
    disc.set_source(lambda x: np.ones((len(x), 6)))
    assert np.any(disc.residual(U).numpy() != R)
    disc.set_source(None)
    np.testing.assert_allclose(disc.residual(U).numpy(), R, rtol=0.0, atol=atol)
