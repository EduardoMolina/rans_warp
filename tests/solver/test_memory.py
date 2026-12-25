"""Memory of the implicit solvers: no matrix is stored twice.

* the dual-CFL matrix takes no memory with preconditioners that factor in place
  (peak allocation and number of matrices, serial and partitioned), and the
  progress lines report it;
* the shifted matrix of the frequency-domain preconditioner takes none either;
* a volume source that is not there takes one element.
"""

import dataclasses
import io
import re

import numpy as np
import pytest
import warp as wp

from rans_warp.discretization.distributed import DistributedDiscretization, rans_factory
from rans_warp.discretization.euler import EulerSettings
from rans_warp.discretization.rans import RANSDiscretization
from rans_warp.mesh.connectivity import SparsityPattern
from rans_warp.mesh.generators import flat_plate_mesh
from rans_warp.mesh.partition import partition_mesh
from rans_warp.physics.gas import FreeStream
from rans_warp.physics.sa_neg import SAModel
from rans_warp.physics.viscous import ViscousGas
from rans_warp.solver.frequency import FrequencySolver
from rans_warp.solver.linearized import LinearizedSettings
from rans_warp.solver.ptc import PTCSettings, solve_ptc

BLOCK = 288  # bytes of a 6x6 float64 block


@pytest.fixture(scope="module")
def mesh():
    return flat_plate_mesh("hex", (3, 8, 8))


def _rans(mesh, device, parts):
    bcs = {"plate": "no_slip_adiabatic", "symmetry": "slip_wall", "side": "slip_wall", "inflow": "farfield",
           "outflow": "pressure_outlet", "top": "farfield"}
    kw = dict(freestream=FreeStream(mach=0.3), gas=ViscousGas(reynolds=2.0e4), turbulence=SAModel(), bcs=bcs,
              settings=EulerSettings(variables="primitive", shock_capturing=False, viscous_strong_residual=False))
    if parts == 1:
        return RANSDiscretization(mesh, **kw, device=device)
    return DistributedDiscretization(partition_mesh(mesh, parts, overlap=2), rans_factory(mesh, **kw), [device])


def _peak(device, run) -> float:
    """Peak of the bytes allocated on ``device`` during ``run()``, from Warp's report (three digits)."""
    out = io.StringIO()
    with wp.ScopedMemoryTracker("peak", print=False) as tracker:
        run()
        tracker.report(file=out, max_items=0)
    text = out.getvalue()
    value, unit = re.search(rf"Peak usage:.*?{re.escape(str(device))}\s+([\d.]+) (\w+)", text, re.S).groups()
    return float(value) * 1024.0 ** ("B", "KB", "MB", "GB").index(unit)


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
        peaks.append(_peak(cpu_device, lambda s=st: histories.append(solve_ptc(disc, U0, s).history)))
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
def test_shifted_frequency_matrix_takes_no_memory(mesh, cpu_device, matrices, parts):
    disc = _rans(mesh, cpu_device, parts)
    st = LinearizedSettings(preconditioner="iluk", linear_restart=5, linear_maxiter=5, turbulence_scale=100.0)
    solver = FrequencySolver(disc, disc.freestream_state(), st)
    b = np.random.default_rng(1).normal(size=(mesh.n_nodes, 6))
    matrices.clear()
    for w in (0.1, 0.2):
        solver.solve(1j * w, b)
    assert matrices == []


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
    disc.set_source(lambda x: np.zeros((len(x), 6)))  # the same source, stored
    assert not any(stored()[: 2 * len(disc.dmesh.cells)])
    np.testing.assert_array_equal(disc.residual(U).numpy(), R)
    disc.set_source(lambda x: np.ones((len(x), 6)))
    assert np.any(disc.residual(U).numpy() != R)
    disc.set_source(None)
    np.testing.assert_array_equal(disc.residual(U).numpy(), R)
