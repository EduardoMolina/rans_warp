"""Tests of the assembly of the element matrices from derivatives at the quadrature points.

The entries themselves are tested with every discretization, against finite differences and against reverse mode
(``test_euler.py``, ``test_navier_stokes.py``, ``test_rans.py``, ``test_linearization.py``).
"""

import numpy as np
import pytest
import warp as wp

from rans_warp.discretization import element_matrix as em
from rans_warp.discretization.euler import EulerDiscretization, EulerSettings
from rans_warp.discretization.rans import RANSDiscretization
from rans_warp.mesh.generators import box_mesh
from rans_warp.physics.gas import FreeStream, primitive_to_conservative
from rans_warp.physics.sa_neg import SAModel
from rans_warp.physics.viscous import ViscousGas

FS = FreeStream(mach=0.7, alpha=5.0, beta=3.0)


def _state(x):
    vel = np.stack([0.9 - 0.5 * x[:, 0], 0.1 * np.cos(2 * x[:, 2]), -0.2 * x[:, 0] * x[:, 1]], 1)
    return primitive_to_conservative(1 + 0.2 * np.sin(3 * x[:, 0]), vel, (1 + 0.8 * x[:, 0]) / 1.4, 2.0 - 5.0 * x[:, 1])


def _disc(equations, device):
    mesh = box_mesh("mixed", 2, perturb=0.2, seed=3)
    if equations == "euler":
        return EulerDiscretization(mesh, FS, {m.name: "farfield" for m in mesh.markers}, EulerSettings(), device)
    bcs = {m.name: "farfield" for m in mesh.markers}
    bcs["ymin"] = "no_slip_adiabatic"
    settings = EulerSettings(variables="primitive", sc_method="pressure", viscous_strong_residual=False,
                             wall_energy="diffusive")
    return RANSDiscretization(mesh, FS, ViscousGas(reynolds=100.0), SAModel(rc=True, qcr2000=True), bcs, settings,
                              device=device)


@pytest.fixture
def launches(monkeypatch):
    """Number of cells in every launch of a linearization kernel (the recorded commands of the assembly)."""
    cells = []
    launch = wp.launch

    def record(kernel, *args, **kwargs):
        cmd = launch(kernel, *args, **kwargs)
        if kwargs.get("record_cmd") and "linearization" in kernel.key:
            run = cmd.launch
            cmd.launch = lambda *a, **k: (cells.append(cmd.bounds.shape[0]), run(*a, **k))
        return cmd

    monkeypatch.setattr(wp, "launch", record)
    return cells


@pytest.mark.parametrize("equations", ["euler", "rans"])
def test_matrix_does_not_depend_on_the_batches(equations, device, launches, monkeypatch):
    disc = _disc(equations, device)
    X = disc.solver_state(_state(disc.mesh.coords))
    coeffs = disc.coefficients(X)
    ref = disc.jacobian(X, coeffs).values.numpy()
    counts = [c.shape[0] for c in disc.dmesh.cells.values()]
    assert launches == counts and max(counts) > 5  # the whole mesh fits into the buffer
    monkeypatch.setattr(em.PointDerivatives, "batch_size", staticmethod(lambda points, device: 5))
    launches.clear()
    got = disc.jacobian(X, coeffs).values.numpy()
    assert launches == [min(5, n - i) for n in counts for i in range(0, n, 5)] and min(launches) < 5
    # bitwise on the CPU, where the cells are added in the same order
    np.testing.assert_allclose(got, ref, rtol=0, atol=0 if device.is_cpu else 1e-13 * np.abs(ref).max())


def test_batch_size_keeps_the_buffer_small(device):
    kind = "cuda" if device.is_cuda else "cpu"
    for points, nodes in ((4, 4), (5, 5), (6, 6), (8, 8), (27, 8)):
        n = em.PointDerivatives.batch_size(points, device)
        size = sum(a.capacity for a in em.PointDerivatives(n, points, nodes, True, True, device).arrays())
        assert 0.9 * em.BUFFER_BYTES[kind] < size <= em.BUFFER_BYTES[kind]
    assert em.PointDerivatives.batch_size(10**9, device) == 1
    assert em.PointDerivatives(2, 4, 4, False, False, device).arrays()[2:] == [None, None]


def test_no_cells(device):
    """A partition may hold no cell of a type."""
    conn = wp.empty((0, 4), dtype=wp.int32, device=device)
    em.assemble_element_matrices(None, [], conn, wp.zeros((4, 4), dtype=wp.float64, device=device), None, None, False)


def test_gpus_are_supplied_in_turn():
    """One batch per device in turn; partitions on the same device follow each other."""
    from types import SimpleNamespace

    from rans_warp.discretization.distributed import DistributedDiscretization

    log = []

    def part(name, device, n):
        def batches(x, c, A):
            for k in range(n):
                log.append((name, k))
                yield
            log.append((name, "end"))

        return SimpleNamespace(device=SimpleNamespace(alias=device), jacobian_batches=batches)

    parts = [part("a", "cuda:0", 3), part("b", "cuda:1", 1), part("c", "cuda:0", 1)]
    disc, out = SimpleNamespace(parts=parts), SimpleNamespace(mats=[None] * 3)
    assert DistributedDiscretization.jacobian(disc, SimpleNamespace(parts=[0] * 3), [1] * 3, out) is out
    assert log == [("a", 0), ("b", 0), ("a", 1), ("b", "end"), ("a", 2), ("a", "end"), ("c", 0), ("c", "end")]
