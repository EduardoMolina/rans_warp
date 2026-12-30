"""Derivatives of the residual in the node positions (milestone M13).

The reference is always a discretization built from scratch on the moved mesh, so the tables computed once per
mesh and the search of the closest wall point are part of it.
"""

import importlib.util
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from rans_warp.discretization.distributed import DistributedDiscretization, rans_factory
from rans_warp.discretization.euler import EulerSettings
from rans_warp.discretization.mesh_derivatives import (
    edge_strain, mesh_wall_projection, residual_mesh_product, residual_mesh_transpose,
)
from rans_warp.discretization.rans import RANSDiscretization
from rans_warp.mesh.generators import box_mesh, flat_plate_mesh, map_mesh
from rans_warp.mesh.partition import partition_mesh
from rans_warp.mesh.wall_distance import wall_distance, wall_projection

_spec = importlib.util.spec_from_file_location("linearization_cases", Path(__file__).with_name("test_linearization.py"))
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)


def _field(shape, seed=1):
    return np.random.default_rng(seed).normal(size=shape)


def _mesh():
    """The mesh of the linearization cases without nodes equally far from two walls (the distance has a kink there)."""
    return map_mesh(box_mesh("mixed", 2, perturb=0.2, seed=3), lambda x: x * [1.13, 1.0, 1.0])


def _case(name, device):
    return base._disc(name, device, _mesh())


def _moved(mesh, dx):
    return replace(mesh, coords=mesh.coords + dx)


def _reference(build, mesh, U, dx, strong=True, h=1e-6):
    """dR/dx . dx by differences of discretizations rebuilt on moved meshes (fourth order).

    The searched wall distance of a wall bent by random displacements has kinks, so the error falls with ``h`` only.
    """
    kw = {} if strong else {"strong": False}
    R = {s: (lambda d: d.residual(d.solver_state(U), **kw).numpy())(build(_moved(mesh, s * h * dx)))
         for s in (1, -1, 2, -2)}
    return (8 * (R[1] - R[-1]) - (R[2] - R[-2])) / (12 * h)


@pytest.mark.parametrize("name", base.CASES)
def test_products(name, device):
    """Transposed and forward products of every residual term, one equation at a time."""
    disc = _case(name, device)
    m = disc.mesh
    U = base._state(m.coords)
    X = disc.solver_state(U)
    dx = 0.1 * _field(m.coords.shape)
    ref = _reference(lambda mesh: base._disc(name, device, mesh), m, U, dx)
    size = np.linalg.norm(ref, axis=0)
    n_eq = 5 if size[5] < 1e-12 * size.max() else 6
    assert np.all(size[:n_eq] > 0)
    w = _field(ref.shape, 2)
    rows = {str(c): w * (np.arange(6) == c) for c in range(n_eq)}
    g = residual_mesh_transpose(disc, X, rows)
    fwd = residual_mesh_product(disc, X, dx)
    et = [abs(np.sum(g[str(c)] * dx) - np.sum(w[:, c] * ref[:, c])) / (np.linalg.norm(w[:, c]) * size[c])
          for c in range(n_eq)]
    ef = [np.linalg.norm(fwd[:, c] - ref[:, c]) / size[c] for c in range(n_eq)]
    # the two products against each other, without the error of the reference
    ec = [abs(np.sum(g[str(c)] * dx) - np.sum(w[:, c] * fwd[:, c])) / (np.linalg.norm(w[:, c]) * size[c])
          for c in range(n_eq)]
    print(f"{name}: transposed {max(et):.1e}, forward {max(ef):.1e}, against each other {max(ec):.1e}")
    assert max(et) < 1e-7
    assert max(ef) < 5e-7
    assert max(ec) < 1e-10
    if len(getattr(disc, "strong_nodes", [])):  # strong rows do not depend on the mesh
        s = disc.strong_nodes
        np.testing.assert_array_equal(fwd[s][disc._strong_rows[s] != 0], 0.0)


@pytest.mark.parametrize("name", ["rans-everything", "rans-larsson"])
def test_weak_rows(name, device):
    """The rows of the wall reactions, used by the viscous forces."""
    disc = _case(name, device)
    U = base._state(disc.mesh.coords)
    X = disc.solver_state(U)
    dx = 0.1 * _field(disc.mesh.coords.shape)
    ref = _reference(lambda mesh: base._disc(name, device, mesh), disc.mesh, U, dx, strong=False)
    w = np.zeros(ref.shape)
    w[disc.wall_nodes, 1:4] = _field((len(disc.wall_nodes), 3), 3)
    g = residual_mesh_transpose(disc, X, {"w": w}, strong=False)["w"]
    assert abs(np.sum(g * dx) - np.sum(w * ref)) < 1e-7 * np.linalg.norm(w) * np.linalg.norm(ref[disc.wall_nodes])
    fwd = residual_mesh_product(disc, X, dx, strong=False)
    np.testing.assert_allclose(fwd, ref, rtol=0, atol=1e-6 * np.abs(ref).max())


def test_every_part_matters(device):
    """Each path of the dependence is seen by the check: wall distance, cell widths and open-boundary gradients."""
    disc = _case("rans-larsson", device)
    X = disc.solver_state(base._state(disc.mesh.coords))
    dx = 0.1 * _field(disc.mesh.coords.shape)
    full = residual_mesh_product(disc, X, dx)
    x0, h = disc.mesh.coords, 1e-5

    def without(name):
        R = []
        for s in (1, -1):
            with disc.geometry(x0 + s * h * dx, disc.wall_distance + s * h * mesh_wall_projection(disc).derivative(dx)):
                if name == "wall distance":
                    disc._set_wall_distance(disc.wall_distance)
                elif name == "cell widths":
                    disc._hs = dict(kept["_hs"])
                elif name == "face gradients":
                    disc._face_tables = kept["_face_tables"]
                R.append(disc.residual(X).numpy())
        return (R[0] - R[1]) / (2 * h)

    disc.residual(X)  # the cell widths are computed on first use
    kept = disc._geometry_state()
    np.testing.assert_allclose(without("nothing"), full, rtol=0, atol=1e-6 * np.abs(full).max())
    for name in ("wall distance", "cell widths", "face gradients"):
        change = np.abs(without(name) - full).max() / np.abs(full).max()
        print(f"{name} held fixed: {change:.1e}")
        assert change > 1e-4


def test_geometry_is_restored(cpu_device):
    disc = _case("rans-larsson", cpu_device)
    X = disc.solver_state(base._state(disc.mesh.coords))
    R0, before = disc.residual(X).numpy(), disc._geometry_state()
    residual_mesh_transpose(disc, X, {"w": R0})
    residual_mesh_product(disc, X, _field(disc.mesh.coords.shape))
    with pytest.raises(RuntimeError, match="stop"), disc.geometry(disc.mesh.coords * 1.1):
        assert np.abs(disc.residual(X).numpy() - R0).max() > 1e-6
        raise RuntimeError("stop")
    assert all(before[k] is v for k, v in disc._geometry_state().items())
    # two evaluations are bitwise equal on the CPU and differ by round-off on a GPU
    np.testing.assert_allclose(disc.residual(X).numpy(), R0, rtol=0, atol=0 if cpu_device.is_cpu else 1e-13 * np.abs(R0).max())
    assert not disc.residual(X).requires_grad


def test_boundary_layer_cells(device):
    """Cells of aspect ratio 1e4 next to the wall: transposed product, forward product and reference agree."""
    m = flat_plate_mesh("hex", (3, 6, 12), height=1.0, first_spacing=1e-5)
    bcs = dict(plate="no_slip_adiabatic", symmetry="slip_wall", side="slip_wall", inflow="farfield",
               outflow="pressure_outlet", top="farfield")
    kw = dict(freestream=base.FS, gas=base.ViscousGas(reynolds=1e6), turbulence=base.SAModel(), bcs=bcs,
              settings=EulerSettings(sc_method="pressure", variables="primitive", viscous_strong_residual=False))
    disc = RANSDiscretization(m, device=device, **kw)
    x = m.coords
    f = np.tanh(300 * x[:, 1])
    U = base.primitive_to_conservative(1 + 0.05 * np.sin(2 * x[:, 0]), np.stack([0.7 * f, 0.01 * f, 0.02 * f * x[:, 2]], 1),
                                       (1 + 0.02 * np.cos(3 * x[:, 0])) / 1.4, 100 * f * (1 - 0.5 * f))
    X = disc.solver_state(U)
    dx = np.stack([0.02 * np.sin(2 * x[:, 0] + x[:, 1]), 0.05 * np.cos(x[:, 0]) * np.exp(-x[:, 1]), 0.03 * x[:, 2]], 1)
    fwd = residual_mesh_product(disc, X, dx)
    ref = _reference(lambda mesh: RANSDiscretization(mesh, device=device, **kw), m, U, dx, h=1e-3)
    w = _field(fwd.shape, 5) / (np.abs(ref).max(axis=0) + 1e-300)
    g = residual_mesh_transpose(disc, X, {"w": w})["w"]
    a, b, c = np.sum(g * dx), np.sum(w * fwd), np.sum(w * ref)
    print(f"transposed {a:.10e}, forward {b:.10e}, reference {c:.10e}")
    assert abs(a - b) < 1e-6 * abs(a) and abs(a - c) < 1e-6 * abs(a)


def test_partitioned(cpu_device):
    name = "rans-everything"
    serial = _case(name, cpu_device)
    m = serial.mesh
    _, model, st = base.CASES[name]
    bcs = {mk.name: k for mk, k in zip(m.markers, base.WALL_BCS)}
    factory = rans_factory(m, freestream=base.FS, gas=base.GAS, turbulence=model, bcs=bcs, settings=EulerSettings(**st),
                           wall_temperature=1.2, wall_velocity={m.markers[3].name: (0.3, 0.0, -0.1)})
    disc = DistributedDiscretization(partition_mesh(m, 3, overlap=3), factory, [cpu_device] * 3)
    U = base._state(m.coords)
    w, dx = _field((m.n_nodes, 6), 2), 0.1 * _field(m.coords.shape)
    a = residual_mesh_transpose(serial, serial.solver_state(U), {"w": w})["w"]
    b = residual_mesh_transpose(disc, disc.solver_state(U), {"w": w})["w"]
    np.testing.assert_allclose(b, a, rtol=0, atol=1e-11 * np.abs(a).max())
    a = residual_mesh_product(serial, serial.solver_state(U), dx)
    b = residual_mesh_product(disc, disc.solver_state(U), dx)
    np.testing.assert_allclose(b, a, rtol=0, atol=1e-8 * np.abs(a).max())


def test_wall_projection(device):
    m = box_mesh("mixed", 4, perturb=0.2, seed=1)
    walls = [m.markers[0].name, m.markers[2].name]
    p = wall_projection(m, walls, device)
    np.testing.assert_array_equal(p.distance, wall_distance(m, walls, device))
    np.testing.assert_allclose(p.weights.sum(axis=1), 1.0, atol=1e-14)
    np.testing.assert_allclose(np.linalg.norm(m.coords - np.einsum("nk,nkc->nc", p.weights, m.coords[p.nodes]), axis=1),
                               p.distance, atol=1e-14)
    dx, h = _field(m.coords.shape), 1e-7
    plus, minus = (s * (wall_distance(_moved(m, s * h * dx), walls, device) - p.distance) / h for s in (1, -1))
    d = p.derivative(dx)
    # a node equally far from both walls has two one-sided derivatives: ours is one of them
    tie = np.abs(m.coords[:, 2] - m.coords[:, 1]) < 1e-9
    assert 0 < tie.sum() < m.n_nodes / 4
    np.testing.assert_allclose(d[~tie], 0.5 * (plus + minus)[~tie], atol=1e-5)
    np.testing.assert_allclose(np.minimum(np.abs(d - plus), np.abs(d - minus))[tie], 0.0, atol=2e-5)
    y = _field(m.n_nodes, 4)
    assert np.sum(y * d) == pytest.approx(np.sum(p.transpose(y) * dx), rel=1e-12)
    assert np.all(d[m.boundary_nodes(walls)] == 0.0)


def test_arguments(cpu_device):
    disc = _case("rans-larsson", cpu_device)
    X = disc.freestream_state()
    n = disc.mesh.n_nodes
    with pytest.raises(ValueError, match="shape"):
        residual_mesh_product(disc, X, np.zeros((n, 2)))
    np.testing.assert_array_equal(residual_mesh_product(disc, X, np.zeros((n, 3))), 0.0)
    assert edge_strain(disc.mesh, 0.3 * disc.mesh.coords) == pytest.approx(0.3)
    disc.set_source(lambda x: np.ones((len(x), 6)))
    with pytest.raises(ValueError, match="source"), disc.geometry():
        pass
    wrong = RANSDiscretization(disc.mesh, base.FS, base.GAS, base.SAModel(), {k: v for k, v in disc.bc_kinds.items()},
                               wall_distance=2 * disc.wall_distance, device=cpu_device)
    with pytest.raises(ValueError, match="wall distance"):
        residual_mesh_transpose(wrong, X, {"w": np.zeros((n, 6))})
    assert mesh_wall_projection(base._disc("ns", cpu_device)) is None
