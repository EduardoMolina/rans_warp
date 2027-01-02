"""Unsteady residual on moving meshes and its derivatives (milestone M15)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import warp as wp

from rans_warp.discretization.distributed import DistributedDiscretization, rans_factory
from rans_warp.discretization.euler import EulerSettings
from rans_warp.discretization.rans import RANSDiscretization
from rans_warp.discretization.unsteady import mass_matrix, residual_velocity_product, unsteady_residual
from rans_warp.mesh.generators import box_mesh
from rans_warp.mesh.partition import partition_mesh
from rans_warp.types import vec6d

_spec = importlib.util.spec_from_file_location("linearization_cases", Path(__file__).with_name("test_linearization.py"))
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

# the scheme has no unsteady rotation correction
DIFFUSIVE = base.CASES["rans-diffusive-wall"]
# without the options that unsteady flow refuses (their tests: below, and test_wall_function_bc.py)
base.CASES = {k: c for k, c in base.CASES.items()
              if (c[1] is None or not c[1].rc) and "wall_energy" not in c[2] and c[0] != "rans-wall-function"}
base.CASES["rans-everything"] = ("rans", base.SAModel(qcr2000=True), dict(sc_method="pressure", variables="primitive"))
W = np.array([0.35, -0.2, 0.15])


def _to_frame(U, w):
    """State or residual seen by an observer moving at ``w``."""
    out = U.copy()
    out[:, 1:4] -= U[:, :1] * w
    out[:, 4] += -U[:, 1:4] @ w + 0.5 * (w @ w) * U[:, 0]
    return out


def _random(shape, seed=1):
    return np.random.default_rng(seed).normal(size=shape)


def _dense(A):
    """Block matrix as an array ``(n, 6, n, 6)``."""
    n = A.nrow
    off, col, val = A.offsets.numpy(), A.columns.numpy(), A.values.numpy()
    out = np.zeros((n, 6, n, 6))
    rows = np.repeat(np.arange(n), np.diff(off[: n + 1]))
    out[rows, :, col[: len(rows)], :] = val[: len(rows)]
    return out


@pytest.mark.parametrize("name", base.CASES)
def test_mesh_at_rest(name, device):
    """Without rate and velocity it is the steady residual."""
    disc = base._disc(name, device)
    X = disc.solver_state(base._state(disc.mesh.coords))
    R = disc.residual(X).numpy()
    np.testing.assert_allclose(unsteady_residual(disc, X).numpy(), R, rtol=0, atol=1e-12 * np.abs(R).max())


@pytest.mark.parametrize("name", ["euler-yzbeta", "euler-larsson", "euler-pressure-primitive", "ns", "rans-everything"])
def test_uniform_flow(name, device):
    """Geometric conservation law: a uniform flow stays uniform whatever the nodes do, on every cell type."""
    eq, model, st = base.CASES[name]
    m = box_mesh("mixed", 3, perturb=0.25, seed=5)
    bcs = {mk.name: "farfield" for mk in m.markers}
    if eq == "euler":
        disc = base.EulerDiscretization(m, base.FS, bcs, EulerSettings(**st), device)
    elif eq == "ns":
        disc = base.NavierStokesDiscretization(m, base.FS, base.GAS, bcs, EulerSettings(**st), device=device)
    else:
        disc = RANSDiscretization(m, base.FS, base.GAS, model, bcs, EulerSettings(**st), device=device)
    X = disc.freestream_state()
    moved = m.coords + 0.02 * _random(m.coords.shape, 2)
    R0 = np.abs(unsteady_residual(disc, X, coords=moved).numpy()).max()
    R = unsteady_residual(disc, X, velocity=_random(m.coords.shape), coords=moved).numpy()
    print(f"{name}: at rest {R0:.1e}, moving {np.abs(R).max():.1e}")
    # the moving far field is upwinded with the waves relative to the faces, which adds nothing for U = U_b
    np.testing.assert_allclose(R, unsteady_residual(disc, X, coords=moved).numpy(), rtol=0, atol=2e-14)


@pytest.mark.parametrize("name", base.CASES)
def test_moving_observer(name, device):
    """A mesh and a flow that move together have the residual of the steady flow, for every term of the scheme."""
    disc = base._disc(name, device)
    U = base._state(disc.mesh.coords)
    rate = _random(U.shape, 3) * np.abs(U).mean(axis=0)
    Ub = _random((disc.mesh.n_nodes, 3), 4) * 0.05
    Ub = base.primitive_to_conservative(1 + Ub[:, 0], 0.4 + Ub, (1 + Ub[:, 1]) / 1.4, 3 + Ub[:, 2])

    def evaluate(w, strong):
        disc.set_boundary_state(_to_frame(Ub, w))
        r = wp.array(_to_frame(rate, w), dtype=vec6d, device=device)
        v = np.tile(-w, (len(U), 1))
        return unsteady_residual(disc, disc.solver_state(_to_frame(U, w)), r, v, strong=strong).numpy()

    ref = evaluate(np.zeros(3), False)
    np.testing.assert_allclose(evaluate(W, False), _to_frame(ref, W), rtol=0, atol=1e-11 * np.abs(ref).max())
    if disc.viscous:  # the strong rows are those of the wall frame, except Dirichlet rows, which hold the state itself
        free = np.ones(len(U), dtype=bool)
        free[disc.strong_nodes] = False
        a, b = evaluate(np.zeros(3), True), evaluate(W, True)
        np.testing.assert_allclose(b[free], _to_frame(a, W)[free], rtol=0, atol=1e-11 * np.abs(a).max())
        wall = disc.wall_nodes
        np.testing.assert_allclose(b[wall, 1:4], a[wall, 1:4], rtol=0, atol=1e-13)  # u - u_w
        # energy of adiabatic walls: the work of the reaction makes it the row of an observer on the wall
        ad = wall[disc._strong_rows[wall, 4] == 0]
        np.testing.assert_allclose(b[ad, 4], a[ad, 4], rtol=0, atol=1e-11 * np.abs(a).max())


@pytest.mark.parametrize("name", ["euler", "euler-yzbeta", "euler-pressure-primitive", "ns-yzbeta",
                                  "rans-pressure-primitive", "rans-everything"])
def test_mass_matrix(name, device):
    disc = base._disc(name, device)
    X = disc.solver_state(base._state(disc.mesh.coords))
    v = _random((disc.mesh.n_nodes, 6)) * np.abs(X.numpy()).mean(axis=0)
    D = disc.time_matrix(X)
    dU = v if D is None else np.einsum("nij,nj->ni", D.numpy(), v)
    for strong in (True, False):
        Mv = np.einsum("nimj,mj->ni", _dense(mass_matrix(disc, X, strong)), v)
        h = 1e-6
        R = [unsteady_residual(disc, X, wp.array(s * h * dU, dtype=vec6d, device=device), strong=strong).numpy()
             for s in (1, -1)]
        fd = (R[0] - R[1]) / (2 * h)
        err = np.abs(Mv - fd).max(axis=0) / np.abs(fd).max(axis=0)
        print(f"{name} strong={strong}: {err.max():.1e}")
        assert err.max() < 1e-7
    # total mass: the Galerkin and SUPG weights add up to one over the nodes
    if disc.variables == "conservative" and not disc.settings.shock_capturing:
        M = _dense(mass_matrix(disc, X, False)).sum(axis=(0, 2))
        np.testing.assert_allclose(M, disc.volumes.numpy().sum() * np.eye(6), atol=1e-12)


def test_rotation_correction(device):
    """The material derivative of the strain rate would lack its unsteady part: refused."""
    base.CASES["rc"] = ("rans", base.SAModel(rc=True), dict(sc_method="pressure", variables="primitive"))
    try:
        disc = base._disc("rc", device)
    finally:
        del base.CASES["rc"]
    X = disc.solver_state(base._state(disc.mesh.coords))
    for f in (unsteady_residual, mass_matrix):
        with pytest.raises(ValueError, match="without RC"):
            f(disc, X)


def test_needs_the_full_wall_energy_equation(cpu_device):
    base.CASES["diffusive"] = DIFFUSIVE
    try:
        disc = base._disc("diffusive", cpu_device)
    finally:
        del base.CASES["diffusive"]
    X = disc.solver_state(base._state(disc.mesh.coords))
    for f in (unsteady_residual, mass_matrix):
        with pytest.raises(ValueError, match="wall_energy"):
            f(disc, X)


def test_velocity_product(device):
    """Fourth-order differences against a much smaller step."""
    disc = base._disc("rans-pressure-primitive", device)
    X = disc.solver_state(base._state(disc.mesh.coords))
    w = _random((disc.mesh.n_nodes, 3))
    d = residual_velocity_product(disc, X, 7.0 * w)
    ref = residual_velocity_product(disc, X, w, step=1e-5)
    np.testing.assert_allclose(d / 7.0, ref, rtol=0, atol=1e-8 * np.abs(ref).max())
    np.testing.assert_array_equal(residual_velocity_product(disc, X, 0 * w), 0.0)


def test_partitioned(device):
    """Residual, velocity product and mass matrix of a partitioned mesh equal the serial ones."""
    eq, model, st = base.CASES["rans-pressure-primitive"]
    m = box_mesh("mixed", 4, perturb=0.2, seed=3)
    kw = dict(freestream=base.FS, gas=base.GAS, turbulence=model, settings=EulerSettings(**st),
              bcs={mk.name: k for mk, k in zip(m.markers, base.WALL_BCS)}, wall_temperature=1.2)
    serial = RANSDiscretization(m, device=device, **kw)
    dist = DistributedDiscretization(partition_mesh(m, 3, overlap=2), rans_factory(m, device, **kw), [device])
    X = serial.solver_state(base._state(m.coords)).numpy()
    r = 0.1 * _random(X.shape)
    w = 0.1 * _random(m.coords.shape, 2)
    a = unsteady_residual(serial, wp.array(X, dtype=vec6d, device=device), wp.array(r, dtype=vec6d, device=device), w,
                          m.coords + 0.01 * w).numpy()
    b = unsteady_residual(dist, dist.from_global(X), dist.from_global(r), w, m.coords + 0.01 * w).numpy()
    np.testing.assert_allclose(b, a, rtol=0, atol=1e-12 * np.abs(a).max())
    a = residual_velocity_product(serial, wp.array(X, dtype=vec6d, device=device), w)
    np.testing.assert_allclose(residual_velocity_product(dist, dist.from_global(X), w), a, rtol=0,
                               atol=1e-11 * np.abs(a).max())
    Mv = np.einsum("nimj,mj->ni", _dense(mass_matrix(serial, wp.array(X, dtype=vec6d, device=device))), r)
    z = dist.layout.zeros()
    mass_matrix(dist, dist.from_global(X)).matvec(dist.from_global(r), z, z, 1.0, 0.0)
    np.testing.assert_allclose(z.numpy(), Mv, rtol=0, atol=1e-12 * np.abs(Mv).max())


def test_travelling_wave(device):
    """An exact unsteady solution on a deforming mesh: the residual away from the boundary falls with the mesh size.

    A density wave carried by a uniform flow. Its rate at the nodes includes the motion of the nodes, so an error in any
    of the new terms would leave a residual that does not vanish.
    """
    u, kw = np.array([0.5, 0.1, -0.2]), np.array([3.0, 2.0, 1.0])

    def solution(x, t):
        ph = (x - u * t) @ kw
        rho, drho = 1.0 + 0.2 * np.sin(ph), 0.2 * np.cos(ph)
        U = base.primitive_to_conservative(rho, np.tile(u, (len(x), 1)), np.full(len(x), 1 / 1.4), np.zeros(len(x)))
        return U, drho[:, None] * np.concatenate([[1.0], u, [0.5 * u @ u, 0.0]])  # state, dU/d(phase)

    err = []
    for n in (4, 8):
        m = box_mesh("mixed", n)
        x = m.coords
        w = 0.4 * np.stack([np.sin(2 * x[:, 1]), np.cos(3 * x[:, 0]), x[:, 0] * x[:, 2]], axis=1)
        disc = base.EulerDiscretization(m, base.FS, {mk.name: "farfield" for mk in m.markers},
                                        EulerSettings(shock_capturing=False), device)
        U, dU = solution(x, 0.0)
        rate = dU * ((w - u) @ kw)[:, None]
        inner = np.ones(m.n_nodes, dtype=bool)
        inner[m.boundary_nodes()] = False
        X = disc.solver_state(U)

        def size(r, v):
            R = unsteady_residual(disc, X, r, v).numpy() / disc.volumes.numpy()[:, None]
            return np.sqrt(np.mean(np.sum(R[inner] ** 2, axis=1)))

        full = size(wp.array(rate, dtype=vec6d, device=device), w)
        err.append(full)
        at_rest, no_rate = size(wp.array(rate, dtype=vec6d, device=device), None), size(None, w)
    print(f"residuals {err}, without the velocity {at_rest:.2f}, without the rate {no_rate:.2f}")
    assert err[0] / err[1] > 1.8
    assert err[1] < 0.15 * min(at_rest, no_rate)
