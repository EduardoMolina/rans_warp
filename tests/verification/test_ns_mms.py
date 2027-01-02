"""Tests of the Navier-Stokes exact and manufactured solutions and of the order of accuracy (milestone M5)."""

import numpy as np
import pytest

from rans_warp.discretization.euler import EulerSettings
from rans_warp.discretization.navier_stokes import NavierStokesDiscretization
from rans_warp.mesh.generators import box_mesh
from rans_warp.physics.gas import GAMMA, FreeStream
from rans_warp.physics.viscous import ViscousGas, viscous_flux_numpy
from rans_warp.solver.ptc import PTCSettings, solve_ptc
from rans_warp.verification.blasius import BLASIUS_FPP0, blasius_cf, blasius_profile
from rans_warp.verification.euler_mms import euler_flux_numpy
from rans_warp.verification.ns_mms import (
    CouetteFlow, NavierStokesManufacturedSolution, couette_convergence_study, ns_convergence_study,
)

KINDS = ["tet", "hex", "prism", "pyramid", "mixed"]
RE100 = NavierStokesManufacturedSolution(gas=ViscousGas(reynolds=100.0))


def test_mms_gradient_and_source():
    ms = NavierStokesManufacturedSolution()
    x = np.random.default_rng(0).random((25, 3))
    h = 1e-30
    cs = np.stack([ms.state(x + 1j * h * e).imag / h for e in np.eye(3)], axis=1)
    np.testing.assert_allclose(ms.state_gradient(x), cs, rtol=1e-13, atol=1e-15)
    # source = divergence of (F - F^v), against central differences
    d = 1e-5
    fd = np.zeros((len(x), 6))
    for j, e in enumerate(np.eye(3)):
        for s in (1, -1):
            xs = x + s * d * e
            fd += s * (euler_flux_numpy(ms.state(xs), e) - ms.viscous_flux(xs)[:, j, :]) / (2 * d)
    np.testing.assert_allclose(ms.source(x), fd, atol=1e-8)


def test_couette_solution_is_exact():
    """Constant pressure, linear velocity, and zero divergence of the viscous flux."""
    flow = CouetteFlow(wall_velocity=0.6, t_lower=1.1, t_upper=0.9)
    gas = ViscousGas(reynolds=7.0, prandtl=flow.prandtl, viscosity_law="constant")
    y = np.linspace(0.0, 1.0, 11)
    x = np.stack([0 * y, y, 0 * y], axis=1)
    U = flow.state(x)
    np.testing.assert_allclose(flow.temperature(y[[0, -1]]), [1.1, 0.9])
    p = (GAMMA - 1) * (U[:, 4] - 0.5 * U[:, 1] ** 2 / U[:, 0])
    np.testing.assert_allclose(p, flow.pressure)
    np.testing.assert_allclose(U[:, 1] / U[:, 0], 0.6 * y, atol=1e-15)

    def Fy(yy):
        xx = np.stack([0 * yy, yy, 0 * yy], axis=1)
        h = 1e-30
        G = np.zeros((len(yy), 3, 6))
        G[:, 1, :] = flow.state(xx + 1j * h * np.array([0, 1, 0])).imag / h
        return viscous_flux_numpy(flow.state(xx), G, gas, 0.5)[:, 1, :]

    d = 1e-4
    div = (Fy(y + d) - Fy(y - d)) / (2 * d)
    np.testing.assert_allclose(div, 0.0, atol=1e-9)
    assert np.allclose(flow.state(x[:, [0, 2, 1]], normal_axis=2), U)


def test_blasius_reference():
    eta = np.array([0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0])
    u = blasius_profile(eta)
    # tabulated f'(eta) (Howarth)
    np.testing.assert_allclose(u[:6], [0.0, 0.32979, 0.62977, 0.84605, 0.99155, 0.99999], atol=2e-5)
    assert u[-1] == 1.0
    np.testing.assert_allclose(blasius_cf(1e4), 2 * BLASIUS_FPP0 / 100.0)


@pytest.mark.parametrize("kind", KINDS)
def test_ns_second_order(kind, cpu_device):
    r = ns_convergence_study(kind, (4, 8), RE100, device=cpu_device)
    assert r.orders[0] > 1.85, r.errors


@pytest.mark.parametrize("kind,axis", [("hex", 1), ("prism", 2), ("tet", 1), ("pyramid", 1)])
def test_couette_second_order(kind, axis, cpu_device):
    r = couette_convergence_study(kind, (4, 8, 16), normal_axis=axis, device=cpu_device)
    assert np.all(r.orders > 1.55), (r.errors, r.orders)
    assert r.errors[-1] < 3e-5


def test_couette_validation():
    with pytest.raises(ValueError):
        couette_convergence_study("mixed")
    with pytest.raises(ValueError):
        couette_convergence_study("hex", normal_axis=0)


@pytest.mark.slow
@pytest.mark.parametrize("kind", KINDS)
def test_ns_second_order_three_meshes(kind, cpu_device):
    r = ns_convergence_study(kind, (4, 8, 16), RE100, device=cpu_device)
    assert np.all(r.orders > 1.85), r.errors


@pytest.mark.parametrize("kind", ["tet", "hex", "mixed"])
def test_ns_second_order_primitive(kind, cpu_device):
    r = ns_convergence_study(kind, (4, 8), RE100, device=cpu_device, variables="primitive")
    assert r.orders[0] > 1.85, r.errors


@pytest.mark.parametrize("kind,axis", [("hex", 1), ("tet", 1)])
def test_couette_second_order_primitive(kind, axis, cpu_device):
    r = couette_convergence_study(kind, (4, 8, 16), normal_axis=axis, device=cpu_device, variables="primitive")
    assert np.all(r.orders > 1.55), (r.errors, r.orders)
    assert r.errors[-1] < 3e-5


class _AdiabaticWallSolution(NavierStokesManufacturedSolution):
    """Manufactured solution with u = 0 and dT/dy = 0 on the plane y = 0, and p, T varying along it."""

    def _temperature(self, x):
        a, (X, Y, Z) = self.amplitude, x.T
        c, s = np.cos(1.1 * X + 0.3), np.sin(1.1 * X + 0.3)
        T = 1.0 + a * c * (1.0 + Y**2) + a * np.cos(2.0 * Z)
        return T, np.stack([-1.1 * a * s * (1.0 + Y**2), 2.0 * a * Y * c, -2.0 * a * np.sin(2.0 * Z)], 1)

    def primitive(self, x):
        a, (X, Y, Z) = self.amplitude, x.T
        nut, p = super().primitive(x)[3], super().primitive(x)[2]
        vel = np.stack([self.mach * (2.0 * Y - Y**2), a * Y**2 * np.sin(0.8 * X), a * Y * np.cos(0.9 * X + Z)], 1)
        return self.gamma * p / self._temperature(x)[0], vel, p, nut

    def primitive_gradient(self, x):
        a, (X, Y, Z) = self.amplitude, x.T
        _, _, gp, gn = super().primitive_gradient(x)
        p, (T, gT), zero = super().primitive(x)[2], self._temperature(x), 0.0 * X
        grho = self.gamma * (gp / T[:, None] - (p / T**2)[:, None] * gT)
        gu = np.stack([zero, self.mach * (2.0 - 2.0 * Y), zero], 1)
        gv = np.stack([0.8 * a * Y**2 * np.cos(0.8 * X), 2.0 * a * Y * np.sin(0.8 * X), zero], 1)
        c, s = np.cos(0.9 * X + Z), np.sin(0.9 * X + Z)
        gw = np.stack([-0.9 * a * Y * s, a * c, -a * Y * s], 1)
        return grho, np.stack([gu, gv, gw], axis=2), gp, gn


@pytest.mark.parametrize("wall_energy", ["full", "diffusive"])
@pytest.mark.parametrize("kind", ["hex", "prism"])
def test_adiabatic_wall_second_order(kind, wall_energy, cpu_device):
    """Both energy equations of adiabatic wall nodes keep second order, for the field and the wall temperature."""
    ms = _AdiabaticWallSolution(gas=ViscousGas(reynolds=100.0))
    x0, h = np.random.default_rng(0).random((5, 3)), 1e-30
    for j in range(3):  # the gradient belongs to the state
        xc = x0.astype(complex)
        xc[:, j] += 1j * h
        np.testing.assert_allclose(ms.state_gradient(x0)[:, j], ms.state(xc).imag / h, atol=1e-13)
    errors = []
    for n in (4, 8):
        m = box_mesh(kind, n, perturb=0.1, seed=n)
        wall = next(mk.name for mk in m.markers if np.allclose(m.coords[m.boundary_nodes([mk.name]), 1], 0.0))
        bcs = {mk.name: "no_slip_adiabatic" if mk.name == wall else "dirichlet" for mk in m.markers}
        disc = NavierStokesDiscretization(m, FreeStream(mach=ms.mach), ms.gas, bcs,
                                          EulerSettings(shock_capturing=False, variables="primitive",
                                                        wall_energy=wall_energy), device=cpu_device)
        Ue = ms.state(m.coords)
        disc.set_boundary_state(Ue)
        disc.set_source(ms.source)
        res = solve_ptc(disc, disc.freestream_state(), PTCSettings(linear_tol=1e-4))
        assert res.converged
        vol, w = disc.volumes.numpy(), m.boundary_nodes([wall])
        d = disc.conservative(res.U) - Ue
        T = res.U.numpy()[w, 4] - ms._temperature(m.coords[w])[0]
        errors.append([np.sqrt(vol @ np.sum(d[:, :5] ** 2, 1) / vol.sum()), np.sqrt(np.mean(T**2))])
    orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    print(f"{kind} {wall_energy}: errors (field, wall temperature) {errors}, orders {orders.tolist()}")
    # 2.4 to 2.9; without the body source in the reduced rows 1.9 here and 1.3 on the next mesh
    assert np.all(orders[-1] > 2.0), (errors, orders)


@pytest.mark.parametrize("kind", ["tet", "hex", "mixed"])
def test_ns_second_order_in_r134a(kind, cpu_device):
    gas = ViscousGas(reynolds=100.0, prandtl=0.683, sutherland_temperature=243.37)
    r = ns_convergence_study(kind, (4, 8), NavierStokesManufacturedSolution(gas=gas, gamma=1.113), device=cpu_device, variables="primitive")
    assert r.orders[0] > 1.85, r.errors


def test_couette_in_r134a(cpu_device):
    """Exact solution with the recovery temperature of this gas, which an error in the heat conduction would change."""
    flow = CouetteFlow(wall_velocity=0.5, gamma=1.113, prandtl=0.683, pressure=1.0 / 1.113)
    r = couette_convergence_study("hex", (4, 8, 16), flow=flow, device=cpu_device, variables="primitive")
    assert np.all(r.orders > 1.55), (r.errors, r.orders)
    # the largest error is that of rho E, which is p / (gamma - 1) at rest: 4.4 times that of air
    assert r.errors[-1] < 1e-5 * flow.pressure / (flow.gamma - 1.0)
