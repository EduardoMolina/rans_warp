"""Tests of the Navier-Stokes exact and manufactured solutions and of the order of accuracy (milestone M5)."""

import numpy as np
import pytest

from rans_warp.physics.gas import GAMMA
from rans_warp.physics.viscous import ViscousGas, viscous_flux_numpy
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
