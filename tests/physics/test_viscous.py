"""Tests of the viscous flux functions (milestone M5)."""

import numpy as np
import pytest
import warp as wp

from rans_warp.physics import viscous as vis
from rans_warp.physics.gas import GAMMA, primitive_to_conservative
from rans_warp.types import mat36d, vec6d

MACH = 0.6
GASES = [vis.ViscousGas(reynolds=50.0), vis.ViscousGas(reynolds=20.0, prandtl=0.9, viscosity_law="constant")]


@wp.kernel
def _eval_kernel(U: wp.array(dtype=vec6d), G: wp.array(dtype=mat36d), dU: wp.array(dtype=vec6d),
                 dG: wp.array(dtype=mat36d), c_mu: wp.float64, c_q: wp.float64, law: int, S: wp.float64,
                 F: wp.array(dtype=mat36d), dF: wp.array(dtype=mat36d), mu: wp.array(dtype=wp.float64),
                 dmu: wp.array(dtype=wp.float64)):
    i = wp.tid()
    F[i] = vis.viscous_flux(U[i], G[i], c_mu, c_q, law, S)
    dF[i] = vis.viscous_flux_tangent(U[i], G[i], dU[i], dG[i], c_mu, c_q, law, S)
    T = U[i][0] + wp.float64(0.5)  # any positive temperature
    mu[i] = vis.viscosity(T, law, S)
    dmu[i] = vis.viscosity_dT(T, law, S)


def _evaluate(gas, U, G, dU, dG, device="cpu"):
    m = len(U)
    c_mu, c_q = gas.coefficients(MACH)
    out = [wp.zeros(m, dtype=t, device=device) for t in (mat36d, mat36d, wp.float64, wp.float64)]
    wp.launch(_eval_kernel, dim=m,
              inputs=[wp.array(U, dtype=vec6d, device=device), wp.array(G, dtype=mat36d, device=device),
                      wp.array(dU, dtype=vec6d, device=device), wp.array(dG, dtype=mat36d, device=device),
                      wp.float64(c_mu), wp.float64(c_q), gas.law_id, wp.float64(gas.sutherland_constant)],
              outputs=out, device=device)
    return [o.numpy() for o in out]


def _random(m, seed=0):
    rng = np.random.default_rng(seed)
    U = primitive_to_conservative(rng.uniform(0.5, 2.0, m), rng.uniform(-1, 1, (m, 3)), rng.uniform(0.4, 1.5, m),
                                  rng.uniform(0, 2, m))
    return U, rng.standard_normal((m, 3, 6)), rng.standard_normal((m, 6)), rng.standard_normal((m, 3, 6))


def test_gas_settings():
    g = vis.ViscousGas(reynolds=1e6)
    assert g.law_id == 1 and g.sutherland_constant == pytest.approx(110.4 / 288.15)
    c_mu, c_q = g.coefficients(0.5)
    assert c_mu == pytest.approx(0.5e-6) and c_q == pytest.approx(c_mu / (0.4 * 0.72))
    assert g.viscosity(1.0) == pytest.approx(1.0)  # mu = mu_inf at T_inf
    with pytest.raises(ValueError):
        g.coefficients(0.0)
    for bad in ({"reynolds": -1.0}, {"reynolds": 1.0, "viscosity_law": "power"}, {"reynolds": 1.0, "prandtl": 0.0}):
        with pytest.raises(ValueError):
            vis.ViscousGas(**bad)


def test_simple_shear_and_conduction():
    """u = (a y, 0, 0) at constant temperature, and a pure temperature gradient."""
    gas = vis.ViscousGas(reynolds=10.0, viscosity_law="constant")
    c_mu, c_q = gas.coefficients(MACH)
    rho, a, u0 = 1.3, 0.7, 0.4
    U = primitive_to_conservative(rho, [u0, 0, 0], 1 / GAMMA)
    G = np.zeros((3, 6))
    G[1, 1] = rho * a  # d(rho u)/dy
    G[1, 4] = rho * u0 * a  # d(rho E)/dy = rho u du/dy
    F = vis.viscous_flux_numpy(U, G, gas, MACH)
    expected = np.zeros((3, 6))
    expected[1, 1] = expected[0, 2] = c_mu * a  # tau_xy = tau_yx
    expected[1, 4] = u0 * c_mu * a  # u_i tau_iy
    np.testing.assert_allclose(F, expected, atol=1e-15)
    # temperature gradient at rest: T = gamma p / rho with p varying in z
    U = primitive_to_conservative(rho, [0, 0, 0], 1 / GAMMA)
    G = np.zeros((3, 6))
    G[2, 4] = 0.3 / (GAMMA - 1.0)  # dp/dz = 0.3
    F = vis.viscous_flux_numpy(U, G, gas, MACH)
    np.testing.assert_allclose(F[2, 4], c_q * GAMMA * 0.3 / rho)  # -q_z = c_q mu dT/dz
    assert np.count_nonzero(F) == 1


@pytest.mark.parametrize("gas", GASES, ids=["sutherland", "constant"])
def test_warp_flux_matches_numpy(gas, device):
    U, G, dU, dG = _random(40, seed=1)
    F, _, _, _ = _evaluate(gas, U, G, dU, dG, device)
    np.testing.assert_allclose(F, vis.viscous_flux_numpy(U, G, gas, MACH), rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("gas", GASES, ids=["sutherland", "constant"])
def test_tangent_matches_complex_step(gas, device):
    U, G, dU, dG = _random(40, seed=2)
    _, dF, _, _ = _evaluate(gas, U, G, dU, dG, device)
    h = 1e-30
    cs = vis.viscous_flux_numpy(U + 1j * h * dU, G + 1j * h * dG, gas, MACH).imag / h
    np.testing.assert_allclose(dF, cs, rtol=1e-11, atol=1e-13)


def test_viscosity_law():
    gas = GASES[0]
    U, G, dU, dG = _random(10, seed=3)
    _, _, mu, dmu = _evaluate(gas, U, G, dU, dG)
    T = U[:, 0] + 0.5
    np.testing.assert_allclose(mu, gas.viscosity(T), rtol=1e-14)
    np.testing.assert_allclose(dmu, gas.viscosity(T + 1e-30j).imag / 1e-30, rtol=1e-12)
    _, _, mu0, dmu0 = _evaluate(GASES[1], U, G, dU, dG)
    assert np.all(mu0 == 1.0) and np.all(dmu0 == 0.0)
