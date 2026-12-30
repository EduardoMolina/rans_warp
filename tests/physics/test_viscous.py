"""Tests of the viscous flux functions (milestone M5)."""

import numpy as np
import pytest
import warp as wp

from rans_warp.physics import viscous as vis
from rans_warp.physics.gas import GAMMA, primitive_to_conservative
from rans_warp.physics.sa_neg import SAModel
from rans_warp.physics.variables import prim_from_cons, prim_second, prim_tangent
from rans_warp.types import mat36d, vec6d

MACH = 0.6
GASES = [vis.ViscousGas(reynolds=50.0), vis.ViscousGas(reynolds=20.0, prandtl=0.9, viscosity_law="constant")]
# (gas, turbulence model): laminar and SA RANS
MODELS = [(GASES[0], None), (GASES[1], None), (GASES[0], SAModel()), (GASES[1], SAModel(prandtl_turbulent=0.8)),
          (GASES[0], SAModel(qcr2000=True)), (GASES[1], SAModel(rc=True, qcr2000=True))]
MODEL_IDS = ["sutherland", "constant", "sa-sutherland", "sa-constant", "qcr-sutherland", "rc-qcr-constant"]


@wp.kernel
def _eval_kernel(U: wp.array(dtype=vec6d), G: wp.array(dtype=mat36d), dU: wp.array(dtype=vec6d),
                 dG: wp.array(dtype=mat36d), vp: vis.ViscousParams,
                 F: wp.array(dtype=mat36d), dF: wp.array(dtype=mat36d), mu: wp.array(dtype=wp.float64),
                 dmu: wp.array(dtype=wp.float64)):
    i = wp.tid()
    F[i] = vis.viscous_flux(U[i], G[i], vp)
    dF[i] = vis.viscous_flux_tangent(U[i], G[i], dU[i], dG[i], vp)
    T = U[i][0] + wp.float64(0.5)  # any positive temperature
    mu[i] = vis.viscosity(T, vp.law, vp.S)
    dmu[i] = vis.viscosity_dT(T, vp.law, vp.S)


def _evaluate(gas, U, G, dU, dG, device="cpu", turbulence=None):
    m = len(U)
    out = [wp.zeros(m, dtype=t, device=device) for t in (mat36d, mat36d, wp.float64, wp.float64)]
    wp.launch(_eval_kernel, dim=m,
              inputs=[wp.array(U, dtype=vec6d, device=device), wp.array(G, dtype=mat36d, device=device),
                      wp.array(dU, dtype=vec6d, device=device), wp.array(dG, dtype=mat36d, device=device),
                      vis.viscous_params(gas, MACH, turbulence)],
              outputs=out, device=device)
    return [o.numpy() for o in out]


def _random(m, seed=0, nut=(0.0, 2.0)):
    rng = np.random.default_rng(seed)
    U = primitive_to_conservative(rng.uniform(0.5, 2.0, m), rng.uniform(-1, 1, (m, 3)), rng.uniform(0.4, 1.5, m),
                                  rng.uniform(*nut, m))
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


@pytest.mark.parametrize("gas,turb", MODELS, ids=MODEL_IDS)
def test_warp_flux_matches_numpy(gas, turb, device):
    U, G, dU, dG = _random(60, seed=1, nut=(-30.0, 300.0) if turb else (0.0, 2.0))
    F, _, _, _ = _evaluate(gas, U, G, dU, dG, device, turb)
    np.testing.assert_allclose(F, vis.viscous_flux_numpy(U, G, gas, MACH, turb), rtol=1e-12, atol=1e-14)
    if turb is None:
        assert np.all(F[:, :, 5] == 0.0)


@pytest.mark.parametrize("gas,turb", MODELS, ids=MODEL_IDS)
def test_tangent_matches_complex_step(gas, turb, device):
    U, G, dU, dG = _random(60, seed=2, nut=(-30.0, 300.0) if turb else (0.0, 2.0))
    _, dF, _, _ = _evaluate(gas, U, G, dU, dG, device, turb)
    h = 1e-30
    cs = vis.viscous_flux_numpy(U + 1j * h * dU, G + 1j * h * dG, gas, MACH, turb).imag / h
    np.testing.assert_allclose(dF, cs, rtol=1e-11, atol=1e-13)


def test_eddy_viscosity_in_flux():
    """Simple shear with rho nut > 0: the stress uses mu + mu_t, the SA flux (mu + rho nut) grad nut / sigma."""
    gas = vis.ViscousGas(reynolds=10.0, viscosity_law="constant")
    turb = SAModel()
    c_mu, _ = gas.coefficients(MACH)
    rho, a, chi = 1.0, 0.7, 20.0
    U = primitive_to_conservative(rho, [0.0, 0, 0], 1 / GAMMA, chi)
    G = np.zeros((3, 6))
    G[1, 1] = rho * a
    G[2, 5] = 2.0  # d(rho nut)/dz
    F = vis.viscous_flux_numpy(U, G, gas, MACH, turb)
    fv1 = chi**3 / (chi**3 + 7.1**3)
    assert F[1, 1] == pytest.approx(c_mu * (1.0 + chi * fv1) * a)
    assert F[2, 5] == pytest.approx(c_mu * 1.5 * (1.0 + chi) * 2.0)
    U[5] = -chi  # negative nut: no eddy viscosity, f_n < 1
    F = vis.viscous_flux_numpy(U, G, gas, MACH, turb)
    assert F[1, 1] == pytest.approx(c_mu * a)
    fn = (16.0 - chi**3) / (16.0 + chi**3)
    assert F[2, 5] == pytest.approx(c_mu * 1.5 * (1.0 - chi * fn) * 2.0)


def test_viscosity_law():
    gas = GASES[0]
    U, G, dU, dG = _random(10, seed=3)
    _, _, mu, dmu = _evaluate(gas, U, G, dU, dG)
    T = U[:, 0] + 0.5
    np.testing.assert_allclose(mu, gas.viscosity(T), rtol=1e-14)
    np.testing.assert_allclose(dmu, gas.viscosity(T + 1e-30j).imag / 1e-30, rtol=1e-12)
    _, _, mu0, dmu0 = _evaluate(GASES[1], U, G, dU, dG)
    assert np.all(mu0 == 1.0) and np.all(dmu0 == 0.0)


def test_qcr2000_simple_shear():
    """u = (a y, 0, 0): QCR2000 adds normal stresses -/+ 2 c_cr1 mu_t a to tau_xx/tau_yy, tau_xy unchanged."""
    gas = vis.ViscousGas(reynolds=10.0, viscosity_law="constant")
    c_mu, _ = gas.coefficients(MACH)
    rho, a, chi = 1.0, 0.7, 20.0
    U = primitive_to_conservative(rho, [0.0, 0, 0], 1 / GAMMA, chi)
    G = np.zeros((3, 6))
    G[1, 1] = rho * a
    base = vis.viscous_flux_numpy(U, G, gas, MACH, SAModel())
    F = vis.viscous_flux_numpy(U, G, gas, MACH, SAModel(qcr2000=True))
    mut = chi * chi**3 / (chi**3 + 7.1**3)
    dF = F - base
    assert dF[0, 1] == pytest.approx(-2 * 0.3 * c_mu * mut * a)  # tau_xx
    assert dF[1, 2] == pytest.approx(2 * 0.3 * c_mu * mut * a)  # tau_yy
    dF[0, 1] = dF[1, 2] = 0.0
    np.testing.assert_allclose(dF, 0.0, atol=1e-15)
    # no eddy viscosity (nut < 0): no QCR stress
    U[5] = -chi
    np.testing.assert_array_equal(vis.viscous_flux_numpy(U, G, gas, MACH, SAModel(qcr2000=True)),
                                  vis.viscous_flux_numpy(U, G, gas, MACH, SAModel()))


def test_qcr2000_zero_gradient(device):
    """No velocity gradient: QCR2000 is inactive and finite (O = 0)."""
    gas = GASES[0]
    U, G, dU, dG = _random(5, seed=9, nut=(5.0, 50.0))
    G[:, :, 1:4] = G[:, :, :1] * (U[:, None, 1:4] / U[:, None, :1])  # grad(rho u) = u grad(rho): grad u = 0
    F, dF, _, _ = _evaluate(gas, U, G, dU, dG, device, SAModel(qcr2000=True))
    F0, _, _, _ = _evaluate(gas, U, G, dU, dG, device, SAModel())
    np.testing.assert_allclose(F, F0, rtol=1e-13, atol=1e-15)
    assert np.all(np.isfinite(dF))


@wp.kernel
def _partials_kernel(U: wp.array(dtype=vec6d), G: wp.array(dtype=mat36d), dU: wp.array(dtype=vec6d),
                     dG: wp.array(dtype=mat36d), vp: vis.ViscousParams, dF: wp.array(dtype=mat36d)):
    i = wp.tid()
    Q = prim_from_cons(U[i])
    GQ = mat36d()
    for j in range(3):
        GQ[j] = prim_tangent(U[i], G[i][j])
    s = vis.viscous_point(Q, GQ, U[i][5], vp)
    d = vis.viscous_flux_dstate(s, prim_tangent(U[i], dU[i]), dU[i][5])
    for k in range(3):  # change of the primitive gradient, by that of the conservative gradient and of the state
        d += vis.viscous_flux_dgradient(s, prim_tangent(U[i], dG[i][k]) + prim_second(U[i], G[i][k], dU[i]), k, vp.qcr)
    dF[i] = d


@pytest.mark.parametrize("gas,turb", MODELS, ids=MODEL_IDS)
def test_partial_derivatives_add_up_to_the_tangent(gas, turb, device):
    """By the primitive state and by each primitive gradient, combined along a random direction."""
    U, G, dU, dG = _random(60, seed=7, nut=(-30.0, 300.0) if turb else (0.0, 2.0))
    _, ref, _, _ = _evaluate(gas, U, G, dU, dG, device, turb)
    dF = wp.empty(len(U), dtype=mat36d, device=device)
    wp.launch(_partials_kernel, dim=len(U),
              inputs=[wp.array(a, dtype=t, device=device) for a, t in ((U, vec6d), (G, mat36d), (dU, vec6d), (dG, mat36d))]
              + [vis.viscous_params(gas, MACH, turb)], outputs=[dF], device=device)
    scale = np.abs(ref).max(axis=(1, 2), keepdims=True)
    np.testing.assert_allclose(dF.numpy() / scale, ref / scale, rtol=0, atol=1e-13)
