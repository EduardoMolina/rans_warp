"""Tests of the SA-neg source term and its linearization (milestone M6)."""

import numpy as np
import pytest
import warp as wp

from rans_warp.physics import sa_neg as sa
from rans_warp.physics.gas import primitive_to_conservative
from rans_warp.types import mat36d, vec6d

C_MU = 0.7 / 1.0e4


@wp.kernel
def _eval_kernel(U: wp.array(dtype=vec6d), G: wp.array(dtype=mat36d), d: wp.array(dtype=wp.float64),
                 mu: wp.array(dtype=wp.float64), dU: wp.array(dtype=vec6d), dG: wp.array(dtype=mat36d),
                 dmu: wp.array(dtype=wp.float64), c_mu: wp.float64, ft2: int, S: wp.array(dtype=wp.float64),
                 dS: wp.array(dtype=wp.float64), S0: wp.array(dtype=wp.float64)):
    i = wp.tid()
    r = sa.sa_source_tangent(U[i], G[i], d[i], mu[i], dU[i], dG[i], dmu[i], c_mu, ft2)
    S[i] = r[0]
    dS[i] = r[1]
    S0[i] = sa.sa_source(U[i], G[i], d[i], mu[i], c_mu, ft2)


def _evaluate(U, G, d, mu, dU, dG, dmu, ft2=True, device="cpu"):
    m = len(U)
    out = [wp.zeros(m, dtype=wp.float64, device=device) for _ in range(3)]
    arr = lambda a, t: wp.array(a, dtype=t, device=device)  # noqa: E731
    wp.launch(_eval_kernel, dim=m, inputs=[arr(U, vec6d), arr(G, mat36d), arr(d, wp.float64), arr(mu, wp.float64),
                                           arr(dU, vec6d), arr(dG, mat36d), arr(dmu, wp.float64), wp.float64(C_MU),
                                           int(ft2)], outputs=out, device=device)
    return [o.numpy() for o in out]


def _random(m, seed, nut=(-20.0, 400.0)):
    rng = np.random.default_rng(seed)
    rho = rng.uniform(0.5, 2.0, m)
    U = primitive_to_conservative(rho, rng.uniform(-1, 1, (m, 3)), rng.uniform(0.4, 1.5, m), rng.uniform(*nut, m))
    G = rng.standard_normal((m, 3, 6)) * np.array([1, 1, 1, 1, 1, 50.0])
    d = 10.0 ** rng.uniform(-5, 0, m)  # boundary-layer to outer distances
    mu = rng.uniform(0.7, 1.4, m)
    return U, G, d, mu, rng.standard_normal((m, 6)), rng.standard_normal((m, 3, 6)), rng.standard_normal(m)


def test_constants():
    c = sa.SA_CONSTANTS
    assert c["cw1"] == pytest.approx(0.1355 / 0.41**2 + 1.622 / (2.0 / 3.0))
    assert c["cw1"] == pytest.approx(3.2390678, rel=1e-6)
    with pytest.raises(ValueError):
        sa.SAModel(chi_inf=-1.0)
    with pytest.raises(ValueError):
        sa.SAModel(prandtl_turbulent=0.0)


@pytest.mark.parametrize("ft2", [True, False])
def test_warp_source_matches_numpy(ft2, device):
    U, G, d, mu, dU, dG, dmu = _random(400, seed=1)
    S, _, S0 = _evaluate(U, G, d, mu, dU, dG, dmu, ft2, device)
    ref = sa.sa_source_numpy(U, G, d, mu, C_MU, ft2)
    np.testing.assert_allclose(S, ref, rtol=1e-11, atol=1e-11 * np.max(np.abs(ref)))
    np.testing.assert_array_equal(S, S0)


@pytest.mark.parametrize("ft2", [True, False])
def test_tangent_matches_complex_step(ft2, device):
    U, G, d, mu, dU, dG, dmu = _random(400, seed=2)
    _, dS, _ = _evaluate(U, G, d, mu, dU, dG, dmu, ft2, device)
    h = 1e-30
    cs = sa.sa_source_numpy(U + 1j * h * dU, G + 1j * h * dG, d, mu + 1j * h * dmu, C_MU, ft2).imag / h
    np.testing.assert_allclose(dS, cs, rtol=1e-9, atol=1e-10 * np.max(np.abs(cs)))


def test_both_production_branches_are_sampled():
    """The random states exercise the modified-vorticity branch and both signs of nut."""
    U, G, d, mu, *_ = _random(400, seed=2)
    c = sa.SA_CONSTANTS
    rho, q = U[:, 0], U[:, 5]
    chi = q / mu
    fv1 = chi**3 / (chi**3 + c["cv1"] ** 3)
    Sb = C_MU * q / rho * (1 - chi / (1 + chi * fv1)) / (c["kappa"] ** 2 * d**2)
    u = U[:, 1:4] / rho[:, None]
    Gu = (G[:, :, 1:4] - G[:, :, :1] * u[:, None, :]) / rho[:, None, None]
    Om = np.linalg.norm(np.stack([Gu[:, 1, 2] - Gu[:, 2, 1], Gu[:, 2, 0] - Gu[:, 0, 2], Gu[:, 0, 1] - Gu[:, 1, 0]],
                                 -1), axis=1)
    alt = (q > 0) & (Sb < -c["cv2"] * Om)
    assert np.count_nonzero(alt) > 10 and np.count_nonzero(q < 0) > 10 and np.count_nonzero((q > 0) & ~alt) > 10


def test_negative_branch_by_hand():
    """nut < 0 with uniform flow: S = rho (cb1 (1 - ct3) Omega nut + c_mu cw1 (nut/d)^2)."""
    c = sa.SA_CONSTANTS
    rho, nut, d, mu, a = 1.2, -0.5, 0.01, 1.1, 0.8
    U = primitive_to_conservative(rho, [0.3, 0.0, 0.0], 0.7, nut)
    G = np.zeros((3, 6))
    G[1, 1] = rho * a  # du/dy = a: Omega = a
    G[1, 4] = U[1] * a  # keep the pressure uniform
    S = sa.sa_source_numpy(U, G, d, mu, C_MU)
    expected = rho * (c["cb1"] * (1 - c["ct3"]) * a * nut + C_MU * c["cw1"] * (nut / d) ** 2)
    assert S == pytest.approx(expected, rel=1e-13)
    Sw, _, _ = _evaluate(U[None], G[None], np.array([d]), np.array([mu]), np.zeros((1, 6)), np.zeros((1, 3, 6)),
                         np.zeros(1))
    assert Sw[0] == pytest.approx(expected, rel=1e-13)


def test_zero_nut_gives_zero_source():
    """At nut = 0 with no nut gradient every term vanishes (the wall value)."""
    U, G, d, mu, *_ = _random(20, seed=4)
    U[:, 5] = 0.0
    G[:, :, 5] = 0.0
    np.testing.assert_allclose(sa.sa_source_numpy(U, G, d, mu, C_MU), 0.0, atol=1e-14)


def test_log_layer_equilibrium():
    """Log layer: nut = kappa u_tau y, Omega = u_tau/(kappa y), constant density.

    Production, destruction and the cb2 term sum to minus the conservative
    diffusion term, which lives in the flux:
    S = -(c_mu/sigma) rho |grad nut|^2 = -rho kappa^2 u_tau^2 / (sigma c_mu)
    (nut in units of nu_inf, nut_dim = c_mu nut) when f_v2 = f_t2 = 0. At
    chi ~ 200, f_t2 vanishes and f_v2 ~ 0.005 gives S~ = Omega (1 + f_v2) and
    r = 1/(1 + f_v2), which the expected value includes.
    """
    c = sa.SA_CONSTANTS
    u_tau, y, mu, rho, c_mu = 0.05, 0.1, 1.0, 1.0, 1e-5
    nut = c["kappa"] * u_tau * y / c_mu
    U = primitive_to_conservative(rho, [0.5, 0.0, 0.0], 0.7, nut)
    assert U[5] / mu > 100.0
    G = np.zeros((3, 6))
    G[1, 1] = rho * u_tau / (c["kappa"] * y)
    G[1, 4] = U[1] * G[1, 1]
    G[1, 5] = rho * c["kappa"] * u_tau / c_mu
    S = sa.sa_source_numpy(U, G, y, mu, c_mu)
    chi = U[5] / mu
    fv1 = chi**3 / (chi**3 + c["cv1"] ** 3)
    fv2 = 1.0 - chi / (1.0 + chi * fv1)
    r = 1.0 / (1.0 + fv2)
    g = r + c["cw2"] * (r**6 - r)
    fw = g * ((1 + c["cw3"] ** 6) / (g**6 + c["cw3"] ** 6)) ** (1 / 6)
    scale = rho * c["kappa"] ** 2 * u_tau**2 / c_mu  # = rho c_mu |grad nut|^2
    expected = (rho * c["cb1"] * (1 + fv2) * u_tau**2 / c_mu - scale * c["cw1"] * fw
                + scale * c["cb2"] / c["sigma"])
    assert S == pytest.approx(expected, rel=1e-12)
    assert S == pytest.approx(-scale / c["sigma"], rel=5e-2)
