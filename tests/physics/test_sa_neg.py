"""Tests of the SA-neg source term and its linearization (milestone M6), with and without RC."""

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
                 dmu: wp.array(dtype=wp.float64), c_mu: wp.float64, ft2: int, rc: int,
                 gS: wp.array2d(dtype=wp.mat33d), S: wp.array(dtype=wp.float64),
                 dS: wp.array(dtype=wp.float64), S0: wp.array(dtype=wp.float64)):
    i = wp.tid()
    r = sa.sa_source_tangent(U[i], G[i], d[i], mu[i], dU[i], dG[i], dmu[i], c_mu, ft2, rc, gS[i, 0], gS[i, 1],
                             gS[i, 2])
    S[i] = r[0]
    dS[i] = r[1]
    S0[i] = sa.sa_source(U[i], G[i], d[i], mu[i], c_mu, ft2, rc, gS[i, 0], gS[i, 1], gS[i, 2])


def _evaluate(U, G, d, mu, dU, dG, dmu, ft2=True, device="cpu", gS=None):
    m = len(U)
    out = [wp.zeros(m, dtype=wp.float64, device=device) for _ in range(3)]
    arr = lambda a, t: wp.array(a, dtype=t, device=device)  # noqa: E731
    rc = gS is not None
    gS = np.zeros((m, 3, 3, 3)) if gS is None else gS
    wp.launch(_eval_kernel, dim=m, inputs=[arr(U, vec6d), arr(G, mat36d), arr(d, wp.float64), arr(mu, wp.float64),
                                           arr(dU, vec6d), arr(dG, mat36d), arr(dmu, wp.float64), wp.float64(C_MU),
                                           int(ft2), int(rc), arr(gS, wp.mat33d)], outputs=out, device=device)
    return [o.numpy() for o in out]


def _strain_gradient(m, seed):
    """Random symmetric dS_ij/dx_k, shape (m, 3, 3, 3) indexed [k, i, j]."""
    g = np.random.default_rng(seed).standard_normal((m, 3, 3, 3)) * 3.0
    return 0.5 * (g + np.swapaxes(g, -1, -2))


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


VARIANTS = [(True, False), (False, False), (True, True), (False, True)]
VARIANT_IDS = ["sa-neg", "noft2", "rc", "noft2-rc"]


@pytest.mark.parametrize("ft2,rc", VARIANTS, ids=VARIANT_IDS)
def test_warp_source_matches_numpy(ft2, rc, device):
    U, G, d, mu, dU, dG, dmu = _random(400, seed=1)
    gS = _strain_gradient(400, 5) if rc else None
    S, _, S0 = _evaluate(U, G, d, mu, dU, dG, dmu, ft2, device, gS)
    ref = sa.sa_source_numpy(U, G, d, mu, C_MU, ft2, gS)
    np.testing.assert_allclose(S, ref, rtol=1e-11, atol=1e-11 * np.max(np.abs(ref)))
    # the same source with and without its tangent: bitwise on the CPU; a GPU fuses multiply-adds differently in the two
    np.testing.assert_allclose(S, S0, rtol=0.0 if device.is_cpu else 1e-13, atol=0.0)
    if rc:  # the correction changes the source at many points
        base = sa.sa_source_numpy(U, G, d, mu, C_MU, ft2)
        assert np.count_nonzero(np.abs(ref - base) > 1e-2 * np.abs(base)) > 50


@pytest.mark.parametrize("ft2,rc", VARIANTS, ids=VARIANT_IDS)
def test_tangent_matches_complex_step(ft2, rc, device):
    """Exact derivative along (dU, dG, dmu); with RC the strain-rate gradient is held fixed."""
    U, G, d, mu, dU, dG, dmu = _random(400, seed=2)
    gS = _strain_gradient(400, 6) if rc else None
    _, dS, _ = _evaluate(U, G, d, mu, dU, dG, dmu, ft2, device, gS)
    h = 1e-30
    cs = sa.sa_source_numpy(U + 1j * h * dU, G + 1j * h * dG, d, mu + 1j * h * dmu, C_MU, ft2, gS).imag / h
    np.testing.assert_allclose(dS, cs, rtol=1e-9, atol=1e-10 * np.max(np.abs(cs)))


def _fr1(Gu, u=np.zeros(3), gS=np.zeros((3, 3, 3))):
    return float(sa.sa_rotation_function_numpy(np.asarray(Gu, float), np.asarray(u, float), gS))


def test_rotation_function_limits():
    """f_r1 = 1 in uniform flow and plane shear, -1 in solid-body rotation, 3 in irrotational strain."""
    a = 0.8
    assert _fr1(np.zeros((3, 3))) == 1.0
    shear = np.zeros((3, 3))
    shear[1, 0] = a  # du/dy: S = omega
    assert _fr1(shear) == pytest.approx(1.0, abs=1e-15)
    rotation = np.zeros((3, 3))
    rotation[1, 0], rotation[0, 1] = -a, a  # u = (-a y, a x): S = 0
    assert _fr1(rotation) == pytest.approx(-1.0, abs=1e-15)
    strain = np.diag([a, -a, 0.0])  # u = (a x, -a y): omega = 0, r* infinite
    assert _fr1(strain) == pytest.approx(3.0, abs=1e-15)


@pytest.mark.parametrize("n", [0.5, -0.5, -2.0, -3.0])
def test_rotation_function_on_swirl(n):
    """Swirl u_theta = c r^n: f_r1 from the 3-D formula against the polar-coordinate form.

    The principal strain axes turn with the fluid at u_theta/r, so
    r~ = (u_theta/r) omega_z S^2 / D^4 and r* = S/|omega_z| with
    omega_z = c (n + 1) r^(n-1), S = c |n - 1| r^(n-1). r~ > 0 (f_r1 < 2r*/(1 + r*))
    where the angular momentum grows outwards (n > -1, stabilizing curvature)
    and r~ < 0 for n < -1 (Rayleigh-unstable).
    """
    c, x0 = 0.7, np.array([0.6, 0.8, 0.0])  # r = 1

    def velocity_gradient(x):  # [j, i] = d_j u_i of u = u_theta(r) (-y, x)/r = c r^(n-1) (-y, x)
        X, Y = x[0], x[1]
        r2 = X * X + Y * Y
        f = c * r2 ** ((n - 1) / 2)
        df = c * (n - 1) * r2 ** ((n - 3) / 2)  # (1/r) d f/dr
        G = np.zeros((3, 3), dtype=np.result_type(x, float))
        G[0, 0], G[0, 1] = -Y * df * X, f + X * df * X
        G[1, 0], G[1, 1] = -f - Y * df * Y, X * df * Y
        return G

    h = 1e-30
    gS = np.empty((3, 3, 3))
    for k in range(3):
        xc = x0.astype(complex)
        xc[k] += 1j * h
        Gk = velocity_gradient(xc)
        gS[k] = (0.5 * (Gk + Gk.T)).imag / h
    Gu = velocity_gradient(x0)
    u = c * np.array([-x0[1], x0[0], 0.0])
    om, S = c * (n + 1), c * abs(n - 1)
    D2 = 0.5 * (S * S + om * om)
    rt = c * om * S * S / D2**2
    k = sa.SA_CONSTANTS
    rstar = S / abs(om)
    expected = (1 + k["cr1"]) * 2 * rstar / (1 + rstar) * (1 - k["cr3"] * np.arctan(k["cr2"] * rt)) - k["cr1"]
    assert _fr1(Gu, u, gS) == pytest.approx(expected, rel=1e-12)
    assert np.sign(rt) == np.sign(n + 1)


def test_rc_only_in_positive_branch():
    """nut < 0: the RC correction leaves the source unchanged."""
    U, G, d, mu, *_ = _random(200, seed=7, nut=(-50.0, -1.0))
    gS = _strain_gradient(200, 8)
    np.testing.assert_array_equal(sa.sa_source_numpy(U, G, d, mu, C_MU, True, gS),
                                  sa.sa_source_numpy(U, G, d, mu, C_MU))


@pytest.mark.parametrize("name,rc,qcr,ft2", [
    ("sa-neg", False, False, True), ("SA", False, False, True), ("sa-rc", True, False, True),
    ("sarc", True, False, True), ("SA-neg-RC", True, False, True), ("saqcr", False, True, True),
    ("sa-qcr2000", False, True, True), ("sa-rc-qcr", True, True, True), ("SA-neg-RC-QCR2000", True, True, True),
    ("sa_qcr_rc", True, True, True), ("sarcqcr", True, True, True), ("SA-noft2-RC", True, False, False),
])
def test_model_names(name, rc, qcr, ft2):
    assert sa.parse_model_name(name) == {"rc": rc, "qcr2000": qcr, "ft2": ft2}
    m = sa.SAModel.from_name(name, chi_inf=5.0)
    assert (m.rc, m.qcr2000, m.ft2, m.chi_inf) == (rc, qcr, ft2, 5.0)
    assert sa.parse_model_name(m.name) == sa.parse_model_name(name)


def test_invalid_model_names():
    for bad in ("k-omega", "sa-rcrc", "sa-qcr-qcr2000", "sa-r", "sa-neg-comp", ""):
        with pytest.raises(ValueError):
            sa.parse_model_name(bad)
    with pytest.raises(ValueError):
        sa.SAModel.from_name("sa-rc", rc=False)
    assert sa.SAModel.from_name("sa-rc", rc=True).rc
    assert sa.SAModel().name == "SA-neg" and sa.SAModel(rc=True, qcr2000=True).name == "SA-neg-RC-QCR2000"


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


@wp.kernel
def _partials_kernel(U: wp.array(dtype=vec6d), G: wp.array(dtype=mat36d), d: wp.array(dtype=wp.float64),
                     mu: wp.array(dtype=wp.float64), dU: wp.array(dtype=vec6d), dG: wp.array(dtype=mat36d),
                     dmu: wp.array(dtype=wp.float64), c_mu: wp.float64, ft2: int, rc: int,
                     gS: wp.array2d(dtype=wp.mat33d), dS: wp.array(dtype=wp.float64)):
    i = wp.tid()
    p = sa.sa_source_partials(U[i], G[i], d[i], mu[i], c_mu, ft2, rc, gS[i, 0], gS[i, 1], gS[i, 2])
    ri = wp.float64(1.0) / U[i][0]
    drho = dU[i][0]
    nut = ri * U[i][5]
    dnut = ri * (dU[i][5] - nut * drho)
    out = p.rho * drho + p.nut * dnut + p.mu * dmu[i]
    for c in range(3):
        u = ri * U[i][1 + c]
        du = ri * (dU[i][1 + c] - u * drho)
        out += p.u[c] * du
        for j in range(3):  # d_j u = (d_j(rho u) - u d_j rho) / rho, and its change
            g = ri * (G[i][j, 1 + c] - u * G[i][j, 0])
            out += p.Gu[j, c] * ri * (dG[i][j, 1 + c] - du * G[i][j, 0] - u * dG[i][j, 0] - g * drho)
    for j in range(3):
        g = ri * (G[i][j, 5] - nut * G[i][j, 0])
        out += p.gnu[j] * ri * (dG[i][j, 5] - dnut * G[i][j, 0] - nut * dG[i][j, 0] - g * drho) + p.grho[j] * dG[i][j, 0]
    dS[i] = out


@pytest.mark.parametrize("ft2,rc", VARIANTS, ids=VARIANT_IDS)
def test_partial_derivatives_add_up_to_the_tangent(ft2, rc, device):
    U, G, d, mu, dU, dG, dmu = _random(400, seed=3)
    G[0] = 0.0  # no vorticity: its magnitude has no derivative there, the tangent takes zero
    gS = _strain_gradient(400, 7) if rc else np.zeros((400, 3, 3, 3))
    _, ref, _ = _evaluate(U, G, d, mu, dU, dG, dmu, ft2, device, gS if rc else None)
    out = wp.empty(400, dtype=wp.float64, device=device)
    arr = lambda a, t: wp.array(a, dtype=t, device=device)  # noqa: E731
    wp.launch(_partials_kernel, dim=400, inputs=[arr(U, vec6d), arr(G, mat36d), arr(d, wp.float64), arr(mu, wp.float64),
                                                 arr(dU, vec6d), arr(dG, mat36d), arr(dmu, wp.float64), wp.float64(C_MU),
                                                 int(ft2), int(rc), arr(gS, wp.mat33d)],
              outputs=[out], device=device)
    np.testing.assert_allclose(out.numpy(), ref, rtol=1e-9, atol=1e-13 * np.max(np.abs(ref)))
