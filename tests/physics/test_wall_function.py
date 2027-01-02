"""Tests of the SA law of the wall and of the wall shear stress of the wall function."""

import numpy as np
import pytest
import warp as wp
from scipy.integrate import quad

from rans_warp.physics.sa_neg import SA_CONSTANTS, SAModel
from rans_warp.physics.viscous import ViscousGas, ViscousParams, viscous_params
from rans_warp.physics.wall_function import (
    WallShear, sa_u_plus, sa_u_plus_numpy, sa_wall_factor, sa_y_plus, sa_y_plus_numpy, wall_shear_partials, wall_traction,
    wall_traction_tangent,
)
from rans_warp.types import vec6d

K, C = SA_CONSTANTS["kappa"], SA_CONSTANTS["cv1"] ** 3


def _slope(y):
    chi = K * y
    return (chi**3 + C) / (chi**4 + chi**3 + C)


@wp.kernel
def _law_kernel(x: wp.array(dtype=wp.float64), u: wp.array(dtype=wp.float64), y: wp.array(dtype=wp.float64)):
    i = wp.tid()
    u[i] = sa_u_plus(x[i])
    y[i] = sa_y_plus(x[i])


@wp.kernel
def _factor_kernel(re: wp.array(dtype=wp.float64), g: wp.array(dtype=wp.float64)):
    i = wp.tid()
    g[i] = sa_wall_factor(re[i])


@wp.kernel
def _traction_kernel(Q: wp.array(dtype=vec6d), uw: wp.vec3d, n: wp.vec3d, h: wp.float64, vp: ViscousParams,
                     t: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    t[i] = wall_traction(Q[i], uw, n, h, vp)


@wp.kernel(enable_backward=False)
def _tangent_kernel(Q: wp.array(dtype=vec6d), dQ: wp.array(dtype=vec6d), uw: wp.vec3d, n: wp.vec3d, h: wp.float64,
                    vp: ViscousParams, dt: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    v = wp.vec3d(Q[i][1], Q[i][2], Q[i][3]) - uw
    ut = v - wp.dot(v, n) * n
    sh = WallShear()
    sh = wall_shear_partials(Q[i][0], wp.dot(ut, ut), Q[i][4], h, vp)
    dt[i] = wall_traction_tangent(sh, ut, n, dQ[i])


@pytest.mark.parametrize("y", [0.05, 0.5, 3.0, 11.0, 30.0, 300.0, 1e4])
def test_law_of_the_wall_solves_the_model(y):
    """The closed form is the integral of 1/(1 + chi fv1), the momentum balance with nu_tilde = kappa u_tau y."""
    ref = quad(_slope, 0.0, y, epsabs=1e-13, epsrel=1e-13, limit=500, points=[p for p in (1.0, 10.0, 100.0) if p < y] or None)[0]
    np.testing.assert_allclose(sa_u_plus_numpy(y), ref, rtol=1e-11)


def test_law_of_the_wall_limits():
    np.testing.assert_allclose(sa_u_plus_numpy(1e-2), 1e-2, rtol=1e-9)
    # constant of the logarithmic law of Allmaras, Johnson and Spalart (2012)
    y = 1e7
    np.testing.assert_allclose(sa_u_plus_numpy(y) - np.log(y) / K, 5.0333908790505579, rtol=1e-6)


def test_warp_law_and_inverse(device):
    x = np.concatenate([[0.0], np.logspace(-9, 12, 400)])
    a = wp.array(x, dtype=wp.float64, device=device)
    u, y = wp.zeros_like(a), wp.zeros_like(a)
    wp.launch(_law_kernel, dim=len(x), inputs=[a], outputs=[u, y], device=device)
    u, y = u.numpy(), y.numpy()
    big = x > 1e-3  # the reference loses digits below
    np.testing.assert_allclose(u[big], sa_u_plus_numpy(x[big]), rtol=1e-12)
    np.testing.assert_allclose(u[~big], x[~big], rtol=1e-12)
    # y+ is the root of y+ u+ = Re at every Reynolds number
    assert np.all(np.diff(y) > 0.0)
    np.testing.assert_allclose((y * sa_u_plus_numpy(y))[big], x[big], rtol=1e-11)
    np.testing.assert_allclose(y[~big], np.sqrt(x[~big]), rtol=1e-9)
    np.testing.assert_allclose(sa_y_plus_numpy(x), y, rtol=1e-9)


def test_newton_function_is_convex():
    """d^2(y u+)/dy^2 > 0: Newton's method from an upper bound converges for every Reynolds number."""
    y = np.logspace(-2, 5, 20000)
    chi = K * y
    second = 2.0 + chi**4 * (chi**3 - 2.0 * C) / (chi**3 + C) ** 2  # times (1 + chi fv1)^2
    assert second.min() > 0.01


def test_wall_factor_reverse_mode(device):
    re = np.concatenate([[0.0], np.logspace(-8, 9, 100)])
    a = wp.array(re, dtype=wp.float64, device=device, requires_grad=True)
    g = wp.zeros(len(re), dtype=wp.float64, device=device, requires_grad=True)
    with wp.Tape() as tape:
        wp.launch(_factor_kernel, dim=len(re), inputs=[a], outputs=[g], device=device)
    tape.backward(grads={g: wp.ones_like(g)})
    grad = a.grad.numpy()
    y = sa_y_plus_numpy(re[1:])
    u = sa_u_plus_numpy(y)
    exact = (u - y * _slope(y)) / (u**2 * (u + y * _slope(y)))
    sel = re[1:] > 1.0  # smaller values: the numerator of the reference is round-off
    np.testing.assert_allclose(grad[1:][sel], exact[sel], rtol=1e-10)
    assert grad[0] == 0.0 and np.all(np.isfinite(grad)) and np.all(grad >= 0.0)
    assert g.numpy()[0] == 1.0  # laminar shear stress at rest


NORMAL = np.array([0.36, -0.8, 0.48])
WALL_VELOCITY = np.array([0.02, 0.01, -0.03])


def _traction(Q, h, vp, device, uw=WALL_VELOCITY):
    t = wp.zeros(len(Q), dtype=wp.vec3d, device=device)
    wp.launch(_traction_kernel, dim=len(Q),
              inputs=[wp.array(Q, dtype=vec6d, device=device), wp.vec3d(*uw), wp.vec3d(*NORMAL), wp.float64(h), vp],
              outputs=[t], device=device)
    return t.numpy()


def _states(mach):
    rng = np.random.default_rng(1)
    v = rng.normal(size=(8, 3))
    v *= mach * rng.uniform(0.2, 1.0, (8, 1)) / np.linalg.norm(v, axis=1)[:, None]
    return np.column_stack([rng.uniform(0.5, 1.0, 8), v, rng.uniform(0.8, 1.3, 8), rng.uniform(0, 100, 8)])


@pytest.mark.parametrize("y_level", [1e-6, 1e-4, 1e-2])
@pytest.mark.parametrize("mach", [1e-3, 0.2, 2.5])
def test_traction_tangent(mach, y_level, device):
    """The hand-written derivative equals finite differences from the sublayer to the logarithmic layer."""
    vp = viscous_params(ViscousGas(reynolds=5e6), 0.3, SAModel())
    Q = _states(mach)
    h = 1e-7
    for c in range(6):
        d = np.zeros(6)
        d[c] = mach if 1 <= c <= 3 else 1.0
        fd = (_traction(Q + h * d, y_level, vp, device) - _traction(Q - h * d, y_level, vp, device)) / (2 * h)
        dt = wp.zeros(len(Q), dtype=wp.vec3d, device=device)
        wp.launch(_tangent_kernel, dim=len(Q),
                  inputs=[wp.array(Q, dtype=vec6d, device=device), wp.array(np.tile(d, (len(Q), 1)), dtype=vec6d, device=device),
                          wp.vec3d(*WALL_VELOCITY), wp.vec3d(*NORMAL), wp.float64(y_level), vp], outputs=[dt], device=device)
        scale = np.abs(_traction(Q, y_level, vp, device)).max()
        np.testing.assert_allclose(dt.numpy(), fd, rtol=0, atol=2e-7 * scale)


def test_traction_physics(device):
    model, gas = SAModel(), ViscousGas(reynolds=5e6, viscosity_law="constant")
    vp = viscous_params(gas, 0.1, model)
    c_mu = float(vp.c_mu)
    n = NORMAL / np.linalg.norm(NORMAL)
    Q = _states(1e-4)  # incompressible limit
    ut = Q[:, 1:4] - WALL_VELOCITY * 1e-3
    ut = ut - np.outer(ut @ n, n)
    speed = np.linalg.norm(ut, axis=1)
    for h in (1e-6, 1e-2, 10.0):
        t = _traction(Q, h, vp, device, WALL_VELOCITY * 1e-3)
        np.testing.assert_allclose(t @ n, 0.0, atol=1e-14 * np.abs(t).max())  # parallel to the wall, along the flow
        np.testing.assert_allclose(t, np.linalg.norm(t, axis=1)[:, None] * ut / speed[:, None], rtol=1e-10)
        # u = u_tau u+(y+) at the distance h
        rho = 1.4 * Q[:, 0] / Q[:, 4]
        u_tau = np.sqrt(np.linalg.norm(t, axis=1) / rho)
        np.testing.assert_allclose(speed, u_tau * sa_u_plus_numpy(rho * u_tau * h / c_mu), rtol=1e-6)
    # a wall that moves with the fluid has no friction
    same = np.tile([0.7, *WALL_VELOCITY, 1.0, 3.0], (2, 1))
    assert np.all(_traction(same, 1e-3, vp, device) == 0.0)


def test_van_driest_transformation(device):
    """At Mach 2 the shear stress is that of the transformed velocity with the properties at the recovery temperature."""
    model = SAModel()
    vp = viscous_params(ViscousGas(reynolds=5e6), 2.0, model)
    gas = ViscousGas(reynolds=5e6)
    n = NORMAL / np.linalg.norm(NORMAL)
    t_dir = np.cross(n, [0.0, 0.0, 1.0])
    t_dir /= np.linalg.norm(t_dir)
    u, T, p, h = 2.0, 1.1, 0.7, 1e-3
    t = _traction(np.array([[p, *(u * t_dir), T, 1.0]]), h, vp, device, (0.0, 0.0, 0.0))[0]
    Tw = T + model.prandtl_turbulent * 0.2 * u**2
    a = np.sqrt(model.prandtl_turbulent * 0.2 / Tw)
    # dy-integral of sqrt(rho/rho_w) du with T/T_w = 1 - a^2 u^2
    u_star = quad(lambda s: 1.0 / np.sqrt(1.0 - (a * s) ** 2), 0.0, u, epsabs=1e-13)[0]
    rho_w, nu_w = 1.4 * p / Tw, 2.0 / 5e6 * float(gas.viscosity(Tw)) / (1.4 * p / Tw)
    u_tau = float(sa_y_plus_numpy(u_star * h / nu_w)) * nu_w / h
    # the shear stress is rho_w u_tau^2
    np.testing.assert_allclose(t, rho_w * u_tau**2 * t_dir, rtol=1e-10)
