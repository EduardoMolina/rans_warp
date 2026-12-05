"""Tests of the gas model and the inviscid flux functions."""

import numpy as np
import pytest
import warp as wp

from rans_warp.physics import inviscid as inv
from rans_warp.physics.gas import (
    GAMMA, FreeStream, conservative_to_primitive, entropy, mach_number, pressure, primitive_to_conservative,
    sound_speed,
)
from rans_warp.types import mat66d, vec6d


@wp.kernel
def _eval_kernel(
    U: wp.array(dtype=vec6d), n: wp.array(dtype=wp.vec3d), w: wp.array(dtype=vec6d), eps: wp.float64,
    F: wp.array(dtype=vec6d), A: wp.array(dtype=mat66d), D: wp.array(dtype=mat66d),
    absw: wp.array(dtype=vec6d), absA: wp.array(dtype=mat66d), p: wp.array(dtype=wp.float64),
    c: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    F[i] = inv.flux(U[i], n[i])
    A[i] = inv.flux_jacobian(U[i], n[i])
    D[i] = inv.flux_jacobian_dir(U[i], n[i], w[i])
    absw[i] = inv.abs_jacobian_apply(U[i], n[i], w[i], eps)
    absA[i] = inv.abs_jacobian(U[i], n[i], eps)
    p[i] = inv.pressure(U[i])
    c[i] = inv.sound_speed(U[i])


def _evaluate(U, n, w, eps=0.0, device="cpu"):
    m = len(U)
    arr = {k: wp.zeros(m, dtype=t, device=device) for k, t in
           (("F", vec6d), ("A", mat66d), ("D", mat66d), ("absw", vec6d), ("absA", mat66d),
            ("p", wp.float64), ("c", wp.float64))}
    wp.launch(_eval_kernel, dim=m,
              inputs=[wp.array(U, dtype=vec6d, device=device), wp.array(n, dtype=wp.vec3d, device=device),
                      wp.array(w, dtype=vec6d, device=device), wp.float64(eps)],
              outputs=list(arr.values()), device=device)
    return {k: v.numpy() for k, v in arr.items()}


def _random_states(m, seed=0):
    rng = np.random.default_rng(seed)
    rho = rng.uniform(0.5, 2.0, m)
    vel = rng.uniform(-1.5, 1.5, (m, 3))
    p = rng.uniform(0.3, 1.5, m)
    nut = rng.uniform(0.0, 3.0, m)
    U = primitive_to_conservative(rho, vel, p, nut)
    n = rng.standard_normal((m, 3))
    w = rng.standard_normal((m, 6))
    return U, n, w


def _numpy_flux(U, n):
    rho, vel, p, nut = conservative_to_primitive(U)
    th = np.sum(vel * n, axis=-1)
    F = np.empty_like(U)
    F[..., 0] = rho * th
    F[..., 1:4] = U[..., 1:4] * th[..., None] + p[..., None] * n
    F[..., 4] = (U[..., 4] + p) * th
    F[..., 5] = U[..., 5] * th
    return F


def test_conversions_round_trip():
    U, _, _ = _random_states(10)
    rho, vel, p, nut = conservative_to_primitive(U)
    np.testing.assert_allclose(primitive_to_conservative(rho, vel, p, nut), U, rtol=1e-14)
    np.testing.assert_allclose(pressure(U), p)
    np.testing.assert_allclose(sound_speed(U), np.sqrt(GAMMA * p / rho))
    np.testing.assert_allclose(mach_number(U), np.linalg.norm(vel, axis=1) / np.sqrt(GAMMA * p / rho))
    np.testing.assert_allclose(entropy(U), p / rho**GAMMA)


def test_free_stream():
    fs = FreeStream(mach=0.8, alpha=3.0, beta=2.0, nut=3.0)
    U = fs.state
    rho, vel, p, nut = conservative_to_primitive(U)
    assert rho == pytest.approx(1.0) and p == pytest.approx(1 / GAMMA) and nut == pytest.approx(3.0)
    assert np.linalg.norm(vel) == pytest.approx(0.8)
    assert sound_speed(U) == pytest.approx(1.0)
    assert np.degrees(np.arctan2(vel[2], vel[0])) == pytest.approx(3.0)
    assert vel[1] < 0  # positive sideslip: wind from the right (-y velocity)
    assert fs.dynamic_pressure == pytest.approx(0.32)
    with pytest.raises(ValueError):
        FreeStream(mach=-1.0)


def test_flux_matches_numpy_and_homogeneity(device):
    U, n, w = _random_states(16)
    r = _evaluate(U, n, w, device=device)
    np.testing.assert_allclose(r["F"], _numpy_flux(U, n), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(r["p"], pressure(U), rtol=1e-14)
    np.testing.assert_allclose(r["c"], sound_speed(U), rtol=1e-14)
    # Euler fluxes are homogeneous of degree one: F_n(U) = A_n(U) U
    np.testing.assert_allclose(np.einsum("mij,mj->mi", r["A"], U), r["F"], rtol=1e-12, atol=1e-12)


def test_flux_jacobian_matches_finite_differences(device):
    U, n, w = _random_states(8, seed=1)
    r = _evaluate(U, n, w, device=device)
    h = 1e-6
    for c in range(6):
        e = np.zeros(6)
        e[c] = h
        fd = (_numpy_flux(U + e, n) - _numpy_flux(U - e, n)) / (2 * h)
        np.testing.assert_allclose(r["A"][:, :, c], fd, rtol=1e-7, atol=1e-7)


def test_flux_jacobian_dir_matches_finite_differences(device):
    U, n, w = _random_states(8, seed=2)
    h = 1e-6
    rp = _evaluate(U + h * w, n, w, device=device)
    rm = _evaluate(U - h * w, n, w, device=device)
    r = _evaluate(U, n, w, device=device)
    np.testing.assert_allclose(r["D"], (rp["A"] - rm["A"]) / (2 * h), rtol=1e-6, atol=1e-7)
    # symmetry of the second derivative: A'[w] v = A'[v] w
    v = np.random.default_rng(3).standard_normal(w.shape)
    rv = _evaluate(U, n, v, device=device)
    np.testing.assert_allclose(np.einsum("mij,mj->mi", r["D"], v), np.einsum("mij,mj->mi", rv["D"], w),
                               rtol=1e-11, atol=1e-11)


def test_abs_jacobian_is_matrix_absolute_value(device):
    U, n, w = _random_states(12, seed=4)
    r = _evaluate(U, n, w, eps=0.0, device=device)
    for k in range(len(U)):
        A = r["A"][k]
        lam, R = np.linalg.eig(A)
        ref = (R @ np.diag(np.abs(lam)) @ np.linalg.inv(R)).real
        scale = np.abs(ref).max()
        np.testing.assert_allclose(r["absA"][k], ref, atol=1e-11 * scale)
        np.testing.assert_allclose(r["absw"][k], ref @ w[k], atol=1e-11 * scale * np.abs(w[k]).max())


def test_abs_jacobian_entropy_fix_and_zero_direction(cpu_device):
    # fluid at rest: entropy/shear eigenvalues are zero; the fix keeps |A| invertible
    U = primitive_to_conservative(np.ones(1), np.zeros((1, 3)), np.full(1, 1 / GAMMA), np.ones(1))
    n = np.array([[0.3, 0.0, 0.4]])
    w = np.zeros((1, 6))
    r = _evaluate(U, n, w, eps=0.1, device=cpu_device)
    sv = np.linalg.svd(r["absA"][0], compute_uv=False)
    assert sv.min() > 0.0
    # eigenvalues are |n| * (c, delta-fixed 0 ..., c) with delta = 0.1 c: (0^2 + 0.1^2)/(0.2) = 0.05
    ev = np.sort(np.linalg.eigvals(r["absA"][0]).real)
    np.testing.assert_allclose(ev, np.sort([0.5, 0.5] + [0.5 * 0.05] * 4), rtol=1e-12)
    r0 = _evaluate(U, np.zeros((1, 3)), np.ones((1, 6)), eps=0.1, device=cpu_device)
    assert not np.any(r0["absw"]) and not np.any(r0["absA"])
