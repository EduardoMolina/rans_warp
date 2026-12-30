"""Inviscid (Euler) flux, flux Jacobians and their absolute value, as Warp functions.

For a direction :math:`\\mathbf n` (not necessarily of unit length) the
projected flux of the six-variable state :math:`U = (\\rho, \\rho\\mathbf u,
\\rho E, \\rho\\tilde\\nu)` is

.. math::

   F_n(U) = n_j F_j(U) = \\begin{pmatrix} \\rho\\theta \\\\ \\rho\\mathbf u\\,\\theta + p\\,\\mathbf n
            \\\\ (\\rho E + p)\\,\\theta \\\\ \\rho\\tilde\\nu\\,\\theta \\end{pmatrix},
   \\qquad \\theta = \\mathbf u\\cdot\\mathbf n .

Its Jacobian :math:`A_n = \\partial F_n/\\partial U` is written with
:math:`\\gamma_1 = \\gamma - 1`, :math:`\\phi^2 = \\tfrac12\\gamma_1|\\mathbf u|^2`
and the total enthalpy :math:`H = (\\rho E + p)/\\rho`:

.. math::

   A_n = \\begin{pmatrix}
     0 & \\mathbf n^T & 0 & 0 \\\\
     \\phi^2\\mathbf n - \\theta\\mathbf u & \\mathbf u\\mathbf n^T - \\gamma_1\\mathbf n\\mathbf u^T + \\theta I & \\gamma_1\\mathbf n & 0 \\\\
     \\theta(\\phi^2 - H) & H\\mathbf n^T - \\gamma_1\\theta\\mathbf u^T & \\gamma\\theta & 0 \\\\
     -\\tilde\\nu\\theta & \\tilde\\nu\\,\\mathbf n^T & 0 & \\theta
   \\end{pmatrix}.

The exact linearization of the SUPG terms also needs the derivative of
:math:`A_n` along a state perturbation :math:`w`,
:math:`A_n'[w] = \\tfrac{d}{d\\varepsilon} A_n(U + \\varepsilon w)|_0`
(:func:`flux_jacobian_dir`). Since :math:`F_n` is twice differentiable,
:math:`A_n'[w]\\,v = A_n'[v]\\,w`.

The volume integrals need the fluxes of the three coordinate directions at
once and these matrices only in products. :func:`flux_tensor`,
:func:`flux_tensor_tangent`, :func:`flux_tensor_second`,
:func:`flux_divergence` and :func:`flux_divergence_tangent` differentiate the
flux directly, without forming :math:`A_j`, in a fraction of the operations of
dense :math:`6\\times6` products (double precision is the bottleneck of
consumer and inference GPUs). As in :mod:`rans_warp.physics.viscous`, row
:math:`j` of a ``mat36d`` belongs to the direction :math:`x_j`.

:func:`abs_jacobian_apply` computes :math:`|A_n|\\,w` with the characteristic
decomposition, expressed through wave strengths so no tangent basis is needed;
small eigenvalues are bounded away from zero with Harten's entropy fix.
:func:`abs_jacobian_terms` and :func:`abs_jacobian_sum` form the sum of
:math:`|A_n|` over many directions, as in :math:`\\tau_e^{-1}`, with few
operations per direction, and :func:`abs_jacobian_inverse` its inverse.

The ratio of specific heats is fixed at :data:`rans_warp.physics.gas.GAMMA`.
"""

from __future__ import annotations

import warp as wp

from rans_warp.physics.gas import GAMMA as _GAMMA
from rans_warp.types import mat36d, mat66d, vec6d

__all__ = [
    "abs_jacobian",
    "abs_jacobian_apply",
    "abs_jacobian_inverse",
    "abs_jacobian_sum",
    "abs_jacobian_terms",
    "flux",
    "flux_divergence",
    "flux_divergence_dprim",
    "flux_divergence_tangent",
    "flux_jacobian",
    "flux_jacobian_dir",
    "flux_tensor",
    "flux_tensor_second",
    "flux_tensor_tangent",
    "harten_abs",
    "pressure",
    "sound_speed",
    "velocity",
]

GAMMA = wp.constant(wp.float64(_GAMMA))
GAMMA1 = wp.constant(wp.float64(_GAMMA - 1.0))
vec11d = wp.types.vector(length=11, dtype=wp.float64)


@wp.func
def velocity(U: vec6d) -> wp.vec3d:
    """Velocity :math:`\\mathbf u = \\rho\\mathbf u / \\rho`."""
    return (wp.float64(1.0) / U[0]) * wp.vec3d(U[1], U[2], U[3])


@wp.func
def pressure(U: vec6d) -> wp.float64:
    """Pressure :math:`(\\gamma - 1)(\\rho E - \\tfrac12\\rho|\\mathbf u|^2)`."""
    m = wp.vec3d(U[1], U[2], U[3])
    return GAMMA1 * (U[4] - wp.float64(0.5) * wp.dot(m, m) * (wp.float64(1.0) / U[0]))


@wp.func
def sound_speed(U: vec6d) -> wp.float64:
    """Speed of sound :math:`\\sqrt{\\gamma p/\\rho}`."""
    return wp.sqrt(GAMMA * pressure(U) / U[0])


@wp.func
def flux(U: vec6d, n: wp.vec3d) -> vec6d:
    """Projected inviscid flux :math:`F_n(U) = n_j F_j(U)`."""
    u = velocity(U)
    p = pressure(U)
    th = wp.dot(u, n)
    return vec6d(
        U[0] * th,
        U[1] * th + p * n[0],
        U[2] * th + p * n[1],
        U[3] * th + p * n[2],
        (U[4] + p) * th,
        U[5] * th,
    )


@wp.func
def flux_jacobian(U: vec6d, n: wp.vec3d) -> mat66d:
    """Projected flux Jacobian :math:`A_n = \\partial F_n / \\partial U`."""
    rho = U[0]
    u = velocity(U)
    nut = U[5] / rho
    th = wp.dot(u, n)
    phi2 = wp.float64(0.5) * GAMMA1 * wp.dot(u, u)
    H = (U[4] + pressure(U)) / rho
    A = mat66d()
    for k in range(3):
        A[0, 1 + k] = n[k]
    for i in range(3):
        A[1 + i, 0] = phi2 * n[i] - u[i] * th
        for k in range(3):
            A[1 + i, 1 + k] = u[i] * n[k] - GAMMA1 * n[i] * u[k]
        A[1 + i, 1 + i] += th
        A[1 + i, 4] = GAMMA1 * n[i]
    A[4, 0] = th * (phi2 - H)
    for k in range(3):
        A[4, 1 + k] = H * n[k] - GAMMA1 * u[k] * th
        A[5, 1 + k] = nut * n[k]
    A[4, 4] = GAMMA * th
    A[5, 0] = -nut * th
    A[5, 5] = th
    return A


@wp.func
def flux_jacobian_dir(U: vec6d, n: wp.vec3d, w: vec6d) -> mat66d:
    """Directional derivative :math:`A_n'[w]` of the flux Jacobian along a state perturbation ``w``."""
    rho = U[0]
    u = velocity(U)
    nut = U[5] / rho
    th = wp.dot(u, n)
    p = pressure(U)
    H = (U[4] + p) / rho
    phi2 = wp.float64(0.5) * GAMMA1 * wp.dot(u, u)
    # derivatives of the primitive quantities along w
    wm = wp.vec3d(w[1], w[2], w[3])
    du = (wm - u * w[0]) / rho
    dth = wp.dot(du, n)
    dphi2 = GAMMA1 * wp.dot(u, du)
    dp = GAMMA1 * (w[4] - wp.dot(u, wm) + wp.float64(0.5) * wp.dot(u, u) * w[0])
    dH = (w[4] + dp - H * w[0]) / rho
    dnut = (w[5] - nut * w[0]) / rho
    D = mat66d()
    for i in range(3):
        D[1 + i, 0] = dphi2 * n[i] - du[i] * th - u[i] * dth
        for k in range(3):
            D[1 + i, 1 + k] = du[i] * n[k] - GAMMA1 * n[i] * du[k]
        D[1 + i, 1 + i] += dth
    D[4, 0] = dth * (phi2 - H) + th * (dphi2 - dH)
    for k in range(3):
        D[4, 1 + k] = dH * n[k] - GAMMA1 * (du[k] * th + u[k] * dth)
        D[5, 1 + k] = dnut * n[k]
    D[4, 4] = GAMMA * dth
    D[5, 0] = -(dnut * th + nut * dth)
    D[5, 5] = dth
    return D


@wp.func
def _pressure_tangent(u: wp.vec3d, w: vec6d) -> wp.float64:
    """Derivative of the pressure along ``w`` at velocity ``u``."""
    return GAMMA1 * (w[4] - (u[0] * w[1] + u[1] * w[2] + u[2] * w[3]) + wp.float64(0.5) * wp.dot(u, u) * w[0])


@wp.func
def flux_tensor(U: vec6d) -> mat36d:
    """Rows :math:`F_j(U)`."""
    u = velocity(U)
    p = pressure(U)
    F = mat36d()
    for j in range(3):
        F[j, 0] = U[1 + j]
        for i in range(3):
            if i == j:
                F[j, 1 + i] = U[1 + i] * u[j] + p
            else:
                F[j, 1 + i] = U[1 + i] * u[j]
        F[j, 4] = (U[4] + p) * u[j]
        F[j, 5] = U[5] * u[j]
    return F


@wp.func
def flux_tensor_tangent(U: vec6d, w: vec6d) -> mat36d:
    """Rows :math:`A_j(U)\\,w`, the derivative of :func:`flux_tensor` along ``w``."""
    ri = wp.float64(1.0) / U[0]
    u = velocity(U)
    H = ri * (U[4] + pressure(U))
    nut = ri * U[5]
    dp = _pressure_tangent(u, w)
    D = mat36d()
    for j in range(3):
        rdu = w[1 + j] - u[j] * w[0]  # rho times the derivative of u_j
        D[j, 0] = w[1 + j]
        for i in range(3):
            if i == j:
                D[j, 1 + i] = u[j] * w[1 + i] + u[i] * rdu + dp
            else:
                D[j, 1 + i] = u[j] * w[1 + i] + u[i] * rdu
        D[j, 4] = u[j] * (w[4] + dp) + H * rdu
        D[j, 5] = u[j] * w[5] + nut * rdu
    return D


@wp.func
def flux_tensor_second(U: vec6d, v: vec6d, w: vec6d) -> mat36d:
    """Rows :math:`A_j'[v]\\,w`, the second derivative of :func:`flux_tensor` along ``v`` and ``w`` (symmetric)."""
    ri = wp.float64(1.0) / U[0]
    u = velocity(U)
    uv = ri * wp.vec3d(v[1] - u[0] * v[0], v[2] - u[1] * v[0], v[3] - u[2] * v[0])  # derivatives of the velocity
    uw = ri * wp.vec3d(w[1] - u[0] * w[0], w[2] - u[1] * w[0], w[3] - u[2] * w[0])
    uvw = -ri * (w[0] * uv + v[0] * uw)
    Hv = v[4] + _pressure_tangent(u, v)
    Hw = w[4] + _pressure_tangent(u, w)
    pvw = -GAMMA1 * U[0] * wp.dot(uv, uw)
    Ep = U[4] + pressure(U)
    D = mat36d()
    for j in range(3):
        for i in range(3):
            if i == j:
                D[j, 1 + i] = v[1 + i] * uw[j] + w[1 + i] * uv[j] + U[1 + i] * uvw[j] + pvw
            else:
                D[j, 1 + i] = v[1 + i] * uw[j] + w[1 + i] * uv[j] + U[1 + i] * uvw[j]
        D[j, 4] = Hv * uw[j] + Hw * uv[j] + pvw * u[j] + Ep * uvw[j]
        D[j, 5] = v[5] * uw[j] + w[5] * uv[j] + U[5] * uvw[j]
    return D


@wp.func
def flux_divergence(U: vec6d, G: mat36d) -> vec6d:
    """:math:`A_j(U)\\,\\partial_j U` for the gradient ``G`` (rows :math:`\\partial_j U`)."""
    ri = wp.float64(1.0) / U[0]
    u = velocity(U)
    div = G[0, 1] + G[1, 2] + G[2, 3]
    rdu = div - (u[0] * G[0, 0] + u[1] * G[1, 0] + u[2] * G[2, 0])  # rho div(u)
    k = wp.float64(0.5) * wp.dot(u, u)
    gp = wp.vec3d(
        GAMMA1 * (G[0, 4] - (u[0] * G[0, 1] + u[1] * G[0, 2] + u[2] * G[0, 3]) + k * G[0, 0]),
        GAMMA1 * (G[1, 4] - (u[0] * G[1, 1] + u[1] * G[1, 2] + u[2] * G[1, 3]) + k * G[1, 0]),
        GAMMA1 * (G[2, 4] - (u[0] * G[2, 1] + u[1] * G[2, 2] + u[2] * G[2, 3]) + k * G[2, 0]),
    )
    return vec6d(
        div,
        u[0] * G[0, 1] + u[1] * G[1, 1] + u[2] * G[2, 1] + u[0] * rdu + gp[0],
        u[0] * G[0, 2] + u[1] * G[1, 2] + u[2] * G[2, 2] + u[1] * rdu + gp[1],
        u[0] * G[0, 3] + u[1] * G[1, 3] + u[2] * G[2, 3] + u[2] * rdu + gp[2],
        u[0] * (G[0, 4] + gp[0]) + u[1] * (G[1, 4] + gp[1]) + u[2] * (G[2, 4] + gp[2])
        + ri * (U[4] + pressure(U)) * rdu,
        u[0] * G[0, 5] + u[1] * G[1, 5] + u[2] * G[2, 5] + ri * U[5] * rdu,
    )


@wp.func
def flux_divergence_tangent(U: vec6d, G: mat36d, w: vec6d) -> vec6d:
    """Derivative of :func:`flux_divergence` along ``w`` in the state, at a fixed gradient ``G``."""
    ri = wp.float64(1.0) / U[0]
    u = velocity(U)
    H = ri * (U[4] + pressure(U))
    nut = ri * U[5]
    du = ri * wp.vec3d(w[1] - u[0] * w[0], w[2] - u[1] * w[0], w[3] - u[2] * w[0])
    dH = ri * (w[4] + _pressure_tangent(u, w) - H * w[0])
    dnut = ri * (w[5] - nut * w[0])
    rdu = G[0, 1] + G[1, 2] + G[2, 3] - (u[0] * G[0, 0] + u[1] * G[1, 0] + u[2] * G[2, 0])
    drdu = -(du[0] * G[0, 0] + du[1] * G[1, 0] + du[2] * G[2, 0])
    k = wp.float64(0.5) * wp.dot(u, u)
    dk = wp.dot(u, du)
    out = vec6d()
    e = H * drdu + dH * rdu
    s = nut * drdu + dnut * rdu
    for j in range(3):
        gp = GAMMA1 * (G[j, 4] - (u[0] * G[j, 1] + u[1] * G[j, 2] + u[2] * G[j, 3]) + k * G[j, 0])
        dgp = GAMMA1 * (dk * G[j, 0] - (du[0] * G[j, 1] + du[1] * G[j, 2] + du[2] * G[j, 3]))
        out[1 + j] = (du[0] * G[0, 1 + j] + du[1] * G[1, 1 + j] + du[2] * G[2, 1 + j] + du[j] * rdu + u[j] * drdu
                      + dgp)
        e += du[j] * (G[j, 4] + gp) + u[j] * dgp
        s += du[j] * G[j, 5]
    out[4] = e
    out[5] = s
    return out


@wp.func
def flux_divergence_dprim(Q: vec6d, GQ: mat36d, v: vec6d) -> vec6d:
    """Derivative of :func:`flux_divergence` along a change ``v`` of the primitive state at a fixed primitive gradient.

    With the mass term :math:`Z_0 = \\rho\\nabla\\cdot\\mathbf u + \\mathbf u\\cdot\\nabla\\rho` the divergence is
    :math:`(Z_0,\\; \\mathbf u Z_0 + \\rho\\,\\mathbf u\\cdot\\nabla\\mathbf u + \\nabla p,\\;
    h_t Z_0 + \\rho\\,\\mathbf u\\cdot\\nabla h_t,\\; \\tilde\\nu Z_0 + \\rho\\,\\mathbf u\\cdot\\nabla\\tilde\\nu)`.
    """
    gam = GAMMA1 + wp.float64(1.0)
    cp = wp.float64(1.0) / GAMMA1
    Ti = wp.float64(1.0) / Q[4]
    rho = gam * Q[0] * Ti
    u = wp.vec3d(Q[1], Q[2], Q[3])
    Gu = wp.mat33d(GQ[0, 1], GQ[0, 2], GQ[0, 3], GQ[1, 1], GQ[1, 2], GQ[1, 3], GQ[2, 1], GQ[2, 2], GQ[2, 3])
    gT = wp.vec3d(GQ[0, 4], GQ[1, 4], GQ[2, 4])
    gn = wp.vec3d(GQ[0, 5], GQ[1, 5], GQ[2, 5])
    gr = Ti * (gam * wp.vec3d(GQ[0, 0], GQ[1, 0], GQ[2, 0]) - rho * gT)  # density
    div = Gu[0, 0] + Gu[1, 1] + Gu[2, 2]
    ugr = wp.dot(u, gr)
    ugT = wp.dot(u, gT)
    a = u * Gu  # u . grad u
    Z0 = rho * div + ugr
    H = cp * Q[4] + wp.float64(0.5) * wp.dot(u, u)
    du = wp.vec3d(v[1], v[2], v[3])
    drho = Ti * (gam * v[0] - rho * v[4])
    dZ0 = drho * div + wp.dot(du, gr) - Ti * (drho * ugT + v[4] * ugr)
    da = du * Gu
    dm = Z0 * du + dZ0 * u + drho * a + rho * da
    dH = cp * v[4] + wp.dot(u, du)
    e = dH * Z0 + H * dZ0 + drho * (cp * ugT + wp.dot(u, a)) + rho * (cp * wp.dot(du, gT) + wp.dot(du, a) + wp.dot(u, da))
    return vec6d(dZ0, dm[0], dm[1], dm[2], e,
                 v[5] * Z0 + Q[5] * dZ0 + drho * wp.dot(u, gn) + rho * wp.dot(du, gn))


@wp.func
def harten_abs(lam: wp.float64, delta: wp.float64) -> wp.float64:
    """:math:`|\\lambda|`, replaced by :math:`(\\lambda^2 + \\delta^2)/(2\\delta)` when :math:`|\\lambda| < \\delta`."""
    a = wp.abs(lam)
    if a < delta:
        return (lam * lam + delta * delta) / (wp.float64(2.0) * delta)
    return a


@wp.func
def abs_jacobian_apply(U: vec6d, n: wp.vec3d, w: vec6d, eps: wp.float64) -> vec6d:
    """:math:`|A_n|\\,w` from the characteristic decomposition.

    ``eps`` sets Harten's entropy fix, :math:`\\delta = \\varepsilon\\,a\\,|\\mathbf n|`
    (``eps = 0`` gives the exact absolute value).
    """
    nn = wp.length(n)
    if nn == wp.float64(0.0):
        return vec6d()
    nh = n / nn
    rho = U[0]
    u = velocity(U)
    nut = U[5] / rho
    p = pressure(U)
    c = wp.sqrt(GAMMA * p / rho)
    H = (U[4] + p) / rho
    th = wp.dot(u, nh)
    delta = eps * c
    l1 = harten_abs(th - c, delta)
    l2 = harten_abs(th, delta)
    l3 = harten_abs(th + c, delta)
    # primitive perturbations
    wm = wp.vec3d(w[1], w[2], w[3])
    du = (wm - u * w[0]) / rho
    dp = GAMMA1 * (w[4] - wp.dot(u, wm) + wp.float64(0.5) * wp.dot(u, u) * w[0])
    dnut = (w[5] - nut * w[0]) / rho
    dth = wp.dot(du, nh)
    c2 = c * c
    a1 = (dp - rho * c * dth) / (wp.float64(2.0) * c2)
    a3 = (dp + rho * c * dth) / (wp.float64(2.0) * c2)
    a2 = w[0] - dp / c2
    dut = du - nh * dth
    # acoustic waves
    v1 = u - nh * c
    v3 = u + nh * c
    r = vec6d(
        l1 * a1 + l3 * a3 + l2 * a2,
        l1 * a1 * v1[0] + l3 * a3 * v3[0] + l2 * (a2 * u[0] + rho * dut[0]),
        l1 * a1 * v1[1] + l3 * a3 * v3[1] + l2 * (a2 * u[1] + rho * dut[1]),
        l1 * a1 * v1[2] + l3 * a3 * v3[2] + l2 * (a2 * u[2] + rho * dut[2]),
        l1 * a1 * (H - c * th) + l3 * a3 * (H + c * th)
        + l2 * (a2 * wp.float64(0.5) * wp.dot(u, u) + rho * wp.dot(u, dut)),
        (l1 * a1 + l3 * a3 + l2 * a2) * nut + l2 * rho * dnut,
    )
    return r * nn


@wp.func
def abs_jacobian_terms(u: wp.vec3d, c: wp.float64, n: wp.vec3d, eps: wp.float64) -> vec11d:
    """Contribution of one direction to a sum of :math:`|A_n|` at one state (:func:`abs_jacobian_sum`).

    With :math:`s` and :math:`m` the half sum and half difference of :math:`|\\lambda_{3,1}| - |\\lambda_2|`,
    returns :math:`|\\mathbf n|` times :math:`(|\\lambda_2|, s, m\\hat{\\mathbf n}, s\\hat{\\mathbf n}\\hat{\\mathbf n}^T)`,
    the symmetric matrix as xx, yy, zz, xy, xz, yz. ``u``, ``c``: velocity and speed of sound.
    """
    nn = wp.length(n)
    if nn == wp.float64(0.0):
        return vec11d()
    nh = (wp.float64(1.0) / nn) * n
    th = wp.dot(u, nh)
    l1 = harten_abs(th - c, eps * c)
    l2 = harten_abs(th, eps * c)
    l3 = harten_abs(th + c, eps * c)
    s = nn * (wp.float64(0.5) * (l1 + l3) - l2)
    m = nn * wp.float64(0.5) * (l3 - l1)
    return vec11d(nn * l2, s, m * nh[0], m * nh[1], m * nh[2], s * nh[0] * nh[0], s * nh[1] * nh[1], s * nh[2] * nh[2],
                  s * nh[0] * nh[1], s * nh[0] * nh[2], s * nh[1] * nh[2])


@wp.func
def abs_jacobian_sum(U: vec6d, t: vec11d) -> mat66d:
    """:math:`\\sum_k|A_{\\mathbf n_k}(U)|` from the summed terms ``t`` of :func:`abs_jacobian_terms`.

    The acoustic eigenvectors are :math:`\\mathbf r \\pm a\\,(0, \\hat{\\mathbf n}, \\mathbf u\\cdot\\hat{\\mathbf n}, 0)`
    with :math:`\\mathbf r = (1, \\mathbf u, H, \\tilde\\nu)`, so that :math:`|A_n|` is :math:`|\\lambda_2| I` plus
    matrices of rank one whose dependence on :math:`\\mathbf n` can be summed before they are formed.
    """
    ri = wp.float64(1.0) / U[0]
    u = velocity(U)
    p = pressure(U)
    H = ri * (U[4] + p)
    ci2 = U[0] / (GAMMA * p)  # 1 / a^2
    r = vec6d(wp.float64(1.0), u[0], u[1], u[2], H, ri * U[5])
    dp = GAMMA1 * vec6d(wp.float64(0.5) * wp.dot(u, u), -u[0], -u[1], -u[2], wp.float64(1.0), wp.float64(0.0))
    m = wp.sqrt(ci2) * wp.vec3d(t[2], t[3], t[4])
    Q = wp.mat33d(t[5], t[8], t[9], t[8], t[6], t[10], t[9], t[10], t[7])
    um = wp.dot(u, m)
    Qu = Q * u
    # rows of the left factors: r (density), (n, u.n) (momentum and energy)
    row = (ci2 * t[1]) * dp + vec6d(-um, m[0], m[1], m[2], wp.float64(0.0), wp.float64(0.0))
    A = wp.outer(r, row)
    for i in range(3):
        A[1 + i, 0] += m[i] * dp[0] - Qu[i]
        for j in range(3):
            A[1 + i, 1 + j] += m[i] * dp[1 + j] + Q[i, j]
        A[1 + i, 4] += m[i] * dp[4]
        A[4, 1 + i] += um * dp[1 + i] + Qu[i]
    A[4, 0] += um * dp[0] - wp.dot(u, Qu)
    A[4, 4] += um * dp[4]
    for i in range(6):
        A[i, i] += t[0]
    return A


@wp.func
def _reciprocal(a: wp.float64) -> wp.float64:
    if a == wp.float64(0.0):
        return wp.float64(0.0)
    return wp.float64(1.0) / a


@wp.func
def abs_jacobian_inverse(U: vec6d, t: vec11d, d_flow: wp.float64, d_sa: wp.float64) -> mat66d:
    """Inverse of :math:`\\sum_k|A_{\\mathbf n_k}(U)| + \\mathrm{diag}(d_\\text{flow} I_5, d_\\text{SA})`, ``t`` as in
    :func:`abs_jacobian_sum`.

    In the variables :math:`(\\delta p/a, \\rho\\,\\delta\\mathbf u)` the sum is symmetric and positive semidefinite,
    and :math:`\\delta\\rho - \\delta p/a^2` decouples from them. The inverse is therefore that of a 4x4 matrix
    (:math:`LDL^T`, no pivoting needed) and of two numbers. Zero pivots give zero.
    """
    ri = wp.float64(1.0) / U[0]
    u = velocity(U)
    p = pressure(U)
    ci = _reciprocal(wp.sqrt(GAMMA * p * ri))
    l = t[0] + d_flow
    # factorization of [[l + s, m^T], [m, l I + Q]]
    i0 = _reciprocal(l + t[1])
    l10 = t[2] * i0
    l20 = t[3] * i0
    l30 = t[4] * i0
    b21 = t[8] - l20 * t[2]
    b31 = t[9] - l30 * t[2]
    b32 = t[10] - l30 * t[3]
    i1 = _reciprocal(l + t[5] - l10 * t[2])
    l21 = b21 * i1
    l31 = b31 * i1
    c32 = b32 - l31 * b21
    i2 = _reciprocal(l + t[6] - l20 * t[3] - l21 * b21)
    l32 = c32 * i2
    i3 = _reciprocal(l + t[7] - l30 * t[4] - l31 * b31 - l32 * c32)
    # inverse of L, then the symmetric inverse [[X00, x^T], [x, X]]
    m20 = l21 * l10 - l20
    m31 = l32 * l21 - l31
    m30 = l31 * l10 - l30 - l32 * m20
    X23 = -l32 * i3
    X13 = m31 * i3
    X03 = m30 * i3
    X22 = i2 - l32 * X23
    X12 = -l21 * i2 - l32 * X13
    X02 = m20 * i2 - l32 * X03
    X11 = i1 + l21 * l21 * i2 + m31 * X13
    X01 = -l10 * i1 - l21 * i2 * m20 + m31 * X03
    X00 = i0 + l10 * i1 * l10 + m20 * i2 * m20 + m30 * X03
    x = wp.vec3d(X01, X02, X03)
    X = wp.mat33d(X11, X12, X13, X12, X22, X23, X13, X23, i3)
    # back to the conservative variables: rows of dp/a, rho du and drho - dp/a^2 of the result
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    k = wp.float64(0.5) * wp.dot(u, u)
    dp = (GAMMA1 * ci) * vec6d(k, -u[0], -u[1], -u[2], one, zero)
    e0 = vec6d(one, zero, zero, zero, zero, zero)
    Xu = X * u
    rp = X00 * dp + vec6d(-wp.dot(x, u), x[0], x[1], x[2], zero, zero)
    rx = x[0] * dp + vec6d(-Xu[0], X[0, 0], X[0, 1], X[0, 2], zero, zero)
    ry = x[1] * dp + vec6d(-Xu[1], X[1, 0], X[1, 1], X[1, 2], zero, zero)
    rz = x[2] * dp + vec6d(-Xu[2], X[2, 0], X[2, 1], X[2, 2], zero, zero)
    rs = _reciprocal(l) * (e0 - ci * dp)
    r0 = rs + ci * rp
    di = _reciprocal(t[0] + d_sa)
    return wp.matrix_from_rows(
        r0, u[0] * r0 + rx, u[1] * r0 + ry, u[2] * r0 + rz,
        (ci * ri * (U[4] + p)) * rp + k * rs + u[0] * rx + u[1] * ry + u[2] * rz,
        (di * ri * U[5]) * (l * r0 - e0) + vec6d(zero, zero, zero, zero, zero, di),
    )


@wp.func
def abs_jacobian(U: vec6d, n: wp.vec3d, eps: wp.float64) -> mat66d:
    """The matrix :math:`|A_n|` (:func:`abs_jacobian_apply` for every column)."""
    return abs_jacobian_sum(U, abs_jacobian_terms(velocity(U), sound_speed(U), n, eps))
