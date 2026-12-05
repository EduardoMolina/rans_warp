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

:func:`abs_jacobian_apply` computes :math:`|A_n|\\,w` with the characteristic
decomposition, expressed through wave strengths so no tangent basis is needed;
small eigenvalues are bounded away from zero with Harten's entropy fix.

The ratio of specific heats is fixed at :data:`rans_warp.physics.gas.GAMMA`.
"""

from __future__ import annotations

import warp as wp

from rans_warp.physics.gas import GAMMA as _GAMMA
from rans_warp.types import mat66d, vec6d

__all__ = [
    "abs_jacobian",
    "abs_jacobian_apply",
    "flux",
    "flux_jacobian",
    "flux_jacobian_dir",
    "harten_abs",
    "pressure",
    "sound_speed",
    "velocity",
]

GAMMA = wp.constant(wp.float64(_GAMMA))
GAMMA1 = wp.constant(wp.float64(_GAMMA - 1.0))


@wp.func
def velocity(U: vec6d) -> wp.vec3d:
    """Velocity :math:`\\mathbf u = \\rho\\mathbf u / \\rho`."""
    return wp.vec3d(U[1], U[2], U[3]) / U[0]


@wp.func
def pressure(U: vec6d) -> wp.float64:
    """Pressure :math:`(\\gamma - 1)(\\rho E - \\tfrac12\\rho|\\mathbf u|^2)`."""
    m = wp.vec3d(U[1], U[2], U[3])
    return GAMMA1 * (U[4] - wp.float64(0.5) * wp.dot(m, m) / U[0])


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
        A[1 + i, 1 + i] = A[1 + i, 1 + i] + th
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
        D[1 + i, 1 + i] = D[1 + i, 1 + i] + dth
    D[4, 0] = dth * (phi2 - H) + th * (dphi2 - dH)
    for k in range(3):
        D[4, 1 + k] = dH * n[k] - GAMMA1 * (du[k] * th + u[k] * dth)
        D[5, 1 + k] = dnut * n[k]
    D[4, 4] = GAMMA * dth
    D[5, 0] = -(dnut * th + nut * dth)
    D[5, 5] = dth
    return D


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
def abs_jacobian(U: vec6d, n: wp.vec3d, eps: wp.float64) -> mat66d:
    """The matrix :math:`|A_n|`, built column by column with :func:`abs_jacobian_apply`."""
    M = mat66d()
    for c in range(6):
        e = vec6d()
        e[c] = wp.float64(1.0)
        col = abs_jacobian_apply(U, n, e, eps)
        for r in range(6):
            M[r, c] = col[r]
    return M
