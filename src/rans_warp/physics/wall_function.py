r"""Law of the wall of the Spalart-Allmaras model and the wall shear stress of the wall function.

Next to a wall, where the total shear stress is constant, the SA model has the exact solution
:math:`\tilde\nu = \kappa u_\tau y` down to the wall (:cite:t:`allmaras2012`), and the momentum equation becomes

.. math::

   \frac{du^+}{dy^+} = \frac{1}{1 + \chi f_{v1}(\chi)}
      = \frac{\chi^3 + c_{v1}^3}{\chi^4 + \chi^3 + c_{v1}^3}, \qquad \chi = \kappa y^+ .

The right-hand side is a rational function, so with the roots :math:`\chi_k` of its denominator

.. math::

   u^+(y^+) = \frac1\kappa\sum_{k=1}^4 A_k\,\ln\frac{\chi - \chi_k}{-\chi_k}, \qquad
   A_k = \frac{\chi_k^3 + c_{v1}^3}{4\chi_k^3 + 3\chi_k^2},

two complex-conjugate pairs, i.e. two logarithms and two arc tangents (:func:`sa_u_plus`). It is
:math:`u^+ = y^+` in the viscous sublayer and :math:`\ln(y^+)/\kappa + 5.033` in the logarithmic layer, without
blending. The corrections do not change it: in plane shear :math:`f_{r1} = 1` (RC), QCR2000 leaves the shear stress
unchanged, and the :math:`f_{t2}` terms cancel for this :math:`\tilde\nu`.

**Wall shear stress.** Given the velocity :math:`u` parallel to the wall at the distance :math:`h`, the friction
velocity follows from :math:`Re_h = u h/\nu_w = y^+ u^+(y^+)`. The solution is written as a factor on the laminar
formula,

.. math::

   \boldsymbol\tau_w = \frac{\mu_w}{h}\,g(Re_h)\,\mathbf u_t, \qquad g = \frac{y^+}{u^+},

which is smooth through separation and reattachment, where :math:`\mathbf u_t = 0` (:math:`g \to 1`), and becomes the
no-slip stress as :math:`y^+ \to 0`. :math:`y^+u^+(y^+)` is convex and :math:`y^+ \ge \sqrt{Re_h}`, so Newton's method
from the upper bound :math:`Re_h/u^+(\sqrt{Re_h})` converges monotonically for every :math:`Re_h`
(:func:`sa_wall_factor`). The derivative of :math:`g` follows from the implicit function theorem.

**Compressibility** (adiabatic wall). The wall temperature is the recovery temperature
:math:`T_w = T + r\,\frac{\gamma-1}{2}|\mathbf u_t|^2` with :math:`r = Pr_t`, density and viscosity at the wall are
:math:`\rho_w = \gamma p/T_w` and :math:`\mu_w = \mu(T_w)`, and the velocity is replaced by that of van Driest,

.. math::

   u^* = u\,F(z^2), \qquad F = \frac{\sin^{-1} z}{z}, \qquad z^2 = 1 - \frac{T}{T_w} .

Units are those of :mod:`rans_warp.physics.viscous`: :math:`\nu = c_\mu\,\mu/\rho`.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from rans_warp.physics.gas import GAMMA as _GAMMA
from rans_warp.physics.sa_neg import SA_CONSTANTS
from rans_warp.physics.viscous import ViscousParams, viscosity, viscosity_dT
from rans_warp.types import vec6d

__all__ = ["WallShear", "sa_u_plus", "sa_u_plus_numpy", "sa_wall_factor", "sa_y_plus", "sa_y_plus_numpy", "wall_shear_factor",
           "wall_shear_partials", "wall_traction", "wall_traction_tangent"]

_KAPPA = SA_CONSTANTS["kappa"]
_CV1_3 = SA_CONSTANTS["cv1"] ** 3


def _partial_fractions() -> tuple[np.ndarray, np.ndarray]:
    """Roots with positive imaginary part of :math:`\\chi^4 + \\chi^3 + c_{v1}^3` and their weights :math:`A_k`."""
    roots = np.roots([1.0, 1.0, 0.0, 0.0, _CV1_3])
    roots = roots[roots.imag > 0.0]
    for _ in range(3):  # to full precision
        roots = roots - (roots**4 + roots**3 + _CV1_3) / (4.0 * roots**3 + 3.0 * roots**2)
    return roots, (roots**3 + _CV1_3) / (4.0 * roots**3 + 3.0 * roots**2)


_ROOTS, _WEIGHTS = _partial_fractions()
GAMMA = wp.constant(wp.float64(_GAMMA))
GAMMA1 = wp.constant(wp.float64(_GAMMA - 1.0))
KAPPA = wp.constant(wp.float64(_KAPPA))
CV1_3 = wp.constant(wp.float64(_CV1_3))
_A1 = wp.constant(wp.float64(_ROOTS[0].real))
_B1 = wp.constant(wp.float64(_ROOTS[0].imag))
_P1 = wp.constant(wp.float64(_WEIGHTS[0].real / _KAPPA))
_Q1 = wp.constant(wp.float64(2.0 * _WEIGHTS[0].imag / _KAPPA))
_A2 = wp.constant(wp.float64(_ROOTS[1].real))
_B2 = wp.constant(wp.float64(_ROOTS[1].imag))
_P2 = wp.constant(wp.float64(_WEIGHTS[1].real / _KAPPA))
_Q2 = wp.constant(wp.float64(2.0 * _WEIGHTS[1].imag / _KAPPA))
_Y_SERIES = wp.constant(wp.float64(0.1))  # y+ below which two terms of the Taylor series are exact to round-off
_NEWTON = 12  # Newton steps; 8 reach round-off for Re_h up to 1e12
_TINY = 1.0e-60  # added to |u_t|^2, whose square root is not differentiable at zero


# ----------------------------------------------------------------------------
# NumPy reference
# ----------------------------------------------------------------------------
def sa_u_plus_numpy(y_plus) -> np.ndarray:
    """Law of the wall :math:`u^+(y^+)` of the SA model.

    Parameters
    ----------
    y_plus : array_like
        :math:`y^+ \\ge 0`.

    Returns
    -------
    numpy.ndarray
        :math:`u^+`.
    """
    chi = _KAPPA * np.asarray(y_plus, dtype=np.float64)[..., None]
    return 2.0 / _KAPPA * np.sum((_WEIGHTS * np.log((chi - _ROOTS) / -_ROOTS)).real, axis=-1)


def sa_y_plus_numpy(re_h) -> np.ndarray:
    """:math:`y^+` at the distance where :math:`y^+u^+(y^+) = Re_h`.

    Parameters
    ----------
    re_h : array_like
        Reynolds number :math:`u h/\\nu_w \\ge 0`.

    Returns
    -------
    numpy.ndarray
        :math:`y^+ = u_\\tau h/\\nu_w`.
    """
    re = np.asarray(re_h, dtype=np.float64)
    safe = np.maximum(re, 1e-12)
    y = safe / sa_u_plus_numpy(np.sqrt(safe))
    for _ in range(_NEWTON):
        chi = _KAPPA * y
        slope = (chi**3 + _CV1_3) / (chi**4 + chi**3 + _CV1_3)
        u = sa_u_plus_numpy(y)
        y = y - (y * u - safe) / (u + y * slope)
    return np.where(re > 1e-12, y, np.sqrt(np.maximum(re, 0.0)))


# ----------------------------------------------------------------------------
# Warp functions
# ----------------------------------------------------------------------------
@wp.func
def _log_pair(x: wp.float64, a: wp.float64, b: wp.float64, p: wp.float64, q: wp.float64) -> wp.float64:
    """Contribution of the root pair :math:`a \\pm ib` to :math:`u^+`."""
    d = x - a
    r2 = (d * d + b * b) / (a * a + b * b)
    return p * wp.log(r2) - q * (wp.atan2(-b, d) - wp.atan2(-b, -a))


@wp.func
def sa_u_plus(y: wp.float64) -> wp.float64:
    """Law of the wall :math:`u^+(y^+)` of the SA model (see the module description)."""
    x = KAPPA * y
    if y < _Y_SERIES:
        return y * (wp.float64(1.0) - x * x * x * x / (wp.float64(5.0) * CV1_3))
    return _log_pair(x, _A1, _B1, _P1, _Q1) + _log_pair(x, _A2, _B2, _P2, _Q2)


@wp.func
def _u_plus_slope(y: wp.float64) -> wp.float64:
    """:math:`du^+/dy^+`."""
    x = KAPPA * y
    c3 = x * x * x + CV1_3
    return c3 / (x * x * x * x + c3)


@wp.func
def sa_y_plus(re: wp.float64) -> wp.float64:
    """Solution :math:`y^+` of :math:`y^+u^+(y^+) = Re_h` (Newton's method from an upper bound; the function is convex)."""
    s = wp.sqrt(re)
    if s < wp.float64(1.0e-3):  # u+ = y+ to round-off
        return s
    y = re / sa_u_plus(s)
    for _ in range(_NEWTON):
        u = sa_u_plus(y)
        y = y - (y * u - re) / (u + y * _u_plus_slope(y))
    return y


@wp.func
def _wall_factor_partials(re: wp.float64) -> wp.vec2d:
    """:math:`g(Re_h) = y^+/u^+` and :math:`Re_h\\,dg/dRe_h`."""
    y = sa_y_plus(re)
    if y < wp.float64(1.0e-3):
        x = KAPPA * y
        e = x * x * x * x / (wp.float64(5.0) * CV1_3)  # g = 1 + e with e proportional to Re^2
        return wp.vec2d(wp.float64(1.0) + e, wp.float64(2.0) * e)
    u = sa_u_plus(y)
    s = _u_plus_slope(y)
    g = y / u
    # d(y u) = dRe and dg = (u - y u') dy / u^2, with Re = y u
    return wp.vec2d(g, g * (u - y * s) / (u + y * s))


@wp.func
def sa_wall_factor(re: wp.float64) -> wp.float64:
    """Factor :math:`g(Re_h) = y^+/u^+` of the wall function on the laminar shear stress :math:`\\mu_w u/h`."""
    return _wall_factor_partials(re)[0]


@wp.func_grad(sa_wall_factor)
def _sa_wall_factor_adjoint(re: wp.float64, adj_ret: wp.float64):
    """Implicit function theorem instead of the reverse of the Newton iteration."""
    if re > wp.float64(0.0):
        wp.adjoint[re] += _wall_factor_partials(re)[1] / re * adj_ret


@wp.func
def _van_driest(z2: wp.float64) -> wp.float64:
    """:math:`F(z^2) = \\sin^{-1}(z)/z`."""
    if z2 < wp.float64(1.0e-4):
        return wp.float64(1.0) + z2 * (wp.float64(1.0 / 6.0) + z2 * (wp.float64(3.0 / 40.0) + z2 * wp.float64(5.0 / 112.0)))
    z = wp.sqrt(z2)
    return wp.asin(z) / z


@wp.func
def _van_driest_slope(z2: wp.float64) -> wp.float64:
    """:math:`dF/d(z^2)`."""
    if z2 < wp.float64(1.0e-4):
        return wp.float64(1.0 / 6.0) + z2 * (wp.float64(3.0 / 20.0) + z2 * wp.float64(15.0 / 112.0))
    return wp.float64(0.5) * (wp.float64(1.0) / wp.sqrt(wp.float64(1.0) - z2) - _van_driest(z2)) / z2


@wp.func
def _recovery(vp: ViscousParams) -> wp.float64:
    """:math:`r\\,(\\gamma-1)/2` with the recovery factor :math:`r = Pr_t`."""
    return wp.float64(0.5) * vp.c_mu / vp.c_qt


@wp.func
def wall_shear_factor(p: wp.float64, s2: wp.float64, T: wp.float64, h: wp.float64, vp: ViscousParams) -> wp.vec2d:
    """:math:`K` with :math:`\\boldsymbol\\tau_w = K\\,\\mathbf u_t` at an adiabatic wall, and :math:`Re_h`.

    ``p``, ``T``: pressure and temperature at the distance ``h`` from the wall; ``s2``: :math:`|\\mathbf u_t|^2`, the
    squared velocity parallel to the wall, relative to it.
    """
    s = s2 + wp.float64(_TINY)
    b = _recovery(vp)
    Tw = T + b * s
    F = _van_driest(b * s / Tw)
    m = vp.c_mu * viscosity(Tw, vp.law, vp.S) / h
    re = GAMMA * p / Tw * wp.sqrt(s) * F / m
    return wp.vec2d(m * F * sa_wall_factor(re), re)


@wp.struct
class WallShear:
    """Factor :math:`K(p, |\\mathbf u_t|^2, T)` of :func:`wall_shear_factor` and its partial derivatives.

    Attributes
    ----------
    K : float64
        :math:`\\boldsymbol\\tau_w = K\\,\\mathbf u_t`.
    p, s2, T : float64
        :math:`\\partial K/\\partial p`, :math:`\\partial K/\\partial|\\mathbf u_t|^2` and :math:`\\partial K/\\partial T`.
    """

    K: wp.float64
    p: wp.float64
    s2: wp.float64
    T: wp.float64


@wp.func
def wall_shear_partials(p: wp.float64, s2: wp.float64, T: wp.float64, h: wp.float64, vp: ViscousParams) -> WallShear:
    """:class:`WallShear` at a state (arguments: see :func:`wall_shear_factor`)."""
    one = wp.float64(1.0)
    s = s2 + wp.float64(_TINY)
    b = _recovery(vp)
    Tw = T + b * s
    z2 = b * s / Tw
    F = _van_driest(z2)
    mu = viscosity(Tw, vp.law, vp.S)
    m = vp.c_mu * mu / h
    gr = _wall_factor_partials(GAMMA * p / Tw * wp.sqrt(s) * F / m)
    e = gr[1] / gr[0]  # d ln g / d ln Re
    # logarithmic derivatives: ln K = ln mu + ln F + ln g(Re), ln Re = ln p - ln Tw + ln(s)/2 + ln F - ln mu
    fz = _van_driest_slope(z2) / F
    lt = (one - e) * viscosity_dT(Tw, vp.law, vp.S) / mu - e / Tw - (one + e) * fz * z2 / Tw  # by Tw at fixed s
    ls = wp.float64(0.5) * e / s + (one + e) * fz * b / Tw  # by s at fixed Tw
    out = WallShear()
    out.K = m * F * gr[0]
    out.p = out.K * e / p
    out.T = out.K * lt
    out.s2 = out.K * (ls + b * lt)
    return out


@wp.func
def _tangential(v: wp.vec3d, n: wp.vec3d) -> wp.vec3d:
    return v - wp.dot(v, n) * n


@wp.func
def wall_traction(Q: vec6d, uw: wp.vec3d, n: wp.vec3d, h: wp.float64, vp: ViscousParams) -> wp.vec3d:
    """Friction :math:`\\boldsymbol\\tau_w` of the fluid on a wall of velocity ``uw`` and unit normal ``n``.

    ``Q``: primitive state :math:`(p, \\mathbf u, T, \\tilde\\nu)` at the distance ``h``.
    """
    ut = _tangential(wp.vec3d(Q[1], Q[2], Q[3]) - uw, n)
    return wall_shear_factor(Q[0], wp.dot(ut, ut), Q[4], h, vp)[0] * ut


@wp.func
def wall_traction_tangent(sh: WallShear, ut: wp.vec3d, n: wp.vec3d, dQ: vec6d) -> wp.vec3d:
    """Derivative of :func:`wall_traction` along ``dQ``; ``ut``: the velocity parallel to the wall, relative to it."""
    dut = _tangential(wp.vec3d(dQ[1], dQ[2], dQ[3]), n)
    dK = sh.p * dQ[0] + sh.s2 * wp.float64(2.0) * wp.dot(ut, dut) + sh.T * dQ[4]
    return sh.K * dut + dK * ut
