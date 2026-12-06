r"""Spalart-Allmaras one-equation model, negative variant (SA-neg).

The model of :cite:t:`allmaras2012` ("SA-neg", standard SA with the
:math:`f_{t2}` term and without trip terms; the "French vanilla SA-neg" of the
NASA Turbulence Modeling Resource and DPW-8). In conservative form, with the
nondimensionalization of :mod:`rans_warp.physics.viscous` and
:math:`\tilde\nu` in units of :math:`\nu_\infty = \mu_\infty/\rho_\infty`:

.. math::

   \partial_t(\rho\tilde\nu) + \nabla\cdot(\rho\mathbf u\tilde\nu)
   - \frac{c_\mu}{\sigma}\nabla\cdot\big[(\mu + \rho\tilde\nu f_n)\nabla\tilde\nu\big]
   = \rho(P - D) + \frac{c_\mu}{\sigma}\Big[c_{b2}\,\rho\,|\nabla\tilde\nu|^2
     - (\nu + \tilde\nu f_n)\,\nabla\rho\cdot\nabla\tilde\nu\Big],

with :math:`c_\mu = M_\infty/Re` (the Reynolds number per grid unit). For
:math:`\tilde\nu \ge 0`:

.. math::

   P = c_{b1}(1 - f_{t2})\tilde S\tilde\nu,\qquad
   D = c_\mu\Big(c_{w1} f_w - \frac{c_{b1}}{\kappa^2} f_{t2}\Big)\Big(\frac{\tilde\nu}{d}\Big)^2,

:math:`\chi = \rho\tilde\nu/\mu`, :math:`f_{v1} = \chi^3/(\chi^3 + c_{v1}^3)`,
:math:`f_{v2} = 1 - \chi/(1 + \chi f_{v1})`,
:math:`\bar S = c_\mu\tilde\nu f_{v2}/(\kappa^2 d^2)`, the vorticity magnitude
:math:`\Omega`, and

.. math::

   \tilde S = \begin{cases} \Omega + \bar S, & \bar S \ge -c_{v2}\Omega \\
      \Omega + \dfrac{\Omega(c_{v2}^2\Omega + c_{v3}\bar S)}{(c_{v3} - 2c_{v2})\Omega - \bar S}, & \text{otherwise,}
   \end{cases}

:math:`r = \min\big(c_\mu\tilde\nu/(\tilde S\kappa^2 d^2), 10\big)`,
:math:`g = r + c_{w2}(r^6 - r)`,
:math:`f_w = g\,\big((1 + c_{w3}^6)/(g^6 + c_{w3}^6)\big)^{1/6}`,
:math:`f_{t2} = c_{t3}\exp(-c_{t4}\chi^2)`. For :math:`\tilde\nu < 0`:
:math:`P = c_{b1}(1 - c_{t3})\Omega\tilde\nu`,
:math:`D = -c_\mu c_{w1}(\tilde\nu/d)^2`, and the eddy viscosity is zero. The
diffusion coefficient is :math:`f_n = 1` for :math:`\chi \ge 0` and
:math:`(c_{n1} + \chi^3)/(c_{n1} - \chi^3)` otherwise. The eddy viscosity is
:math:`\mu_t = \rho\tilde\nu f_{v1}` (:math:`\tilde\nu \ge 0`).

The diffusion term is part of the viscous flux
(:func:`rans_warp.physics.viscous.viscous_flux`); this module provides the
source :math:`S = \rho(P - D) + \dots` and its exact forward-mode
linearization (:func:`sa_source_tangent`), checked against complex-step
derivatives of the NumPy reference :func:`sa_source_numpy`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import warp as wp

from rans_warp.types import mat36d, vec6d

__all__ = [
    "SA_CONSTANTS",
    "SAModel",
    "sa_eddy_viscosity",
    "sa_eddy_viscosity_tangent",
    "sa_fn",
    "sa_fn_dchi",
    "sa_source",
    "sa_source_numpy",
    "sa_source_tangent",
]

SA_CONSTANTS: dict[str, float] = {
    "cb1": 0.1355, "sigma": 2.0 / 3.0, "cb2": 0.622, "kappa": 0.41, "cw2": 0.3, "cw3": 2.0, "cv1": 7.1,
    "ct3": 1.2, "ct4": 0.5, "cn1": 16.0, "cv2": 0.7, "cv3": 0.9, "rlim": 10.0,
}
"""Model constants of SA-neg (:cite:t:`allmaras2012`); :math:`c_{w1}` follows from them."""
SA_CONSTANTS["cw1"] = SA_CONSTANTS["cb1"] / SA_CONSTANTS["kappa"] ** 2 + (1.0 + SA_CONSTANTS["cb2"]) / SA_CONSTANTS["sigma"]

_c = SA_CONSTANTS
CB1 = wp.constant(wp.float64(_c["cb1"]))
SIGMA = wp.constant(wp.float64(_c["sigma"]))
CB2 = wp.constant(wp.float64(_c["cb2"]))
KAPPA2 = wp.constant(wp.float64(_c["kappa"] ** 2))
CW1 = wp.constant(wp.float64(_c["cw1"]))
CW2 = wp.constant(wp.float64(_c["cw2"]))
CW3_6 = wp.constant(wp.float64(_c["cw3"] ** 6))
CV1_3 = wp.constant(wp.float64(_c["cv1"] ** 3))
CT3 = wp.constant(wp.float64(_c["ct3"]))
CT4 = wp.constant(wp.float64(_c["ct4"]))
CN1 = wp.constant(wp.float64(_c["cn1"]))
CV2 = wp.constant(wp.float64(_c["cv2"]))
CV3 = wp.constant(wp.float64(_c["cv3"]))
RLIM = wp.constant(wp.float64(_c["rlim"]))


@dataclass(frozen=True)
class SAModel:
    """Options of the Spalart-Allmaras model.

    Attributes
    ----------
    chi_inf : float
        Free-stream :math:`\\chi = \\tilde\\nu/\\nu` (3 in DPW-8 and the NASA TMR).
    prandtl_turbulent : float
        Turbulent Prandtl number :math:`Pr_t` of the heat flux.
    ft2 : bool
        Include the :math:`f_{t2}` terms (standard SA-neg; ``False`` gives SA-neg-noft2).
    """

    chi_inf: float = 3.0
    prandtl_turbulent: float = 0.9
    ft2: bool = True

    def __post_init__(self):
        if not self.chi_inf >= 0.0 or not self.prandtl_turbulent > 0.0:
            raise ValueError("chi_inf must be non-negative and prandtl_turbulent positive")


# ----------------------------------------------------------------------------
# Warp functions
# ----------------------------------------------------------------------------
@wp.func
def sa_eddy_viscosity(q: wp.float64, mu: wp.float64) -> wp.float64:
    """:math:`\\mu_t = \\rho\\tilde\\nu f_{v1}(\\chi)` with :math:`q = \\rho\\tilde\\nu`, zero for :math:`q < 0`."""
    if q <= wp.float64(0.0):
        return wp.float64(0.0)
    chi = q / mu
    c3 = chi * chi * chi
    return q * c3 / (c3 + CV1_3)


@wp.func
def sa_eddy_viscosity_tangent(q: wp.float64, mu: wp.float64, dq: wp.float64, dmu: wp.float64) -> wp.float64:
    """Derivative of :func:`sa_eddy_viscosity` along :math:`(\\delta q, \\delta\\mu)`."""
    if q <= wp.float64(0.0):
        return wp.float64(0.0)
    chi = q / mu
    dchi = (dq - chi * dmu) / mu
    c3 = chi * chi * chi
    den = c3 + CV1_3
    fv1 = c3 / den
    dfv1 = wp.float64(3.0) * chi * chi * CV1_3 / (den * den) * dchi
    return dq * fv1 + q * dfv1


@wp.func
def sa_fn(chi: wp.float64) -> wp.float64:
    """Diffusion coefficient :math:`f_n` of SA-neg."""
    if chi >= wp.float64(0.0):
        return wp.float64(1.0)
    c3 = chi * chi * chi
    return (CN1 + c3) / (CN1 - c3)


@wp.func
def sa_fn_dchi(chi: wp.float64) -> wp.float64:
    """:math:`df_n/d\\chi`."""
    if chi >= wp.float64(0.0):
        return wp.float64(0.0)
    c3 = chi * chi * chi
    den = CN1 - c3
    return wp.float64(6.0) * CN1 * chi * chi / (den * den)


@wp.func
def sa_source_tangent(U: vec6d, G: mat36d, d: wp.float64, mu: wp.float64, dU: vec6d, dG: mat36d, dmu: wp.float64,
                      c_mu: wp.float64, ft2_on: int) -> wp.vec2d:
    """SA-neg source :math:`S` and its derivative along :math:`(\\delta U, \\delta\\nabla U, \\delta\\mu)`.

    Returns ``(S, dS)``. ``mu`` is the laminar viscosity at the point and
    ``dmu`` its perturbation (the caller differentiates :math:`\\mu(T)`), ``d``
    the wall distance (positive).
    """
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    rho = U[0]
    drho = dU[0]
    q = U[5]
    dq = dU[5]
    nut = q / rho
    dnut = (dq - nut * drho) / rho
    nu = mu / rho
    dnu = (dmu - nu * drho) / rho
    chi = q / mu
    dchi = (dq - chi * dmu) / mu
    u = wp.vec3d(U[1], U[2], U[3]) / rho
    du = (wp.vec3d(dU[1], dU[2], dU[3]) - u * drho) / rho

    # velocity gradient Gu[j, i] = d_j u_i and the vorticity
    Gu = wp.mat33d()
    dGu = wp.mat33d()
    for j in range(3):
        for i in range(3):
            Gu[j, i] = (G[j, 1 + i] - u[i] * G[j, 0]) / rho
            dGu[j, i] = (dG[j, 1 + i] - du[i] * G[j, 0] - u[i] * dG[j, 0] - Gu[j, i] * drho) / rho
    w = wp.vec3d(Gu[1, 2] - Gu[2, 1], Gu[2, 0] - Gu[0, 2], Gu[0, 1] - Gu[1, 0])
    dw = wp.vec3d(dGu[1, 2] - dGu[2, 1], dGu[2, 0] - dGu[0, 2], dGu[0, 1] - dGu[1, 0])
    Om = wp.length(w)
    dOm = zero
    if Om > zero:
        dOm = wp.dot(w, dw) / Om

    # conservative-form cross terms
    gnu = wp.vec3d()
    dgnu = wp.vec3d()
    grho = wp.vec3d(G[0, 0], G[1, 0], G[2, 0])
    dgrho = wp.vec3d(dG[0, 0], dG[1, 0], dG[2, 0])
    for j in range(3):
        gnu[j] = (G[j, 5] - nut * G[j, 0]) / rho
        dgnu[j] = (dG[j, 5] - dnut * G[j, 0] - nut * dG[j, 0] - gnu[j] * drho) / rho
    fn = sa_fn(chi)
    dfn = sa_fn_dchi(chi) * dchi
    gg = wp.dot(gnu, gnu)
    rg = wp.dot(grho, gnu)
    cs = c_mu / SIGMA
    cross = cs * (CB2 * rho * gg - (nu + nut * fn) * rg)
    dcross = cs * (CB2 * (drho * gg + wp.float64(2.0) * rho * wp.dot(gnu, dgnu))
                   - (dnu + dnut * fn + nut * dfn) * rg - (nu + nut * fn) * (wp.dot(dgrho, gnu) + wp.dot(grho, dgnu)))

    d2 = d * d
    P = zero
    dP = zero
    Dn = zero
    dDn = zero
    if q >= zero:
        c3 = chi * chi * chi
        den = c3 + CV1_3
        fv1 = c3 / den
        dfv1 = wp.float64(3.0) * chi * chi * CV1_3 / (den * den) * dchi
        b = one + chi * fv1
        fv2 = one - chi / b
        dfv2 = -(dchi - chi * chi * dfv1) / (b * b)
        Sb = c_mu * nut * fv2 / (KAPPA2 * d2)
        dSb = c_mu * (dnut * fv2 + nut * dfv2) / (KAPPA2 * d2)
        St = Om + Sb
        dSt = dOm + dSb
        if Sb < -CV2 * Om:
            num = Om * (CV2 * CV2 * Om + CV3 * Sb)
            dnum = dOm * (CV2 * CV2 * Om + CV3 * Sb) + Om * (CV2 * CV2 * dOm + CV3 * dSb)
            dd = (CV3 - wp.float64(2.0) * CV2) * Om - Sb
            ddd = (CV3 - wp.float64(2.0) * CV2) * dOm - dSb
            St = Om + num / dd
            dSt = dOm + (dnum * dd - num * ddd) / (dd * dd)
        r = RLIM
        dr = zero
        if St > zero:
            r = c_mu * nut / (St * KAPPA2 * d2)
            dr = c_mu * (dnut * St - nut * dSt) / (St * St * KAPPA2 * d2)
            if r > RLIM:
                r = RLIM
                dr = zero
        r5 = r * r * r * r * r
        g = r + CW2 * (r5 * r - r)
        dg = dr * (one + CW2 * (wp.float64(6.0) * r5 - one))
        g6 = g * g * g * g * g * g
        fac = wp.pow((one + CW3_6) / (g6 + CW3_6), wp.float64(1.0) / wp.float64(6.0))
        fw = g * fac
        dfw = fac * CW3_6 / (g6 + CW3_6) * dg
        ft2 = zero
        dft2 = zero
        if ft2_on != 0:
            ft2 = CT3 * wp.exp(-CT4 * chi * chi)
            dft2 = wp.float64(-2.0) * CT4 * chi * dchi * ft2
        P = CB1 * (one - ft2) * St * nut
        dP = CB1 * (-dft2 * St * nut + (one - ft2) * (dSt * nut + St * dnut))
        cd = CW1 * fw - CB1 / KAPPA2 * ft2
        dcd = CW1 * dfw - CB1 / KAPPA2 * dft2
        Dn = c_mu * cd * nut * nut / d2
        dDn = c_mu * (dcd * nut * nut + cd * wp.float64(2.0) * nut * dnut) / d2
    else:
        P = CB1 * (one - CT3) * Om * nut
        dP = CB1 * (one - CT3) * (dOm * nut + Om * dnut)
        Dn = -c_mu * CW1 * nut * nut / d2
        dDn = -c_mu * CW1 * wp.float64(2.0) * nut * dnut / d2
    S = rho * (P - Dn) + cross
    dS = drho * (P - Dn) + rho * (dP - dDn) + dcross
    return wp.vec2d(S, dS)


@wp.func
def sa_source(U: vec6d, G: mat36d, d: wp.float64, mu: wp.float64, c_mu: wp.float64, ft2_on: int) -> wp.float64:
    """SA-neg source :math:`S(U, \\nabla U, d)` (see the module description)."""
    return sa_source_tangent(U, G, d, mu, vec6d(), mat36d(), wp.float64(0.0), c_mu, ft2_on)[0]


# ----------------------------------------------------------------------------
# NumPy reference (complex-step friendly)
# ----------------------------------------------------------------------------
def sa_source_numpy(U: np.ndarray, G: np.ndarray, d, mu, c_mu: float, ft2: bool = True) -> np.ndarray:
    """SA-neg source term (NumPy reference; works with complex arrays).

    Branches are chosen from real parts, so complex-step derivatives are exact
    away from branch switches.

    Parameters
    ----------
    U : numpy.ndarray
        States, shape ``(..., 6)``.
    G : numpy.ndarray
        Gradients, shape ``(..., 3, 6)``.
    d : array_like
        Wall distance, shape ``(...)``.
    mu : array_like
        Laminar viscosity, shape ``(...)``.
    c_mu : float
        :math:`M_\\infty/Re`.
    ft2 : bool, optional
        Include the :math:`f_{t2}` terms.

    Returns
    -------
    numpy.ndarray
        :math:`S`, shape ``(...)``.
    """
    c = SA_CONSTANTS
    rho = U[..., 0]
    q = U[..., 5]
    nut = q / rho
    nu = mu / rho
    chi = q / mu
    u = U[..., 1:4] / rho[..., None]
    Gu = (G[..., :, 1:4] - G[..., :, 0:1] * u[..., None, :]) / rho[..., None, None]
    w = np.stack([Gu[..., 1, 2] - Gu[..., 2, 1], Gu[..., 2, 0] - Gu[..., 0, 2], Gu[..., 0, 1] - Gu[..., 1, 0]], -1)
    Om = np.sqrt(np.sum(w * w, axis=-1))
    grho = G[..., :, 0]
    gnu = (G[..., :, 5] - nut[..., None] * grho) / rho[..., None]
    neg_chi = np.real(chi) < 0
    fn = np.where(neg_chi, (c["cn1"] + chi**3) / (c["cn1"] - chi**3), 1.0)
    cross = c_mu / c["sigma"] * (c["cb2"] * rho * np.sum(gnu * gnu, -1) - (nu + nut * fn) * np.sum(grho * gnu, -1))
    d2 = np.asarray(d) ** 2
    k2 = c["kappa"] ** 2
    fv1 = chi**3 / (chi**3 + c["cv1"] ** 3)
    fv2 = 1.0 - chi / (1.0 + chi * fv1)
    Sb = c_mu * nut * fv2 / (k2 * d2)
    alt = Om + Om * (c["cv2"] ** 2 * Om + c["cv3"] * Sb) / ((c["cv3"] - 2.0 * c["cv2"]) * Om - Sb)
    St = np.where(np.real(Sb) >= -c["cv2"] * np.real(Om), Om + Sb, alt)
    pos_st = np.real(St) > 0
    r = np.where(pos_st, c_mu * nut / np.where(pos_st, St, 1.0) / (k2 * d2), c["rlim"])
    r = np.where(np.real(r) > c["rlim"], c["rlim"], r)
    g = r + c["cw2"] * (r**6 - r)
    fw = g * ((1.0 + c["cw3"] ** 6) / (g**6 + c["cw3"] ** 6)) ** (1.0 / 6.0)
    ft2v = c["ct3"] * np.exp(-c["ct4"] * chi**2) if ft2 else 0.0 * chi
    P_pos = c["cb1"] * (1.0 - ft2v) * St * nut
    D_pos = c_mu * (c["cw1"] * fw - c["cb1"] / k2 * ft2v) * nut**2 / d2
    P_neg = c["cb1"] * (1.0 - c["ct3"]) * Om * nut
    D_neg = -c_mu * c["cw1"] * nut**2 / d2
    neg = np.real(q) < 0
    P = np.where(neg, P_neg, P_pos)
    Dn = np.where(neg, D_neg, D_pos)
    return rho * (P - Dn) + cross
