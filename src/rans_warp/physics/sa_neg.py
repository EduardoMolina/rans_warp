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

Corrections (named as in the NASA Turbulence Modeling Resource; any
combination, :class:`SAModel`):

* **RC** (:cite:t:`shur2000`): the production becomes
  :math:`c_{b1}(f_{r1} - f_{t2})\tilde S\tilde\nu` (positive branch), with

  .. math::

     f_{r1} = (1 + c_{r1})\frac{2r^*}{1 + r^*}\big[1 - c_{r3}\tan^{-1}(c_{r2}\tilde r)\big] - c_{r1},
     \qquad r^* = \frac{S}{\omega},\qquad
     \tilde r = \frac{2\omega_{ik}S_{jk}}{D^4}\frac{DS_{ij}}{Dt},

  :math:`S_{ij} = (\partial_j u_i + \partial_i u_j)/2`,
  :math:`\omega_{ij} = (\partial_j u_i - \partial_i u_j)/2`,
  :math:`S^2 = 2S_{ij}S_{ij}`, :math:`\omega^2 = 2\omega_{ij}\omega_{ij}`,
  :math:`D^2 = (S^2 + \omega^2)/2`, :math:`c_{r1} = 1`, :math:`c_{r2} = 12`,
  :math:`c_{r3} = 1`. Steady flows in a non-rotating frame:
  :math:`DS_{ij}/Dt = u_k\partial_k S_{ij}` (no time term, no frame
  rotation). The caller supplies :math:`\partial_k S_{ij}` (second
  derivatives of the velocity, which P1 elements lack; the discretization
  recovers them). :math:`2r^*/(1 + r^*)` is evaluated as
  :math:`2S/(S + \omega)` and set to 1 where :math:`S = \omega = 0`, and
  :math:`\tilde r = 0` where :math:`D = 0`, so :math:`f_{r1} = 1` in uniform
  flow. The negative branch is unchanged.
* **QCR2000** (:cite:t:`spalart2000qcr`): a change of the turbulent stress,
  in :func:`rans_warp.physics.viscous.viscous_flux`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import warp as wp

from rans_warp.types import mat36d, vec6d

__all__ = [
    "SA_CONSTANTS",
    "SAModel",
    "SAPartials",
    "parse_model_name",
    "sa_rotation_function",
    "sa_rotation_function_numpy",
    "sa_eddy_viscosity",
    "sa_eddy_viscosity_tangent",
    "sa_fn",
    "sa_fn_dchi",
    "sa_source",
    "sa_source_partials",
    "sa_source_numpy",
    "sa_source_tangent",
]

SA_CONSTANTS: dict[str, float] = {
    "cb1": 0.1355, "sigma": 2.0 / 3.0, "cb2": 0.622, "kappa": 0.41, "cw2": 0.3, "cw3": 2.0, "cv1": 7.1,
    "ct3": 1.2, "ct4": 0.5, "cn1": 16.0, "cv2": 0.7, "cv3": 0.9, "rlim": 10.0,
    "cr1": 1.0, "cr2": 12.0, "cr3": 1.0, "ccr1": 0.3,
}
"""Model constants of SA-neg (:cite:t:`allmaras2012`), of the RC correction
(:math:`c_{r1}, c_{r2}, c_{r3}`) and of QCR2000 (:math:`c_{cr1}`); :math:`c_{w1}` follows from them."""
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
CR1 = wp.constant(wp.float64(_c["cr1"]))
CR2 = wp.constant(wp.float64(_c["cr2"]))
CR3 = wp.constant(wp.float64(_c["cr3"]))
CCR1 = wp.constant(wp.float64(_c["ccr1"]))
D4_FLOOR = wp.constant(wp.float64(1.0e-200))  # D^4 below which r~ = 0

_NAME_TOKENS = ("noft2", "qcr2000", "qcr", "neg", "rc")


def parse_model_name(name: str) -> dict[str, bool]:
    """Options of a Spalart-Allmaras model name.

    The name is the base model ``sa`` (always SA-neg here, ``neg`` is
    optional) followed by corrections in any order: ``rc``, ``qcr`` (or
    ``qcr2000``) and ``noft2``. Case, ``-``, ``_`` and spaces are ignored, so
    ``"SA-neg-RC-QCR2000"``, ``"sa-rc-qcr"``, ``"sarcqcr"`` and ``"sa_qcr_rc"``
    name the same model.

    Parameters
    ----------
    name : str
        Model name.

    Returns
    -------
    dict
        ``{"rc": bool, "qcr2000": bool, "ft2": bool}``.

    Raises
    ------
    ValueError
        If the name is not of this form or repeats a correction.
    """
    key = "".join(ch for ch in str(name).lower() if ch not in "-_ ")
    if not key.startswith("sa"):
        raise ValueError(f"not a Spalart-Allmaras model name: {name!r}")
    rest, seen = key[2:], set()
    while rest:
        tok = next((t for t in _NAME_TOKENS if rest.startswith(t)), None)
        kind = "qcr" if tok in ("qcr", "qcr2000") else tok
        if tok is None or kind in seen:
            raise ValueError(f"invalid Spalart-Allmaras model name {name!r} (corrections: rc, qcr2000, noft2)")
        seen.add(kind)
        rest = rest[len(tok):]
    return {"rc": "rc" in seen, "qcr2000": "qcr" in seen, "ft2": "noft2" not in seen}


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
    rc : bool
        Rotation/curvature correction (SA-neg-RC, :cite:t:`shur2000`).
    qcr2000 : bool
        Quadratic constitutive relation, 2000 version (SA-neg-QCR2000, :cite:t:`spalart2000qcr`).
    """

    chi_inf: float = 3.0
    prandtl_turbulent: float = 0.9
    ft2: bool = True
    rc: bool = False
    qcr2000: bool = False

    def __post_init__(self):
        if not self.chi_inf >= 0.0 or not self.prandtl_turbulent > 0.0:
            raise ValueError("chi_inf must be non-negative and prandtl_turbulent positive")

    @classmethod
    def from_name(cls, name: str, **kwargs) -> "SAModel":
        """Model of a name such as ``"sa-neg-rc-qcr2000"`` (see :func:`parse_model_name`).

        Parameters
        ----------
        name : str
            Model name.
        **kwargs
            Other fields; ``rc``, ``qcr2000`` or ``ft2`` may be repeated if they
            agree with the name.

        Returns
        -------
        SAModel
            The model.

        Raises
        ------
        ValueError
            If the name is invalid or a keyword contradicts it.
        """
        opts = parse_model_name(name)
        for k, v in opts.items():
            if k in kwargs and bool(kwargs[k]) != v:
                raise ValueError(f"{k} = {kwargs[k]!r} contradicts the model name {name!r}")
        return cls(**{**kwargs, **opts})

    @property
    def name(self) -> str:
        """str: Name in the NASA TMR convention, e.g. ``"SA-neg-RC-QCR2000"``."""
        return ("SA-neg" + ("" if self.ft2 else "-noft2") + ("-RC" if self.rc else "")
                + ("-QCR2000" if self.qcr2000 else ""))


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
def _ddot(A: wp.mat33d, B: wp.mat33d) -> wp.float64:
    s = wp.float64(0.0)
    for i in range(3):
        for j in range(3):
            s += A[i, j] * B[i, j]
    return s


@wp.func
def sa_rotation_function(Gu: wp.mat33d, dGu: wp.mat33d, u: wp.vec3d, du: wp.vec3d, gSx: wp.mat33d, gSy: wp.mat33d,
                         gSz: wp.mat33d) -> wp.vec2d:
    """Rotation function :math:`f_{r1}` of SA-RC and its derivative.

    ``Gu[j, i]`` is :math:`\\partial_j u_i`; ``gSx``, ``gSy``, ``gSz`` are
    :math:`\\partial_k S_{ij}` for :math:`k = x, y, z`, held fixed in the
    derivative (:math:`DS_{ij}/Dt = u_k\\partial_k S_{ij}` still varies with
    :math:`u`). Returns ``(f_r1, df_r1)`` along :math:`(\\delta\\nabla u, \\delta u)`.
    """
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    half = wp.float64(0.5)
    two = wp.float64(2.0)
    S = wp.mat33d()
    W = wp.mat33d()
    dS = wp.mat33d()
    dW = wp.mat33d()
    for i in range(3):
        for j in range(3):  # du_i/dx_j = Gu[j, i]
            S[i, j] = half * (Gu[j, i] + Gu[i, j])
            W[i, j] = half * (Gu[j, i] - Gu[i, j])
            dS[i, j] = half * (dGu[j, i] + dGu[i, j])
            dW[i, j] = half * (dGu[j, i] - dGu[i, j])
    S2 = two * _ddot(S, S)
    W2 = two * _ddot(W, W)
    dS2 = wp.float64(4.0) * _ddot(S, dS)
    dW2 = wp.float64(4.0) * _ddot(W, dW)
    Sm = wp.sqrt(S2)
    Wm = wp.sqrt(W2)
    dSm = zero
    dWm = zero
    if Sm > zero:
        dSm = half * dS2 / Sm
    if Wm > zero:
        dWm = half * dW2 / Wm
    # 2 r*/(1 + r*) = 2 S/(S + omega)
    ratio = one
    dratio = zero
    den = Sm + Wm
    if den > zero:
        ratio = two * Sm / den
        dratio = two * (dSm * Wm - Sm * dWm) / (den * den)
    Ds = u[0] * gSx + u[1] * gSy + u[2] * gSz
    dDs = du[0] * gSx + du[1] * gSy + du[2] * gSz
    WS = W * wp.transpose(S)  # (W S^T)_ij = W_ik S_jk
    dWS = dW * wp.transpose(S) + W * wp.transpose(dS)
    num = two * _ddot(WS, Ds)
    dnum = two * (_ddot(dWS, Ds) + _ddot(WS, dDs))
    D2 = half * (S2 + W2)
    dD2 = half * (dS2 + dW2)
    D4 = D2 * D2
    rt = zero
    drt = zero
    if D4 > D4_FLOOR:
        rt = num / D4
        drt = (dnum - rt * two * D2 * dD2) / D4
    a = CR2 * rt
    at = wp.atan(a)
    dat = CR2 * drt / (one + a * a)
    f = (one + CR1) * ratio * (one - CR3 * at) - CR1
    df = (one + CR1) * (dratio * (one - CR3 * at) - ratio * CR3 * dat)
    return wp.vec2d(f, df)


@wp.func
def sa_source_tangent(U: vec6d, G: mat36d, d: wp.float64, mu: wp.float64, dU: vec6d, dG: mat36d, dmu: wp.float64,
                      c_mu: wp.float64, ft2_on: int, rc_on: int, gSx: wp.mat33d, gSy: wp.mat33d,
                      gSz: wp.mat33d) -> wp.vec2d:
    """SA-neg source :math:`S` and its derivative along :math:`(\\delta U, \\delta\\nabla U, \\delta\\mu)`.

    Returns ``(S, dS)``. ``mu`` is the laminar viscosity at the point and
    ``dmu`` its perturbation (the caller differentiates :math:`\\mu(T)`), ``d``
    the wall distance (positive). With ``rc_on`` the production includes
    :math:`f_{r1}` (:func:`sa_rotation_function`) with the strain-rate
    gradient ``gSx``, ``gSy``, ``gSz``, held fixed.
    """
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    rho = U[0]
    drho = dU[0]
    ri = one / rho
    mi = one / mu
    q = U[5]
    dq = dU[5]
    nut = q * ri
    dnut = ri * (dq - nut * drho)
    nu = mu * ri
    dnu = ri * (dmu - nu * drho)
    chi = q * mi
    dchi = mi * (dq - chi * dmu)
    u = ri * wp.vec3d(U[1], U[2], U[3])
    du = ri * (wp.vec3d(dU[1], dU[2], dU[3]) - u * drho)

    # velocity gradient Gu[j, i] = d_j u_i and the vorticity
    Gu = wp.mat33d()
    dGu = wp.mat33d()
    for j in range(3):
        for i in range(3):
            Gu[j, i] = ri * (G[j, 1 + i] - u[i] * G[j, 0])
            dGu[j, i] = ri * (dG[j, 1 + i] - du[i] * G[j, 0] - u[i] * dG[j, 0] - Gu[j, i] * drho)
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
        gnu[j] = ri * (G[j, 5] - nut * G[j, 0])
        dgnu[j] = ri * (dG[j, 5] - dnut * G[j, 0] - nut * dG[j, 0] - gnu[j] * drho)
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
        fac = wp.cbrt(wp.sqrt((one + CW3_6) / (g6 + CW3_6)))  # power 1/6, in far fewer operations than wp.pow
        fw = g * fac
        dfw = fac * CW3_6 / (g6 + CW3_6) * dg
        ft2 = zero
        dft2 = zero
        if ft2_on != 0:
            ft2 = CT3 * wp.exp(-CT4 * chi * chi)
            dft2 = wp.float64(-2.0) * CT4 * chi * dchi * ft2
        fr1 = one
        dfr1 = zero
        if rc_on != 0:
            fr = sa_rotation_function(Gu, dGu, u, du, gSx, gSy, gSz)
            fr1 = fr[0]
            dfr1 = fr[1]
        P = CB1 * (fr1 - ft2) * St * nut
        dP = CB1 * ((dfr1 - dft2) * St * nut + (fr1 - ft2) * (dSt * nut + St * dnut))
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


@wp.struct
class SAPartials:
    """Partial derivatives of the SA-neg source :math:`S(\\rho, \\tilde\\nu, \\mu, \\mathbf u, \\nabla\\mathbf u,
    \\nabla\\tilde\\nu, \\nabla\\rho)`.

    Attributes
    ----------
    rho, nut, mu : float64
        By the density, :math:`\\tilde\\nu` and the laminar viscosity.
    u : vec3d
        By the velocity (RC only).
    Gu : mat33d
        By the velocity gradient :math:`\\partial_j u_i` (rows: directions ``j``).
    gnu, grho : vec3d
        By the gradients of :math:`\\tilde\\nu` and of the density.
    """

    rho: wp.float64
    nut: wp.float64
    mu: wp.float64
    u: wp.vec3d
    Gu: wp.mat33d
    gnu: wp.vec3d
    grho: wp.vec3d


@wp.func
def sa_source_partials(U: vec6d, G: mat36d, d: wp.float64, mu: wp.float64, c_mu: wp.float64, ft2_on: int, rc_on: int,
                       gSx: wp.mat33d, gSy: wp.mat33d, gSz: wp.mat33d) -> SAPartials:
    """:class:`SAPartials` at a conservative state and gradient (arguments: see :func:`sa_source_tangent`).

    From derivatives along directions that change one argument at a time. Without RC the velocity gradient enters through
    the vorticity magnitude only, so one direction gives all nine derivatives.
    """
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    rho = U[0]
    ri = one / rho
    u = ri * wp.vec3d(U[1], U[2], U[3])
    nut = ri * U[5]
    Gu = wp.mat33d()
    gnu = wp.vec3d()
    for j in range(3):
        for i in range(3):
            Gu[j, i] = ri * (G[j, 1 + i] - u[i] * G[j, 0])
        gnu[j] = ri * (G[j, 5] - nut * G[j, 0])
    w = wp.vec3d(Gu[1, 2] - Gu[2, 1], Gu[2, 0] - Gu[0, 2], Gu[0, 1] - Gu[1, 0])
    Om = wp.length(w)
    if Om > zero:
        w = w / Om
    # change of the velocity gradient that changes the vorticity magnitude by one
    dOm = wp.float64(0.5) * wp.mat33d(zero, w[2], -w[1], -w[2], zero, w[0], w[1], -w[0], zero)
    out = SAPartials()
    calls = 4  # density, nu~, viscosity, vorticity
    if rc_on != 0:
        calls = 15  # density, nu~, viscosity, nine velocity derivatives, velocity
    for n in range(calls):  # not a constant: one copy of the source function in the kernel
        a = wp.where(n == 0, one, zero)
        b = wp.where(n == 1, one, zero)
        dU = vec6d(a, a * U[1] * ri, a * U[2] * ri, a * U[3] * ri, zero, a * nut + b * rho)
        dG = mat36d()
        for j in range(3):
            for i in range(3):
                g = a * Gu[j, i]
                if rc_on == 0:
                    g += wp.where(n == 3, rho * dOm[j, i], zero)
                else:
                    g += wp.where(n == 3 + 3 * j + i, rho, zero) + wp.where(n == 12 + i, G[j, 0], zero)
                dG[j, 1 + i] = g
            dG[j, 5] = a * gnu[j] + b * G[j, 0]
        if rc_on != 0:
            for i in range(3):
                dU[1 + i] += wp.where(n == 12 + i, rho, zero)
        dS = sa_source_tangent(U, G, d, mu, dU, dG, wp.where(n == 2, one, zero), c_mu, ft2_on, rc_on, gSx, gSy, gSz)[1]
        out.rho += a * dS
        out.nut += b * dS
        out.mu += wp.where(n == 2, dS, zero)
        if rc_on == 0:
            out.Gu += wp.where(n == 3, wp.float64(2.0) * dS, zero) * dOm
        else:
            for j in range(3):
                for i in range(3):
                    out.Gu[j, i] += wp.where(n == 3 + 3 * j + i, dS, zero)
            for i in range(3):
                out.u[i] += wp.where(n == 12 + i, dS, zero)
    cs = c_mu / SIGMA
    diff = cs * (mu * ri + nut * sa_fn(U[5] / mu))
    grho = wp.vec3d(G[0, 0], G[1, 0], G[2, 0])
    out.gnu = wp.float64(2.0) * cs * CB2 * rho * gnu - diff * grho
    out.grho = -diff * gnu
    return out


@wp.func
def sa_source(U: vec6d, G: mat36d, d: wp.float64, mu: wp.float64, c_mu: wp.float64, ft2_on: int, rc_on: int,
              gSx: wp.mat33d, gSy: wp.mat33d, gSz: wp.mat33d) -> wp.float64:
    """SA-neg source :math:`S(U, \\nabla U, d)` (see the module description)."""
    return sa_source_tangent(U, G, d, mu, vec6d(), mat36d(), wp.float64(0.0), c_mu, ft2_on, rc_on, gSx, gSy, gSz)[0]


# ----------------------------------------------------------------------------
# NumPy reference (complex-step friendly)
# ----------------------------------------------------------------------------
def sa_rotation_function_numpy(Gu: np.ndarray, u: np.ndarray, grad_strain: np.ndarray) -> np.ndarray:
    """Rotation function :math:`f_{r1}` of SA-RC (NumPy reference; works with complex arrays).

    Parameters
    ----------
    Gu : numpy.ndarray
        Velocity gradient ``(..., 3, 3)``, ``Gu[..., j, i]`` = :math:`\\partial_j u_i`.
    u : numpy.ndarray
        Velocity ``(..., 3)``.
    grad_strain : numpy.ndarray
        :math:`\\partial_k S_{ij}`, shape ``(..., 3, 3, 3)`` indexed ``[k, i, j]``.

    Returns
    -------
    numpy.ndarray
        :math:`f_{r1}`, shape ``(...)``.
    """
    c = SA_CONSTANTS
    A = np.swapaxes(Gu, -1, -2)  # A_ij = du_i/dx_j
    S = 0.5 * (A + np.swapaxes(A, -1, -2))
    W = 0.5 * (A - np.swapaxes(A, -1, -2))
    S2 = 2.0 * np.sum(S * S, axis=(-2, -1))
    W2 = 2.0 * np.sum(W * W, axis=(-2, -1))
    Sm, Wm = np.sqrt(S2), np.sqrt(W2)
    den = Sm + Wm
    pos = np.real(den) > 0
    ratio = np.where(pos, 2.0 * Sm / np.where(pos, den, 1.0), 1.0)
    Ds = np.einsum("...k,...kij->...ij", u, grad_strain)
    num = 2.0 * np.einsum("...ik,...jk,...ij->...", W, S, Ds)
    D4 = (0.5 * (S2 + W2)) ** 2
    big = np.real(D4) > 1.0e-200
    rt = np.where(big, num / np.where(big, D4, 1.0), 0.0)
    return (1.0 + c["cr1"]) * ratio * (1.0 - c["cr3"] * np.arctan(c["cr2"] * rt)) - c["cr1"]


def sa_source_numpy(U: np.ndarray, G: np.ndarray, d, mu, c_mu: float, ft2: bool = True,
                    grad_strain: np.ndarray | None = None) -> np.ndarray:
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
    grad_strain : numpy.ndarray, optional
        :math:`\\partial_k S_{ij}`, shape ``(..., 3, 3, 3)`` indexed ``[k, i, j]``:
        include the RC correction (SA-neg-RC); ``None`` for none.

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
    fr1 = 1.0 if grad_strain is None else sa_rotation_function_numpy(Gu, u, grad_strain)
    P_pos = c["cb1"] * (fr1 - ft2v) * St * nut
    D_pos = c_mu * (c["cw1"] * fw - c["cb1"] / k2 * ft2v) * nut**2 / d2
    P_neg = c["cb1"] * (1.0 - c["ct3"]) * Om * nut
    D_neg = -c_mu * c["cw1"] * nut**2 / d2
    neg = np.real(q) < 0
    P = np.where(neg, P_neg, P_pos)
    Dn = np.where(neg, D_neg, D_pos)
    return rho * (P - Dn) + cross
