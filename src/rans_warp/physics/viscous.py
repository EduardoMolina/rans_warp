r"""Viscous (Navier-Stokes) fluxes and their linearization, as Warp functions.

Nondimensional form (as in FUN3D): density by :math:`\rho_\infty`, velocity by
:math:`a_\infty`, temperature by :math:`T_\infty`, viscosity by
:math:`\mu_\infty`, lengths in grid units, and the Reynolds number
:math:`Re = \rho_\infty U_\infty L / \mu_\infty` *per grid unit*, based on the
free-stream speed. The temperature is :math:`T = \gamma p/\rho` (1 in the
free stream). The viscous flux in direction :math:`x_j` is

.. math::

   F^v_j = \begin{pmatrix} 0 \\ \tau_{ij} \\ u_i\tau_{ij} - q_j \\ 0 \end{pmatrix},
   \qquad
   \tau_{ij} = c_\mu\,\mu\Big(\partial_j u_i + \partial_i u_j - \tfrac23\delta_{ij}\nabla\cdot\mathbf u\Big),
   \qquad
   q_j = -c_q\,\mu\,\partial_j T,

with :math:`c_\mu = M_\infty/Re` and :math:`c_q = c_\mu/((\gamma-1)Pr)`. The
viscosity follows Sutherland's law,
:math:`\mu = T^{3/2}(1 + S)/(T + S)` with :math:`S = 110.4\,\mathrm K/T_\infty`,
or is constant (:math:`\mu = 1`).

In RANS runs (:attr:`ViscousParams.turb` = 1) the Spalart-Allmaras eddy
viscosity :math:`\mu_t` (:func:`rans_warp.physics.sa_neg.sa_eddy_viscosity`)
is added: :math:`\mu \to \mu + \mu_t` in the stress and
:math:`c_q\mu \to c_q\mu + c_{qt}\mu_t` in the heat flux, with
:math:`c_{qt} = c_\mu/((\gamma-1)Pr_t)`, and the sixth component carries the
SA diffusion flux
:math:`F^v_{j,6} = (c_\mu/\sigma)(\mu + \rho\tilde\nu f_n)\,\partial_j\tilde\nu`.
With QCR2000 (:attr:`rans_warp.physics.sa_neg.SAModel.qcr2000`,
:cite:t:`spalart2000qcr`) the turbulent part of the stress,
:math:`\tau^t_{ij} = c_\mu\mu_t(\partial_j u_i + \partial_i u_j - \tfrac23\delta_{ij}\nabla\cdot\mathbf u)`,
is replaced by

.. math::

   \tau^t_{ij} - c_{cr1}\big(O_{ik}\tau^t_{jk} + O_{jk}\tau^t_{ik}\big),\qquad
   O_{ik} = \frac{\partial_k u_i - \partial_i u_k}{\sqrt{\partial_n u_m\,\partial_n u_m}},

:math:`c_{cr1} = 0.3` (:math:`O = 0` where the velocity gradient vanishes);
the stress work in the energy flux uses the modified stress, the heat flux
is unchanged. Kernels receive the coefficients in a :class:`ViscousParams` struct.

The flux is a function of the state and its gradient,
:math:`F^v(U, \nabla U)`, and the code needs its exact linearization. Warp
has no forward-mode differentiation, so :func:`viscous_flux_tangent` is the
hand-written forward mode: given a perturbation :math:`(\delta U, \delta\nabla U)`
it returns :math:`\delta F^v`, propagating the derivative through every
intermediate quantity (velocity, pressure, temperature, their gradients and
:math:`\mu(T)`). It is checked against complex-step derivatives of the NumPy
reference :func:`viscous_flux_numpy`.

Gradients and flux tensors are ``mat36d`` (:data:`rans_warp.types.mat36d`):
row :math:`j` holds the :math:`x_j` component of all six variables.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import warp as wp

from rans_warp.physics.gas import GAMMA as _AIR, kernel_constants
from rans_warp.physics.sa_neg import (
    CCR1, SA_CONSTANTS, SIGMA, sa_eddy_viscosity, sa_eddy_viscosity_tangent, sa_fn, sa_fn_dchi,
)
from rans_warp.types import mat36d, vec6d

__all__ = [
    "ViscousGas",
    "ViscousParams",
    "viscous_params",
    "ViscousPoint",
    "viscosity",
    "viscosity_dT",
    "viscous_flux",
    "viscous_flux_dgradient",
    "viscous_flux_dstate",
    "viscous_flux_numpy",
    "viscous_flux_tangent",
    "viscous_point",
]

GAMMA, GAMMA1 = kernel_constants()

_LAWS = {"constant": 0, "sutherland": 1}


@wp.struct
class ViscousParams:
    """Coefficients of the viscous flux passed to kernels.

    Attributes
    ----------
    c_mu : float64
        :math:`M_\\infty/Re` (0 for inviscid flow).
    c_q : float64
        Laminar heat-flux factor :math:`c_\\mu/((\\gamma-1)Pr)`.
    c_qt : float64
        Turbulent heat-flux factor :math:`c_\\mu/((\\gamma-1)Pr_t)`.
    law : int32
        0: constant viscosity, 1: Sutherland's law.
    S : float64
        Nondimensional Sutherland constant.
    turb : int32
        1 for Spalart-Allmaras RANS (eddy viscosity and SA diffusion), 0 for laminar flow.
    ft2 : int32
        1 to include the :math:`f_{t2}` terms of the SA source.
    rc : int32
        1 for the rotation/curvature correction of the SA source (SA-RC).
    qcr : int32
        1 for the QCR2000 turbulent stress.
    """

    c_mu: wp.float64
    c_q: wp.float64
    c_qt: wp.float64
    law: wp.int32
    S: wp.float64
    turb: wp.int32
    ft2: wp.int32
    rc: wp.int32
    qcr: wp.int32


@dataclass(frozen=True)
class ViscousGas:
    """Transport properties of the gas and the Reynolds number.

    Attributes
    ----------
    reynolds : float
        Reynolds number per grid unit, based on the free-stream speed.
    prandtl : float
        Laminar Prandtl number.
    viscosity_law : {"sutherland", "constant"}
        Viscosity law.
    sutherland_temperature : float
        Sutherland's temperature in kelvin.
    reference_temperature : float
        Free-stream temperature :math:`T_\\infty` in kelvin.
    """

    reynolds: float
    prandtl: float = 0.72
    viscosity_law: str = "sutherland"
    sutherland_temperature: float = 110.4
    reference_temperature: float = 288.15

    def __post_init__(self):
        if not self.reynolds > 0.0 or not self.prandtl > 0.0:
            raise ValueError("reynolds and prandtl must be positive")
        if self.viscosity_law not in _LAWS:
            raise ValueError(f"viscosity_law must be one of {sorted(_LAWS)}, got {self.viscosity_law!r}")
        if not self.reference_temperature > 0.0 or self.sutherland_temperature < 0.0:
            raise ValueError("invalid temperatures")

    @property
    def law_id(self) -> int:
        """int: 0 for constant viscosity, 1 for Sutherland's law (kernel argument)."""
        return _LAWS[self.viscosity_law]

    @property
    def sutherland_constant(self) -> float:
        """float: Nondimensional Sutherland constant :math:`S = T_S / T_\\infty`."""
        return self.sutherland_temperature / self.reference_temperature

    def coefficients(self, mach: float, gamma: float = _AIR) -> tuple[float, float]:
        """Scaling factors of the stress and heat flux.

        Parameters
        ----------
        mach : float
            Free-stream Mach number (positive).
        gamma : float, optional
            Ratio of specific heats.

        Returns
        -------
        c_mu, c_q : float
            :math:`M_\\infty/Re` and :math:`M_\\infty/(Re\\,(\\gamma-1)Pr)`.

        Raises
        ------
        ValueError
            If ``mach`` is not positive.
        """
        if not mach > 0.0:
            raise ValueError("A viscous flow needs a positive free-stream Mach number (Re is based on it).")
        c_mu = mach / self.reynolds
        return c_mu, c_mu / ((gamma - 1.0) * self.prandtl)

    def viscosity(self, T):
        """Nondimensional viscosity :math:`\\mu(T)` (NumPy, works with complex arrays).

        Parameters
        ----------
        T : array_like
            Nondimensional temperature.

        Returns
        -------
        numpy.ndarray
            :math:`\\mu`.
        """
        T = np.asarray(T)
        if self.law_id == 0:
            return np.ones_like(T)
        S = self.sutherland_constant
        return T**1.5 * (1.0 + S) / (T + S)


def viscous_params(gas: ViscousGas | None, mach: float = 0.0, turbulence=None, gamma: float = _AIR) -> ViscousParams:
    """Build the kernel struct of the viscous coefficients.

    Parameters
    ----------
    gas : ViscousGas or None
        Transport properties; ``None`` gives the inviscid (all-zero) struct.
    mach : float, optional
        Free-stream Mach number.
    turbulence : rans_warp.physics.sa_neg.SAModel, optional
        Spalart-Allmaras options for RANS; ``None`` for laminar flow.
    gamma : float, optional
        Ratio of specific heats.

    Returns
    -------
    ViscousParams
        The struct.
    """
    p = ViscousParams()
    p.c_mu = p.c_q = p.c_qt = p.S = wp.float64(0.0)
    p.law = p.turb = p.ft2 = p.rc = p.qcr = 0
    if gas is None:
        return p
    c_mu, c_q = gas.coefficients(mach, gamma)
    p.c_mu, p.c_q = wp.float64(c_mu), wp.float64(c_q)
    p.law, p.S = gas.law_id, wp.float64(gas.sutherland_constant)
    if turbulence is not None:
        p.turb = 1
        p.ft2 = int(turbulence.ft2)
        p.rc = int(turbulence.rc)
        p.qcr = int(turbulence.qcr2000)
        p.c_qt = wp.float64(c_mu / ((gamma - 1.0) * turbulence.prandtl_turbulent))
    return p


def viscous_flux_numpy(U: np.ndarray, G: np.ndarray, gas: ViscousGas, mach: float, turbulence=None, gamma: float = _AIR) -> np.ndarray:
    """Viscous flux tensor (NumPy reference; works with complex arrays).

    Parameters
    ----------
    U : numpy.ndarray
        States, shape ``(..., 6)``.
    G : numpy.ndarray
        State gradients, shape ``(..., 3, 6)`` (``G[..., j, c]`` = :math:`\\partial_j U_c`).
    gas : ViscousGas
        Transport properties.
    mach : float
        Free-stream Mach number.
    turbulence : rans_warp.physics.sa_neg.SAModel, optional
        Add the Spalart-Allmaras eddy viscosity and diffusion flux.
    gamma : float, optional
        Ratio of specific heats.

    Returns
    -------
    numpy.ndarray
        :math:`F^v_j`, shape ``(..., 3, 6)``.
    """
    g = gamma
    c_mu, c_q = gas.coefficients(mach, gamma)
    rho = U[..., 0]
    u = U[..., 1:4] / rho[..., None]
    p = (g - 1.0) * (U[..., 4] - 0.5 * rho * np.sum(u * u, axis=-1))
    T = g * p / rho
    grho = G[..., :, 0]
    Gu = (G[..., :, 1:4] - grho[..., :, None] * u[..., None, :]) / rho[..., None, None]  # [j, i] = d_j u_i
    gp = (g - 1.0) * (G[..., :, 4] - np.einsum("...ji,...i->...j", G[..., :, 1:4], u)
                      + 0.5 * np.sum(u * u, axis=-1)[..., None] * grho)
    gT = (g * gp - T[..., None] * grho) / rho[..., None]
    mu = gas.viscosity(T)
    mut = 0.0 * mu
    k = c_q * mu
    if turbulence is not None:
        sa = SA_CONSTANTS
        q = U[..., 5]
        chi = q / mu
        mut = np.where(np.real(q) > 0, q * chi**3 / (chi**3 + sa["cv1"] ** 3), 0.0)
        k = k + c_mu / ((g - 1.0) * turbulence.prandtl_turbulent) * mut
    div = np.trace(Gu, axis1=-2, axis2=-1)
    eye = np.eye(3)
    s = Gu + np.swapaxes(Gu, -1, -2) - 2.0 / 3.0 * div[..., None, None] * eye
    tau = c_mu * (mu + mut)[..., None, None] * s
    if turbulence is not None and turbulence.qcr2000:
        tau_t = c_mu * mut[..., None, None] * s
        norm = np.sqrt(np.sum(Gu * Gu, axis=(-2, -1)))
        pos = np.real(norm) > 0
        O = (np.swapaxes(Gu, -1, -2) - Gu) / np.where(pos, norm, 1.0)[..., None, None]  # O_ik = (d_k u_i - d_i u_k)/|grad u|
        O = np.where(pos[..., None, None], O, 0.0)
        P = np.einsum("...ik,...jk->...ij", O, tau_t)
        tau = tau - SA_CONSTANTS["ccr1"] * (P + np.swapaxes(P, -1, -2))
    F = np.zeros(np.broadcast_shapes(U.shape[:-1], G.shape[:-2]) + (3, 6), dtype=np.result_type(U, G))
    F[..., :, 1:4] = tau
    F[..., :, 4] = np.einsum("...ji,...i->...j", tau, u) + k[..., None] * gT
    if turbulence is not None:
        nut = q / rho
        fn = np.where(np.real(chi) < 0, (sa["cn1"] + chi**3) / (sa["cn1"] - chi**3), 1.0)
        gnu = (G[..., :, 5] - nut[..., None] * grho) / rho[..., None]
        F[..., :, 5] = c_mu / sa["sigma"] * (mu + q * fn)[..., None] * gnu
    return F


@wp.func
def viscosity(T: wp.float64, law: int, S: wp.float64) -> wp.float64:
    """Nondimensional viscosity: 1 (``law = 0``) or Sutherland's law (``law = 1``)."""
    if law == 0:
        return wp.float64(1.0)
    return T * wp.sqrt(T) * (wp.float64(1.0) + S) / (T + S)


@wp.func
def viscosity_dT(T: wp.float64, law: int, S: wp.float64) -> wp.float64:
    """Derivative :math:`d\\mu/dT` of :func:`viscosity`."""
    if law == 0:
        return wp.float64(0.0)
    return viscosity(T, law, S) * (wp.float64(1.5) / T - wp.float64(1.0) / (T + S))


@wp.func
def _velocity_gradient(G: mat36d, u: wp.vec3d, ri: wp.float64) -> wp.mat33d:
    Gu = wp.mat33d()
    for j in range(3):
        for i in range(3):
            Gu[j, i] = ri * (G[j, 1 + i] - u[i] * G[j, 0])
    return Gu


@wp.func
def _strain(Gu: wp.mat33d, div: wp.float64) -> wp.mat33d:
    """:math:`\\partial_j u_i + \\partial_i u_j - \\tfrac23\\delta_{ij}\\nabla\\cdot\\mathbf u` (symmetric)."""
    s = Gu + wp.transpose(Gu)
    for i in range(3):
        s[i, i] -= (wp.float64(2.0) / wp.float64(3.0)) * div
    return s


@wp.func
def _qcr_tangent(Gu: wp.mat33d, dGu: wp.mat33d, Tt: wp.mat33d, dTt: wp.mat33d) -> wp.mat33d:
    """Derivative of :func:`_qcr_stress` along :math:`(\\delta\\nabla u, \\delta\\tau^t)`."""
    n2 = wp.ddot(Gu, Gu)
    if n2 <= wp.float64(0.0):
        return wp.mat33d()
    n = wp.sqrt(n2)
    A = Gu - wp.transpose(Gu)  # A[i, k] = d_i u_k - d_k u_i: O = -A/n
    dA = dGu - wp.transpose(dGu)
    dn = wp.ddot(Gu, dGu) / n
    O = (wp.float64(-1.0) / n) * A
    dO = (wp.float64(-1.0) / n) * dA + (dn / n2) * A
    dP = dO * Tt + O * dTt
    return wp.float64(-1.0) * CCR1 * (dP + wp.transpose(dP))


@wp.func
def _qcr_stress(Gu: wp.mat33d, Tt: wp.mat33d) -> wp.mat33d:
    """QCR2000 change of the stress for the turbulent stress ``Tt``."""
    n2 = wp.ddot(Gu, Gu)
    if n2 <= wp.float64(0.0):
        return wp.mat33d()
    O = (wp.float64(-1.0) / wp.sqrt(n2)) * (Gu - wp.transpose(Gu))
    P = O * Tt
    return wp.float64(-1.0) * CCR1 * (P + wp.transpose(P))


@wp.func
def viscous_flux(U: vec6d, G: mat36d, p: ViscousParams) -> mat36d:
    """Viscous flux tensor :math:`F^v(U, \\nabla U)` (rows: directions)."""
    rho = U[0]
    ri = wp.float64(1.0) / rho  # products with the reciprocal: a division costs about ten multiplications
    u = ri * wp.vec3d(U[1], U[2], U[3])
    uu = wp.dot(u, u)
    pr = GAMMA1 * (U[4] - wp.float64(0.5) * rho * uu)
    T = GAMMA * pr * ri
    Gu = _velocity_gradient(G, u, ri)
    div = Gu[0, 0] + Gu[1, 1] + Gu[2, 2]
    mu = viscosity(T, p.law, p.S)
    mut = wp.float64(0.0)
    if p.turb != 0:
        mut = sa_eddy_viscosity(U[5], mu)
    mue = p.c_mu * (mu + mut)
    k = p.c_q * mu + p.c_qt * mut
    sm = _strain(Gu, div)
    Q = wp.mat33d()
    if p.qcr != 0:
        Q = _qcr_stress(Gu, (p.c_mu * mut) * sm)
    F = mat36d()
    for j in range(3):
        gp = GAMMA1 * (G[j, 4] - (u[0] * G[j, 1] + u[1] * G[j, 2] + u[2] * G[j, 3]) + wp.float64(0.5) * uu * G[j, 0])
        gT = ri * (GAMMA * gp - T * G[j, 0])
        work = wp.float64(0.0)
        for i in range(3):
            tau = mue * sm[j, i] + Q[i, j]
            F[j, 1 + i] = tau
            work += u[i] * tau
        F[j, 4] = work + k * gT
    if p.turb != 0:
        q = U[5]
        nut = q * ri
        dcoef = p.c_mu / SIGMA * (mu + q * sa_fn(q / mu)) * ri
        for j in range(3):
            F[j, 5] = dcoef * (G[j, 5] - nut * G[j, 0])
    return F


@wp.func
def viscous_flux_tangent(U: vec6d, G: mat36d, dU: vec6d, dG: mat36d, p: ViscousParams) -> mat36d:
    """Directional derivative of :func:`viscous_flux` along :math:`(\\delta U, \\delta\\nabla U)` (forward mode)."""
    rho = U[0]
    ri = wp.float64(1.0) / rho
    drho = dU[0]
    u = ri * wp.vec3d(U[1], U[2], U[3])
    du = ri * (wp.vec3d(dU[1], dU[2], dU[3]) - u * drho)
    uu = wp.dot(u, u)
    udu = wp.dot(u, du)
    pr = GAMMA1 * (U[4] - wp.float64(0.5) * rho * uu)
    dpr = GAMMA1 * (dU[4] - wp.dot(u, wp.vec3d(dU[1], dU[2], dU[3])) + wp.float64(0.5) * uu * drho)
    T = GAMMA * pr * ri
    dT = ri * (GAMMA * dpr - T * drho)
    mu = viscosity(T, p.law, p.S)
    dmu = viscosity_dT(T, p.law, p.S) * dT
    mut = wp.float64(0.0)
    dmut = wp.float64(0.0)
    if p.turb != 0:
        mut = sa_eddy_viscosity(U[5], mu)
        dmut = sa_eddy_viscosity_tangent(U[5], mu, dU[5], dmu)
    mue = p.c_mu * (mu + mut)
    dmue = p.c_mu * (dmu + dmut)
    k = p.c_q * mu + p.c_qt * mut
    dk = p.c_q * dmu + p.c_qt * dmut
    Gu = _velocity_gradient(G, u, ri)
    dGu = wp.mat33d()
    for j in range(3):
        for i in range(3):
            dGu[j, i] = ri * (dG[j, 1 + i] - du[i] * G[j, 0] - u[i] * dG[j, 0] - Gu[j, i] * drho)
    div = Gu[0, 0] + Gu[1, 1] + Gu[2, 2]
    ddiv = dGu[0, 0] + dGu[1, 1] + dGu[2, 2]
    sm = _strain(Gu, div)
    dsm = _strain(dGu, ddiv)
    Q = wp.mat33d()
    dQ = wp.mat33d()
    if p.qcr != 0:
        Tt = (p.c_mu * mut) * sm
        Q = _qcr_stress(Gu, Tt)
        dQ = _qcr_tangent(Gu, dGu, Tt, (p.c_mu * dmut) * sm + (p.c_mu * mut) * dsm)
    dF = mat36d()
    for j in range(3):
        gm = wp.vec3d(G[j, 1], G[j, 2], G[j, 3])
        dgm = wp.vec3d(dG[j, 1], dG[j, 2], dG[j, 3])
        gp = GAMMA1 * (G[j, 4] - wp.dot(u, gm) + wp.float64(0.5) * uu * G[j, 0])
        dgp = GAMMA1 * (dG[j, 4] - wp.dot(du, gm) - wp.dot(u, dgm) + udu * G[j, 0]
                        + wp.float64(0.5) * uu * dG[j, 0])
        gT = ri * (GAMMA * gp - T * G[j, 0])
        dgT = ri * (GAMMA * dgp - dT * G[j, 0] - T * dG[j, 0] - gT * drho)
        dwork = wp.float64(0.0)
        for i in range(3):
            tau = mue * sm[j, i] + Q[i, j]
            dtau = dmue * sm[j, i] + mue * dsm[j, i] + dQ[i, j]
            dF[j, 1 + i] = dtau
            dwork += du[i] * tau + u[i] * dtau
        dF[j, 4] = dwork + dk * gT + k * dgT
    if p.turb != 0:
        q = U[5]
        dq = dU[5]
        nut = q * ri
        dnut = ri * (dq - nut * drho)
        chi = q / mu
        dchi = (dq - chi * dmu) / mu
        fn = sa_fn(chi)
        dfn = sa_fn_dchi(chi) * dchi
        cs = p.c_mu / SIGMA
        dcoef = cs * (mu + q * fn)
        ddcoef = cs * (dmu + dq * fn + q * dfn)
        for j in range(3):
            gnu = ri * (G[j, 5] - nut * G[j, 0])
            dgnu = ri * (dG[j, 5] - dnut * G[j, 0] - nut * dG[j, 0] - gnu * drho)
            dF[j, 5] = ddcoef * gnu + dcoef * dgnu
    return dF


@wp.struct
class ViscousPoint:
    """What the derivatives of the viscous flux at one point share, in the primitive variables :math:`(p, u, T, \\tilde\\nu)`.

    Attributes
    ----------
    u : vec3d
        Velocity.
    strain : mat33d
        :math:`\\partial_j u_i + \\partial_i u_j - \\tfrac23\\delta_{ij}\\nabla\\cdot\\mathbf u`.
    qcr : mat33d
        QCR2000 stress per unit of :math:`c_\\mu\\mu_t` (zero without QCR).
    Gu : mat33d
        Velocity gradient (rows: directions).
    gT, gnu : vec3d
        Gradients of :math:`T` and :math:`\\tilde\\nu`.
    mue, mut, k, cnu : vec3d
        Total viscosity, eddy viscosity (both times :math:`c_\\mu`), heat conductivity and SA diffusivity: value, and
        derivatives by :math:`T` and by :math:`\\rho\\tilde\\nu`.
    """

    u: wp.vec3d
    strain: wp.mat33d
    qcr: wp.mat33d
    Gu: wp.mat33d
    gT: wp.vec3d
    gnu: wp.vec3d
    mue: wp.vec3d
    mut: wp.vec3d
    k: wp.vec3d
    cnu: wp.vec3d


@wp.func
def viscous_point(Q: vec6d, GQ: mat36d, q: wp.float64, p: ViscousParams) -> ViscousPoint:
    """:class:`ViscousPoint` for the primitive state ``Q``, its gradient ``GQ`` and :math:`q = \\rho\\tilde\\nu`."""
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    s = ViscousPoint()
    s.u = wp.vec3d(Q[1], Q[2], Q[3])
    Gu = wp.mat33d(GQ[0, 1], GQ[0, 2], GQ[0, 3], GQ[1, 1], GQ[1, 2], GQ[1, 3], GQ[2, 1], GQ[2, 2], GQ[2, 3])
    s.Gu = Gu
    s.strain = _strain(Gu, Gu[0, 0] + Gu[1, 1] + Gu[2, 2])
    s.gT = wp.vec3d(GQ[0, 4], GQ[1, 4], GQ[2, 4])
    mu = wp.vec3d(viscosity(Q[4], p.law, p.S), viscosity_dT(Q[4], p.law, p.S), zero)
    mut = wp.vec3d()
    if p.turb != 0:
        s.gnu = wp.vec3d(GQ[0, 5], GQ[1, 5], GQ[2, 5])
        mut = wp.vec3d(sa_eddy_viscosity(q, mu[0]), sa_eddy_viscosity_tangent(q, mu[0], zero, mu[1]),
                       sa_eddy_viscosity_tangent(q, mu[0], one, zero))
        mi = one / mu[0]
        chi = q * mi
        fn = sa_fn(chi)
        qdfn = q * sa_fn_dchi(chi) * mi
        s.cnu = p.c_mu / SIGMA * wp.vec3d(mu[0] + q * fn, mu[1] * (one - qdfn * chi), fn + qdfn)
    s.mue = p.c_mu * (mu + mut)
    s.mut = p.c_mu * mut
    s.k = p.c_q * mu + p.c_qt * mut
    if p.qcr != 0:
        s.qcr = _qcr_stress(Gu, s.strain)
    return s


@wp.func
def viscous_flux_dstate(s: ViscousPoint, v: vec6d, dq: wp.float64) -> mat36d:
    """Derivative of :func:`viscous_flux` along a change ``v`` of the primitive state at a fixed primitive gradient.

    ``dq`` is the change of :math:`\\rho\\tilde\\nu`.
    """
    du = wp.vec3d(v[1], v[2], v[3])
    dmut = s.mut[1] * v[4] + s.mut[2] * dq
    tau = s.mue[0] * s.strain + s.mut[0] * s.qcr  # symmetric
    dt = (s.mue[1] * v[4] + s.mue[2] * dq) * s.strain + dmut * s.qcr
    dk = s.k[1] * v[4] + s.k[2] * dq
    dc = s.cnu[1] * v[4] + s.cnu[2] * dq
    e = tau * du + dt * s.u + dk * s.gT
    return mat36d(wp.float64(0.0), dt[0, 0], dt[0, 1], dt[0, 2], e[0], dc * s.gnu[0],
                  wp.float64(0.0), dt[1, 0], dt[1, 1], dt[1, 2], e[1], dc * s.gnu[1],
                  wp.float64(0.0), dt[2, 0], dt[2, 1], dt[2, 2], e[2], dc * s.gnu[2])


@wp.func
def viscous_flux_dgradient(s: ViscousPoint, v: vec6d, k: int, qcr: int) -> mat36d:
    """Derivative of :func:`viscous_flux` along a change ``v`` of the primitive gradient in direction ``k``."""
    a = wp.vec3d(v[1], v[2], v[3])
    ds = wp.mat33d()
    for i in range(3):
        ds[k, i] += a[i]
        ds[i, k] += a[i]
    for i in range(3):
        ds[i, i] -= (wp.float64(2.0) / wp.float64(3.0)) * a[k]
    dt = s.mue[0] * ds
    if qcr != 0:
        dGu = wp.mat33d()
        for i in range(3):
            dGu[k, i] = a[i]
        dt += _qcr_tangent(s.Gu, dGu, s.mut[0] * s.strain, s.mut[0] * ds)
    e = dt * s.u
    dF = mat36d(wp.float64(0.0), dt[0, 0], dt[0, 1], dt[0, 2], e[0], wp.float64(0.0),
                wp.float64(0.0), dt[1, 0], dt[1, 1], dt[1, 2], e[1], wp.float64(0.0),
                wp.float64(0.0), dt[2, 0], dt[2, 1], dt[2, 2], e[2], wp.float64(0.0))
    dF[k, 4] += s.k[0] * v[4]
    dF[k, 5] = s.cnu[0] * v[5]
    return dF
