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
or is constant (:math:`\mu = 1`). The turbulence component is zero here
(milestone M6 adds it).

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

from rans_warp.physics.gas import GAMMA as _GAMMA
from rans_warp.types import mat36d, vec6d

__all__ = [
    "ViscousGas",
    "viscosity",
    "viscosity_dT",
    "viscous_flux",
    "viscous_flux_numpy",
    "viscous_flux_tangent",
]

GAMMA = wp.constant(wp.float64(_GAMMA))
GAMMA1 = wp.constant(wp.float64(_GAMMA - 1.0))

_LAWS = {"constant": 0, "sutherland": 1}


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

    def coefficients(self, mach: float) -> tuple[float, float]:
        """Scaling factors of the stress and heat flux.

        Parameters
        ----------
        mach : float
            Free-stream Mach number (positive).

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
        return c_mu, c_mu / ((_GAMMA - 1.0) * self.prandtl)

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


def viscous_flux_numpy(U: np.ndarray, G: np.ndarray, gas: ViscousGas, mach: float) -> np.ndarray:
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

    Returns
    -------
    numpy.ndarray
        :math:`F^v_j`, shape ``(..., 3, 6)``.
    """
    g = _GAMMA
    c_mu, c_q = gas.coefficients(mach)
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
    div = np.trace(Gu, axis1=-2, axis2=-1)
    eye = np.eye(3)
    tau = c_mu * mu[..., None, None] * (Gu + np.swapaxes(Gu, -1, -2) - 2.0 / 3.0 * div[..., None, None] * eye)
    F = np.zeros(np.broadcast_shapes(U.shape[:-1], G.shape[:-2]) + (3, 6), dtype=np.result_type(U, G))
    F[..., :, 1:4] = tau
    F[..., :, 4] = np.einsum("...ji,...i->...j", tau, u) + c_q * mu[..., None] * gT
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
def _velocity_gradient(G: mat36d, u: wp.vec3d, rho: wp.float64) -> wp.mat33d:
    Gu = wp.mat33d()
    for j in range(3):
        for i in range(3):
            Gu[j, i] = (G[j, 1 + i] - u[i] * G[j, 0]) / rho
    return Gu


@wp.func
def viscous_flux(U: vec6d, G: mat36d, c_mu: wp.float64, c_q: wp.float64, law: int, S: wp.float64) -> mat36d:
    """Viscous flux tensor :math:`F^v(U, \\nabla U)` (rows: directions)."""
    rho = U[0]
    u = wp.vec3d(U[1], U[2], U[3]) / rho
    uu = wp.dot(u, u)
    p = GAMMA1 * (U[4] - wp.float64(0.5) * rho * uu)
    T = GAMMA * p / rho
    Gu = _velocity_gradient(G, u, rho)
    div = Gu[0, 0] + Gu[1, 1] + Gu[2, 2]
    mu = viscosity(T, law, S)
    F = mat36d()
    for j in range(3):
        gp = GAMMA1 * (G[j, 4] - (u[0] * G[j, 1] + u[1] * G[j, 2] + u[2] * G[j, 3]) + wp.float64(0.5) * uu * G[j, 0])
        gT = (GAMMA * gp - T * G[j, 0]) / rho
        work = wp.float64(0.0)
        for i in range(3):
            s = Gu[j, i] + Gu[i, j]
            if i == j:
                s = s - (wp.float64(2.0) / wp.float64(3.0)) * div
            tau = c_mu * mu * s
            F[j, 1 + i] = tau
            work += u[i] * tau
        F[j, 4] = work + c_q * mu * gT
    return F


@wp.func
def viscous_flux_tangent(U: vec6d, G: mat36d, dU: vec6d, dG: mat36d, c_mu: wp.float64, c_q: wp.float64, law: int,
                         S: wp.float64) -> mat36d:
    """Directional derivative of :func:`viscous_flux` along :math:`(\\delta U, \\delta\\nabla U)` (forward mode)."""
    rho = U[0]
    drho = dU[0]
    u = wp.vec3d(U[1], U[2], U[3]) / rho
    du = (wp.vec3d(dU[1], dU[2], dU[3]) - u * drho) / rho
    uu = wp.dot(u, u)
    udu = wp.dot(u, du)
    p = GAMMA1 * (U[4] - wp.float64(0.5) * rho * uu)
    dp = GAMMA1 * (dU[4] - wp.dot(u, wp.vec3d(dU[1], dU[2], dU[3])) + wp.float64(0.5) * uu * drho)
    T = GAMMA * p / rho
    dT = (GAMMA * dp - T * drho) / rho
    mu = viscosity(T, law, S)
    dmu = viscosity_dT(T, law, S) * dT
    Gu = _velocity_gradient(G, u, rho)
    dGu = wp.mat33d()
    for j in range(3):
        for i in range(3):
            dGu[j, i] = (dG[j, 1 + i] - du[i] * G[j, 0] - u[i] * dG[j, 0] - Gu[j, i] * drho) / rho
    div = Gu[0, 0] + Gu[1, 1] + Gu[2, 2]
    ddiv = dGu[0, 0] + dGu[1, 1] + dGu[2, 2]
    dF = mat36d()
    for j in range(3):
        gm = wp.vec3d(G[j, 1], G[j, 2], G[j, 3])
        dgm = wp.vec3d(dG[j, 1], dG[j, 2], dG[j, 3])
        gp = GAMMA1 * (G[j, 4] - wp.dot(u, gm) + wp.float64(0.5) * uu * G[j, 0])
        dgp = GAMMA1 * (dG[j, 4] - wp.dot(du, gm) - wp.dot(u, dgm) + udu * G[j, 0]
                        + wp.float64(0.5) * uu * dG[j, 0])
        gT = (GAMMA * gp - T * G[j, 0]) / rho
        dgT = (GAMMA * dgp - dT * G[j, 0] - T * dG[j, 0] - gT * drho) / rho
        dwork = wp.float64(0.0)
        for i in range(3):
            s = Gu[j, i] + Gu[i, j]
            ds = dGu[j, i] + dGu[i, j]
            if i == j:
                s = s - (wp.float64(2.0) / wp.float64(3.0)) * div
                ds = ds - (wp.float64(2.0) / wp.float64(3.0)) * ddiv
            tau = c_mu * mu * s
            dtau = c_mu * (dmu * s + mu * ds)
            dF[j, 1 + i] = dtau
            dwork += du[i] * tau + u[i] * dtau
        dF[j, 4] = dwork + c_q * (dmu * gT + mu * dgT)
    return dF
