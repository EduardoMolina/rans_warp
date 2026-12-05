"""Calorically perfect gas, nondimensionalization and the free-stream state.

All flow quantities are nondimensional (see the theory manual, *Governing
equations*): density by :math:`\\rho_\\infty`, velocity by the free-stream
speed of sound :math:`a_\\infty`, pressure by :math:`\\rho_\\infty a_\\infty^2`.
The free stream is then :math:`\\rho = 1`, :math:`p = 1/\\gamma`,
:math:`a = 1`, :math:`|\\mathbf u| = M_\\infty`.

The conversions below work on NumPy arrays of shape ``(..., 6)`` (states) or
``(..., 3)`` (velocities); the device kernels use the ``@wp.func`` versions in
:mod:`rans_warp.physics.inviscid`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rans_warp.types import NVAR

__all__ = [
    "GAMMA",
    "FreeStream",
    "conservative_to_primitive",
    "entropy",
    "mach_number",
    "pressure",
    "primitive_to_conservative",
    "sound_speed",
]

#: Ratio of specific heats of air.
GAMMA: float = 1.4


def primitive_to_conservative(rho, vel, p, nut=0.0, gamma: float = GAMMA) -> np.ndarray:
    """Conservative state from primitive variables.

    Parameters
    ----------
    rho : array_like
        Density, shape ``(...)``.
    vel : array_like
        Velocity, shape ``(..., 3)``.
    p : array_like
        Pressure, shape ``(...)``.
    nut : array_like, optional
        Spalart-Allmaras variable :math:`\\tilde\\nu`, shape ``(...)``.
    gamma : float, optional
        Ratio of specific heats.

    Returns
    -------
    numpy.ndarray
        :math:`U = (\\rho, \\rho\\mathbf u, \\rho E, \\rho\\tilde\\nu)`, shape ``(..., 6)``.
    """
    rho = np.asarray(rho, dtype=np.float64)
    vel = np.asarray(vel, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    shape = np.broadcast_shapes(rho.shape, vel.shape[:-1], p.shape, np.shape(nut))
    U = np.empty((*shape, NVAR))
    U[..., 0] = rho
    U[..., 1:4] = rho[..., None] * vel
    U[..., 4] = p / (gamma - 1.0) + 0.5 * rho * np.sum(vel * vel, axis=-1)
    U[..., 5] = rho * nut
    return U


def conservative_to_primitive(U, gamma: float = GAMMA):
    """Primitive variables from a conservative state.

    Parameters
    ----------
    U : array_like
        States, shape ``(..., 6)``.
    gamma : float, optional
        Ratio of specific heats.

    Returns
    -------
    rho : numpy.ndarray
        Density.
    vel : numpy.ndarray
        Velocity, shape ``(..., 3)``.
    p : numpy.ndarray
        Pressure.
    nut : numpy.ndarray
        :math:`\\tilde\\nu`.
    """
    U = np.asarray(U, dtype=np.float64)
    rho = U[..., 0]
    vel = U[..., 1:4] / rho[..., None]
    p = (gamma - 1.0) * (U[..., 4] - 0.5 * rho * np.sum(vel * vel, axis=-1))
    return rho, vel, p, U[..., 5] / rho


def pressure(U, gamma: float = GAMMA) -> np.ndarray:
    """Pressure :math:`p = (\\gamma - 1)(\\rho E - \\tfrac12 \\rho |\\mathbf u|^2)`.

    Parameters
    ----------
    U : array_like
        States, shape ``(..., 6)``.
    gamma : float, optional
        Ratio of specific heats.

    Returns
    -------
    numpy.ndarray
        Pressure, shape ``(...)``.
    """
    return conservative_to_primitive(U, gamma)[2]


def sound_speed(U, gamma: float = GAMMA) -> np.ndarray:
    """Speed of sound :math:`a = \\sqrt{\\gamma p / \\rho}`.

    Parameters
    ----------
    U : array_like
        States, shape ``(..., 6)``.
    gamma : float, optional
        Ratio of specific heats.

    Returns
    -------
    numpy.ndarray
        Speed of sound.
    """
    rho, _, p, _ = conservative_to_primitive(U, gamma)
    return np.sqrt(gamma * p / rho)


def mach_number(U, gamma: float = GAMMA) -> np.ndarray:
    """Local Mach number :math:`|\\mathbf u| / a`.

    Parameters
    ----------
    U : array_like
        States, shape ``(..., 6)``.
    gamma : float, optional
        Ratio of specific heats.

    Returns
    -------
    numpy.ndarray
        Mach number.
    """
    _, vel, _, _ = conservative_to_primitive(U, gamma)
    return np.linalg.norm(vel, axis=-1) / sound_speed(U, gamma)


def entropy(U, gamma: float = GAMMA) -> np.ndarray:
    """Entropy measure :math:`s = p / \\rho^\\gamma` (equal to :math:`1/\\gamma` in the free stream).

    Parameters
    ----------
    U : array_like
        States, shape ``(..., 6)``.
    gamma : float, optional
        Ratio of specific heats.

    Returns
    -------
    numpy.ndarray
        :math:`p/\\rho^\\gamma`.
    """
    rho, _, p, _ = conservative_to_primitive(U, gamma)
    return p / rho**gamma


@dataclass(frozen=True)
class FreeStream:
    """Free-stream conditions in nondimensional form.

    The velocity direction follows the usual aerodynamic convention (x
    downstream, z up): :math:`\\mathbf u_\\infty = M_\\infty(\\cos\\alpha\\cos\\beta,
    -\\sin\\beta, \\sin\\alpha\\cos\\beta)`.

    Attributes
    ----------
    mach : float
        Free-stream Mach number :math:`M_\\infty`.
    alpha : float
        Angle of attack in degrees.
    beta : float
        Sideslip angle in degrees.
    nut : float
        Free-stream :math:`\\tilde\\nu` (nondimensional; 0 for inviscid runs).
    gamma : float
        Ratio of specific heats.
    """

    mach: float
    alpha: float = 0.0
    beta: float = 0.0
    nut: float = 0.0
    gamma: float = GAMMA

    def __post_init__(self):
        if not self.mach >= 0.0:
            raise ValueError("mach must be non-negative")

    @property
    def velocity(self) -> np.ndarray:
        """numpy.ndarray: Free-stream velocity vector."""
        a, b = np.radians(self.alpha), np.radians(self.beta)
        return self.mach * np.array([np.cos(a) * np.cos(b), -np.sin(b), np.sin(a) * np.cos(b)])

    @property
    def pressure(self) -> float:
        """float: Free-stream pressure :math:`1/\\gamma`."""
        return 1.0 / self.gamma

    @property
    def state(self) -> np.ndarray:
        """numpy.ndarray: Free-stream conservative state, shape ``(6,)``."""
        return primitive_to_conservative(1.0, self.velocity, self.pressure, self.nut, self.gamma)

    @property
    def dynamic_pressure(self) -> float:
        """float: :math:`\\tfrac12 \\rho_\\infty |\\mathbf u_\\infty|^2 = \\tfrac12 M_\\infty^2`."""
        return 0.5 * self.mach**2
