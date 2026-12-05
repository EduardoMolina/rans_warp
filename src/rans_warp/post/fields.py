"""Derived flow fields (density, velocity, pressure, Mach, pressure coefficient, entropy)."""

from __future__ import annotations

import numpy as np

from rans_warp.physics.gas import FreeStream, conservative_to_primitive

__all__ = ["flow_fields"]


def flow_fields(U: np.ndarray, freestream: FreeStream) -> dict[str, np.ndarray]:
    """Nodal output fields from conservative states.

    Parameters
    ----------
    U : numpy.ndarray
        States ``(n, 6)``.
    freestream : FreeStream
        Free-stream conditions (reference for :math:`C_p` and entropy).

    Returns
    -------
    dict of str to numpy.ndarray
        ``density``, ``velocity`` ``(n, 3)``, ``pressure``, ``mach``, ``cp``
        :math:`= (p - p_\\infty)/q_\\infty` (zero when :math:`M_\\infty = 0`) and
        ``entropy`` :math:`= (p/\\rho^\\gamma)/(p_\\infty/\\rho_\\infty^\\gamma) - 1`.
    """
    g = freestream.gamma
    rho, vel, p, nut = conservative_to_primitive(U, g)
    c = np.sqrt(g * p / rho)
    q = freestream.dynamic_pressure
    cp = (p - freestream.pressure) / q if q > 0 else np.zeros_like(p)
    return {
        "density": rho,
        "velocity": vel,
        "pressure": p,
        "mach": np.linalg.norm(vel, axis=1) / c,
        "cp": cp,
        "entropy": (p / rho**g) / freestream.pressure - 1.0,
    }
