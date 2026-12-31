"""Wall resolution: :math:`y^+` of the first nodes above no-slip walls.

.. math:: y^+ = \\frac{\\rho_w u_\\tau y_1}{\\mu_w}, \\qquad u_\\tau = \\sqrt{\\tau_w/\\rho_w} ,

with the magnitude :math:`\\tau_w` of the viscous traction on the wall (the field ``skin_friction`` times
:math:`q_\\infty`), density and viscosity at the wall, and the wall distance :math:`y_1` of the first node. In the
nondimensional variables of the solver, with the Reynolds number per grid unit :math:`Re`,

.. math:: y^+ = Re\\, y_1\\, \\frac{\\sqrt{\\rho_w C_f/2}}{\\mu_w/\\mu_\\infty} .
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

__all__ = ["first_node_distance", "wall_y_plus"]


def first_node_distance(cells: Iterable[np.ndarray], wall_distance: np.ndarray) -> np.ndarray:
    """Wall distance :math:`y_1` of the first node above every wall node.

    It is the smallest distance among the nodes that share a cell with the wall node and are not on the wall
    themselves. In prism and hexahedron layers this is the height of the first cell.

    Parameters
    ----------
    cells : iterable of numpy.ndarray
        Connectivity ``(n_cells, nodes_per_cell)`` of every cell type.
    wall_distance : numpy.ndarray
        Distance of every node to the wall, zero on it.

    Returns
    -------
    numpy.ndarray
        One value per node: 0 away from the wall, NaN at wall nodes whose cells have all their nodes on the wall.
    """
    d = np.asarray(wall_distance, dtype=np.float64)
    wall = d <= 0.0
    first = np.where(wall, np.inf, 0.0)
    for conn in cells:
        conn = np.asarray(conn)
        on = wall[conn]
        conn, on = conn[on.any(axis=1)], on[on.any(axis=1)]
        if len(conn) == 0:
            continue
        above = np.where(on, np.inf, d[conn]).min(axis=1)
        np.minimum.at(first, conn[on], np.broadcast_to(above[:, None], conn.shape)[on])
    first[np.isinf(first)] = np.nan
    return first


def wall_y_plus(cells: Iterable[np.ndarray], wall_distance: np.ndarray, density: np.ndarray, pressure: np.ndarray,
                skin_friction: np.ndarray, gas, gamma: float = 1.4) -> np.ndarray:
    """:math:`y^+` of the first node above every no-slip wall node.

    Parameters
    ----------
    cells : iterable of numpy.ndarray
        Connectivity of every cell type.
    wall_distance, density, pressure : numpy.ndarray
        Nodal fields ``(n_nodes,)`` in the units of the output files.
    skin_friction : numpy.ndarray
        Viscous traction over :math:`q_\\infty`, ``(n_nodes, 3)``.
    gas : rans_warp.physics.viscous.ViscousGas
        Reynolds number per grid unit and viscosity law of the run.
    gamma : float, optional
        Ratio of specific heats.

    Returns
    -------
    numpy.ndarray
        One value per node, 0 away from the wall (NaN as in :func:`first_node_distance`).
    """
    y1 = first_node_distance(cells, wall_distance)
    rho = np.asarray(density, dtype=np.float64)
    T = gamma * np.asarray(pressure, dtype=np.float64) / rho  # over the free-stream temperature
    cf = np.linalg.norm(np.asarray(skin_friction, dtype=np.float64), axis=1)
    return gas.reynolds * y1 * np.sqrt(0.5 * rho * cf) / gas.viscosity(T)
