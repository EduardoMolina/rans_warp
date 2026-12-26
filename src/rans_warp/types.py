"""Warp data types and solution-variable layout shared by all modules.

The solver stores, at every mesh node, the vector of conservative variables

.. math::

    U = (\\rho,\\; \\rho u,\\; \\rho v,\\; \\rho w,\\; \\rho E,\\; \\rho \\tilde\\nu)^T,

with the five mean-flow variables first and the Spalart-Allmaras working
variable last. All state, residual and Jacobian data are double precision.

Warp 1.19 has no predefined length-6 types, so they are built with
:func:`warp.types.vector` and :func:`warp.types.matrix`.
"""

from __future__ import annotations

from enum import IntEnum

import warp as wp

__all__ = [
    "NVAR",
    "NVAR_FLOW",
    "Var",
    "mat33d",
    "mat36d",
    "mat55d",
    "mat66d",
    "mat66f",
    "vec3d",
    "vec5d",
    "vec6d",
]

#: Total number of unknowns per node (5 mean-flow + 1 turbulence).
NVAR: int = 6

#: Number of mean-flow (Navier-Stokes) unknowns per node.
NVAR_FLOW: int = 5


class Var(IntEnum):
    """Index of each conservative variable inside a nodal state vector."""

    RHO = 0  #: density
    RHOU = 1  #: x-momentum
    RHOV = 2  #: y-momentum
    RHOW = 3  #: z-momentum
    RHOE = 4  #: total energy per unit volume
    RHONT = 5  #: density times the Spalart-Allmaras variable


#: 3-component double-precision vector (coordinates, velocities, gradients).
vec3d = wp.vec3d

#: 3x3 double-precision matrix (element Jacobians, velocity gradients).
mat33d = wp.mat33d

#: 5-component double-precision vector (mean-flow state).
vec5d = wp.types.vector(length=NVAR_FLOW, dtype=wp.float64)

#: 6-component double-precision vector (full nodal state / residual).
vec6d = wp.types.vector(length=NVAR, dtype=wp.float64)

#: 5x5 double-precision matrix (mean-flow flux Jacobians).
mat55d = wp.types.matrix(shape=(NVAR_FLOW, NVAR_FLOW), dtype=wp.float64)

#: 6x6 double-precision matrix (block of the coupled Jacobian).
mat66d = wp.types.matrix(shape=(NVAR, NVAR), dtype=wp.float64)

#: 6x6 single-precision matrix (stored factors of ``ilu_precision = "single"``, nothing else).
mat66f = wp.types.matrix(shape=(NVAR, NVAR), dtype=wp.float32)

#: 3x6 double-precision matrix: a flux tensor or state gradient, row j holding
#: the x_j component (``G[j, c]`` = :math:`\partial U_c / \partial x_j`).
mat36d = wp.types.matrix(shape=(3, NVAR), dtype=wp.float64)
