"""SUPG discretization of the Euler equations on mixed meshes (milestone M3).

Residual at node :math:`i` (steady part; the pseudo-time term is added by the
nonlinear solver):

.. math::

   R_i(U_h) = \\sum_e \\int_{\\Omega_e} \\Big[ -F_{\\nabla\\phi_i}(U_h)
      + A_{\\nabla\\phi_i}(U_h)\\, \\tau_e\\, Z(U_h)
      + \\nu_e\\, \\nabla\\phi_i \\cdot \\nabla U_h
      - \\phi_i S \\Big]\\, d\\Omega
      + \\int_{\\Gamma} \\phi_i\\, \\hat F(U_h, U_b, \\mathbf n)\\, d\\Gamma,

with :math:`F_{\\mathbf n} = n_j F_j`, :math:`A_{\\mathbf n} = n_j A_j`, the strong
residual :math:`Z = A_j(U_h)\\,\\partial_j U_h - S`, an optional source
:math:`S(\\mathbf x)` (manufactured solutions), the stabilization matrix

.. math::

   \\tau_e^{-1} = \\sum_{k \\in e} |A_{\\nabla\\phi_k}(U_c)|

and the YZ\\ :math:`\\beta` shock-capturing viscosity of :cite:t:`tezduyar2006`,

.. math::

   \\nu_e = C\\, \\|Y^{-1}Z\\| \\Big(\\sum_j \\|Y^{-1}\\partial_j U_h\\|^2\\Big)^{\\beta/2 - 1}
            \\Big(\\frac{h}{2}\\Big)^{\\beta},
   \\qquad h = 2\\Big(\\sum_k |\\mathbf j\\cdot\\nabla\\phi_k|\\Big)^{-1},\\
   \\mathbf j = \\frac{\\nabla\\rho_h}{|\\nabla\\rho_h|},

averaged over :math:`\\beta = 1` and :math:`\\beta = 2` by default. The
:math:`\\beta = 1` term is regularized as
:math:`\\nu_1 = \\nu_2/\\sqrt{d^2 + \\kappa^2}` with the scaled variation across
the cell :math:`d = (h/2)\\|Y^{-1}\\nabla U_h\\|` and
:math:`\\kappa` = :attr:`EulerSettings.sc_smoothing`, so that it vanishes
smoothly in near-uniform flow (the original :math:`\\nu_2/d` does not). :math:`Y` is
the diagonal of free-stream reference values (:math:`\\rho_\\infty`,
:math:`\\rho_\\infty\\max(M_\\infty, 1)` for momentum, :math:`(\\rho E)_\\infty`) and
the norms run over the five mean-flow components. The viscosity is set to
zero where the scaled state varies by less than :math:`10^{-10}` across the
cell (uniform flow up to round-off), and where the density varies by less than
:math:`10^{-8}` of its value across the cell (no direction for :math:`h`;
shocks always carry a density jump). :math:`\\tau_e`
and :math:`\\nu_e` are evaluated once per cell at the centroid state
:math:`U_c` and are *frozen* in the Jacobian; everything else is linearized
exactly.

Boundary fluxes :math:`\\hat F` (weak conditions, :class:`BCKind`):

* ``FARFIELD``: :math:`\\tfrac12(F_n(U) + F_n(U_b)) - \\tfrac12|A_n(U_b)|(U_b - U)`,
  the characteristic flux linearized about the boundary state :math:`U_b`
  (exact for :math:`U = U_b`, upwind in every characteristic);
* ``SLIP_WALL``: :math:`(0,\\ p\\,\\mathbf n,\\ 0,\\ 0)` (also symmetry planes);
* ``SUPERSONIC_INFLOW``: :math:`F_n(U_b)`;
* ``SUPERSONIC_OUTFLOW``: :math:`F_n(U)` (extrapolation);
* ``PRESSURE_OUTLET``: :math:`F_n(U_o)`, where :math:`U_o` has the density and
  velocity of :math:`U` and the static pressure of :math:`U_b` (subsonic
  outflow, e.g. through a boundary layer, where the characteristic far-field
  flux would impose the free-stream Riemann invariant and distort the
  pressure).

The boundary state :math:`U_b` is the free stream unless set per node
(:meth:`EulerDiscretization.set_boundary_state`).

Nodal unknowns (:attr:`EulerSettings.variables`): the conservative variables,
or the pressure-primitive variables :math:`Q = (p, \\mathbf u, T, \\tilde\\nu)` of
:mod:`rans_warp.physics.variables`. With primitive variables the residual is
the same with :math:`U_h = U(Q_h)` and :math:`\\partial_j U_h = M(Q_h)\\,\\partial_j Q_h`,
and the Jacobian is taken with respect to :math:`Q`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from enum import IntEnum

import numpy as np
import warp as wp
import warp.sparse as wps

from rans_warp.discretization.element_matrix import element_matrix_batches, mat34d
from rans_warp.linalg.bsr_tools import block_entries
from rans_warp.mesh.connectivity import SparsityPattern, build_sparsity, find_block
from rans_warp.mesh.elements import CellType, FaceType
from rans_warp.mesh.geometry import (
    cell_jacobian, cell_widths, device_face_reference, device_reference, face_area_vector, nodal_volumes,
    quadrature_points,
)
from rans_warp.mesh.mesh import UnstructuredMesh
from rans_warp.physics.gas import FreeStream
from rans_warp.physics.inviscid import (
    GAMMA1, abs_jacobian, abs_jacobian_apply, abs_jacobian_inverse, abs_jacobian_terms, flux, flux_divergence,
    flux_divergence_dprim, flux_divergence_tangent, flux_jacobian, flux_tensor, flux_tensor_second, flux_tensor_tangent,
    sound_speed, vec11d, velocity,
)
from rans_warp.physics.sa_neg import SIGMA, sa_eddy_viscosity, sa_fn, sa_source_tangent
from rans_warp.physics.variables import (
    from_conservative, state_conservative, state_gradient, state_jacobian, state_second, state_tangent, to_conservative,
    variable_set_id,
)
from rans_warp.physics.viscous import ViscousParams, viscosity, viscous_params
from rans_warp.types import mat36d, mat66d, vec6d

__all__ = [
    "BCKind",
    "CGNS_BC_KINDS",
    "CellCoefficients",
    "EulerDiscretization",
    "EulerSettings",
]


class BCKind(IntEnum):
    """Weak boundary conditions of the Euler equations."""

    FARFIELD = 0  #: characteristic far-field flux
    SLIP_WALL = 1  #: inviscid wall or symmetry plane
    SUPERSONIC_INFLOW = 2  #: all characteristics enter: flux of the boundary state
    SUPERSONIC_OUTFLOW = 3  #: all characteristics leave: flux of the interior state
    NO_SLIP_ADIABATIC = 4  #: viscous wall, zero heat flux (Navier-Stokes only)
    NO_SLIP_ISOTHERMAL = 5  #: viscous wall at a given temperature (Navier-Stokes only)
    DIRICHLET = 6  #: strong condition U = U_b on all equations (Navier-Stokes only; verification, inflow profiles)
    PRESSURE_OUTLET = 7  #: subsonic outflow at the static pressure of U_b (density and velocity extrapolated)


CGNS_BC_KINDS: dict[str, BCKind] = {
    "BCFarfield": BCKind.FARFIELD,
    "BCInflow": BCKind.FARFIELD,
    "BCOutflow": BCKind.FARFIELD,
    "BCInflowSubsonic": BCKind.FARFIELD,
    "BCOutflowSubsonic": BCKind.FARFIELD,
    "BCWall": BCKind.SLIP_WALL,
    "BCWallInviscid": BCKind.SLIP_WALL,
    "BCWallViscous": BCKind.SLIP_WALL,
    "BCWallViscousHeatFlux": BCKind.SLIP_WALL,
    "BCWallViscousIsothermal": BCKind.SLIP_WALL,
    "BCSymmetryPlane": BCKind.SLIP_WALL,
    "BCInflowSupersonic": BCKind.SUPERSONIC_INFLOW,
    "BCOutflowSupersonic": BCKind.SUPERSONIC_OUTFLOW,
    "BCExtrapolate": BCKind.SUPERSONIC_OUTFLOW,
}
"""Default mapping from CGNS ``BCType_t`` names to Euler boundary conditions
(viscous walls become slip walls in inviscid runs)."""


SC_METHODS = {"yzbeta": 0, "larsson": 1, "pressure": 2}
"""Shock-capturing viscosities (:attr:`EulerSettings.sc_method`) and their kernel ids."""

#: Larsson sensor: the switch :math:`\\psi` ramps from 0 to 1 between these values of :math:`\\xi`.
LARSSON_XI = (0.05, 0.1)
#: Larsson sensor: compression :math:`-h_s\\nabla\\cdot\\mathbf u` over which the dilatation switch ramps to 1
#: (velocities in units of the free-stream speed of sound).
LARSSON_COMPRESSION = 1.0e-3
#: Larsson sensor: denominator :math:`\\max(a\\,|\\omega|,\\ b\\,c/h_s)` (vorticity weight, floor).
LARSSON_DENOMINATOR = (1.5, 0.05)
#: Larsson sensor: width of the smoothed maximum, as a fraction of the speed of sound.
LARSSON_SMOOTHING = 0.01
_XI_ON = wp.constant(wp.float64(LARSSON_XI[0]))
_XI_FULL = wp.constant(wp.float64(LARSSON_XI[1]))
_COMPRESSION = wp.constant(wp.float64(LARSSON_COMPRESSION))
_W_VORT = wp.constant(wp.float64(LARSSON_DENOMINATOR[0]))
_W_SOUND = wp.constant(wp.float64(LARSSON_DENOMINATOR[1]))
_SMOOTHING = wp.constant(wp.float64(LARSSON_SMOOTHING))
_mat83d = wp.types.matrix(shape=(8, 3), dtype=wp.float64)
mat86d = wp.types.matrix(shape=(8, 6), dtype=wp.float64)  # one vec6d per node of the largest cell
_HALF_PI = wp.constant(wp.float64(0.5 * math.pi))


@dataclass(frozen=True)
class EulerSettings:
    """Numerical settings of the Euler discretization.

    Attributes
    ----------
    stabilization : {"supg", "galerkin"}
        ``"galerkin"`` drops the SUPG term (for testing only).
    shock_capturing : bool
        Add a shock-capturing term :math:`\\nu_e\\,\\nabla\\phi_i\\cdot\\nabla U_h`.
    sc_method : {"yzbeta", "larsson"}
        Viscosity :math:`\\nu_e`: the YZ\\ :math:`\\beta` discontinuity-capturing
        viscosity (default), or :math:`(|\\mathbf u| + c)\\,h_s\\,\\psi(\\xi)` with the
        Larsson dilatation-vorticity sensor :math:`\\xi` as in FUN3D's stabilized
        finite elements (quiet in boundary layers), or ``"pressure"``: the
        pressure switch of :cite:t:`ahrabi2020`, :math:`\\nu_e = C\\,\\psi(\\epsilon_s)\\,(|\\mathbf u| + c)\\,h_e`
        with :math:`\\epsilon_s = \\Delta p_s / (\\Delta p_s + \\kappa_s p_\\infty)` for a compression
        :math:`\\Delta p_s = h_e\\,\\hat{\\mathbf u}\\cdot\\nabla p > 0` along the streamline (0
        otherwise), :math:`h_e = (\\sum_k |\\nabla N_k|^2)^{-1/2}`, and the term diffusing
        :math:`(\\rho, \\rho\\mathbf u, \\rho h_t, \\rho\\tilde\\nu)` instead of :math:`U` (total
        enthalpy instead of total energy).
    sc_coefficient : float
        Multiplier :math:`C` of the shock-capturing viscosity.
    sc_beta : int or None
        :math:`\\beta \\in \\{1, 2\\}`, or ``None`` for the average of both.
    sc_smoothing : float
        Regularization :math:`\\kappa` of the :math:`\\beta = 1` term: a scaled
        variation of the state across the cell; much smaller variations get
        :math:`\\nu_2/\\kappa` instead of the non-smooth ratio
        :math:`\\nu_2/d`. ``0`` restores the original term.
    sc_pressure_kappa : float
        :math:`\\kappa_s` of the ``"pressure"`` switch (0.1 for strong shocks to 1 for weak ones).
    sc_pressure_ramp : tuple of float
        :math:`(x_s, x_e)`: the ``"pressure"`` switch ramps smoothly from 0 to 1 between these
        values of :math:`\\epsilon_s`.
    entropy_fix : float
        Harten entropy-fix fraction of the speed of sound used in :math:`\\tau`.
    degree : int
        Quadrature exactness degree for cells and faces.
    viscous_strong_residual : bool
        Viscous discretizations only: include the divergence of the
        reconstructed viscous flux in the SUPG strong residual (default; needed
        for second-order accuracy where viscous terms matter).
    wall_energy : {"full", "diffusive"}
        Viscous discretizations only: energy equation at the nodes of adiabatic no-slip walls. ``"full"``
        (default): all terms. ``"diffusive"``: heat conduction and friction work only, since no energy is
        convected through a wall. The convective and stabilization terms of these rows can drain a wall node
        where the first cells are too coarse along the wall (blunt trailing edges, corners); its temperature
        then falls towards zero. Steady flow only.
    variables : {"conservative", "primitive"}
        Nodal unknowns, linear inside each element: conservative variables or
        :math:`(p, u, v, w, T, \\tilde\\nu)` (see :mod:`rans_warp.physics.variables`).
    """

    stabilization: str = "supg"
    shock_capturing: bool = True
    sc_method: str = "yzbeta"
    sc_coefficient: float = 1.0
    sc_beta: int | None = None
    sc_smoothing: float = 0.01
    sc_pressure_kappa: float = 0.5
    sc_pressure_ramp: tuple = (0.05, 0.2)
    entropy_fix: float = 0.1
    degree: int = 2
    viscous_strong_residual: bool = True
    wall_energy: str = "full"
    variables: str = "conservative"

    def __post_init__(self):
        variable_set_id(self.variables)
        if self.stabilization not in ("supg", "galerkin"):
            raise ValueError(f"stabilization must be 'supg' or 'galerkin', got {self.stabilization!r}")
        if self.sc_method not in SC_METHODS:
            raise ValueError(f"sc_method must be one of {list(SC_METHODS)}, got {self.sc_method!r}")
        if self.wall_energy not in ("full", "diffusive"):
            raise ValueError(f"wall_energy must be 'full' or 'diffusive', got {self.wall_energy!r}")
        if self.sc_beta not in (None, 1, 2):
            raise ValueError("sc_beta must be 1, 2 or None")
        if self.sc_coefficient < 0 or self.entropy_fix < 0 or self.sc_smoothing < 0:
            raise ValueError("sc_coefficient, sc_smoothing and entropy_fix must be non-negative")
        ramp = tuple(float(x) for x in self.sc_pressure_ramp)
        object.__setattr__(self, "sc_pressure_ramp", ramp)
        if len(ramp) != 2 or not 0.0 <= ramp[0] < ramp[1]:
            raise ValueError("sc_pressure_ramp must be (x_s, x_e) with 0 <= x_s < x_e")
        if not self.sc_pressure_kappa > 0.0:
            raise ValueError("sc_pressure_kappa must be positive")


@dataclass
class CellCoefficients:
    """Per-cell coefficients frozen during one Newton step.

    Attributes
    ----------
    tau : dict of CellType to warp.array
        Stabilization matrices (``mat66d``, one per cell).
    nu : dict of CellType to warp.array
        Shock-capturing viscosities (``float64``).
    dt : dict of CellType to warp.array
        Cell time-step scale :math:`1/\\sum_k (|\\mathbf u\\cdot\\nabla\\phi_k| + a|\\nabla\\phi_k|)`.
    strong_source : dict of CellType to warp.array, optional
        Extra term subtracted from the strong residual :math:`Z` at each
        quadrature point (``vec6d``, ``(n_cells, n_q)``), frozen like
        :math:`\\tau_e`; the Navier-Stokes discretization stores the divergence of
        the reconstructed viscous flux here. ``None`` means zero.
    rc_hessian : warp.array, optional
        Recovered nodal velocity Hessian of the SA-RC term (``mat36d``), frozen
        like :math:`\\tau_e`; ``None`` without RC.
    """

    tau: dict[CellType, wp.array]
    nu: dict[CellType, wp.array]
    dt: dict[CellType, wp.array]
    strong_source: dict[CellType, wp.array] | None = None
    rc_hessian: wp.array | None = None
    #: RANS: whether ``strong_source`` contains the SA source at the quadrature points. ``False`` only inside a residual
    #: evaluation at the state of the coefficients, where the volume kernel adds the value that it computes itself.
    sa_in_source: bool = True


# ----------------------------------------------------------------------------
# Warp functions
# ----------------------------------------------------------------------------
@wp.func
def _interp_state(U: wp.array(dtype=vec6d), conn: wp.array2d(dtype=wp.int32), e: int,
                  N: wp.array2d(dtype=wp.float64), q: int) -> vec6d:
    s = vec6d()
    for a in range(conn.shape[1]):
        s += N[q, a] * U[conn[e, a]]
    return s


@wp.func
def _grad_n(jinv_t: wp.mat33d, dN: wp.array3d(dtype=wp.float64), q: int, a: int) -> wp.vec3d:
    return jinv_t * wp.vec3d(dN[q, a, 0], dN[q, a, 1], dN[q, a, 2])


@wp.func
def _state_gradient(U: wp.array(dtype=vec6d), conn: wp.array2d(dtype=wp.int32), e: int, jinv_t: wp.mat33d,
                    dN: wp.array3d(dtype=wp.float64), q: int, j: int) -> vec6d:
    s = vec6d()
    for a in range(conn.shape[1]):
        g = _grad_n(jinv_t, dN, q, a)
        s += g[j] * U[conn[e, a]]
    return s


@wp.func
def _gradient(U: wp.array(dtype=vec6d), conn: wp.array2d(dtype=wp.int32), e: int, jinv_t: wp.mat33d,
              dN: wp.array3d(dtype=wp.float64), q: int) -> mat36d:
    """:math:`G_{jc} = \\partial_j U_c` at a quadrature point of a cell."""
    G = mat36d()
    for b in range(conn.shape[1]):
        g = _grad_n(jinv_t, dN, q, b)
        Ub = U[conn[e, b]]
        for j in range(3):
            for c in range(6):
                G[j, c] += g[j] * Ub[c]
    return G


@wp.func
def _row(G: mat36d, j: int) -> vec6d:
    return vec6d(G[j, 0], G[j, 1], G[j, 2], G[j, 3], G[j, 4], G[j, 5])


@wp.func
def _cons_gradient(GX: mat36d, M: mat66d) -> mat36d:
    """Conservative gradient :math:`\\partial_j U = M\\,\\partial_j X` (rows: directions)."""
    return GX * wp.transpose(M)


@wp.func
def _unit(c: int) -> vec6d:
    """Unit vector :math:`\\mathbf e_c`."""
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    return vec6d(wp.where(c == 0, one, zero), wp.where(c == 1, one, zero), wp.where(c == 2, one, zero),
                 wp.where(c == 3, one, zero), wp.where(c == 4, one, zero), wp.where(c == 5, one, zero))


@wp.func
def _interp_scalar(v: wp.array(dtype=wp.float64), conn: wp.array2d(dtype=wp.int32), e: int,
                   N: wp.array2d(dtype=wp.float64), q: int) -> wp.float64:
    s = wp.float64(0.0)
    for a in range(conn.shape[1]):
        s += N[q, a] * v[conn[e, a]]
    return s


@wp.func
def _abs_jacobian_terms(U: vec6d, jinv_t: wp.mat33d, dNc: wp.array3d(dtype=wp.float64), eps: wp.float64) -> vec11d:
    u = velocity(U)
    c = sound_speed(U)
    s = vec11d()
    for k in range(dNc.shape[1]):
        s += abs_jacobian_terms(u, c, _grad_n(jinv_t, dNc, 0, k), eps)
    return s


@wp.func
def _tau_matrix(U: vec6d, jinv_t: wp.mat33d, dNc: wp.array3d(dtype=wp.float64), eps: wp.float64, d_flow: wp.float64,
                d_sa: wp.float64) -> mat66d:
    """:math:`\\bigl(\\sum_k |A_{\\nabla\\phi_k}(U)| + D\\bigr)^{-1}` over the nodes of a cell, gradients at its center.

    :math:`D` is ``d_flow`` in the first five equations and ``d_sa`` in the SA equation.
    """
    return abs_jacobian_inverse(U, _abs_jacobian_terms(U, jinv_t, dNc, eps), d_flow, d_sa)


@wp.func
def _wave_sums(u: wp.vec3d, c: wp.float64, jinv_t: wp.mat33d, dNc: wp.array3d(dtype=wp.float64)) -> wp.vec2d:
    """:math:`\\sum_k (|\\mathbf u\\cdot\\nabla\\phi_k| + c|\\nabla\\phi_k|)` and :math:`\\sum_k |\\nabla\\phi_k|^2`."""
    s = wp.vec2d()
    for k in range(dNc.shape[1]):
        g = _grad_n(jinv_t, dNc, 0, k)
        s += wp.vec2d(wp.abs(wp.dot(u, g)) + c * wp.length(g), wp.dot(g, g))
    return s


@wp.func
def _node_gradients(jinv_t: wp.mat33d, dNc: wp.array3d(dtype=wp.float64)) -> _mat83d:
    """:math:`\\nabla\\phi_k` at the cell center, one row per node (zero rows beyond the nodes of the cell)."""
    A = _mat83d()
    for k in range(dNc.shape[1]):
        g = _grad_n(jinv_t, dNc, 0, k)
        for j in range(3):
            A[k, j] = g[j]
    return A


@wp.func
def _max_gradient(gn: _mat83d) -> wp.float64:
    """:math:`\\max_k |\\nabla\\phi_k|` (only compared with, never differentiated)."""
    s = wp.float64(0.0)
    for k in range(8):
        s = wp.max(s, wp.length(wp.vec3d(gn[k, 0], gn[k, 1], gn[k, 2])))
    return s


@wp.func
def _directional_sum(d: wp.vec3d, gn: _mat83d) -> wp.float64:
    """:math:`\\sum_k |\\mathbf d\\cdot\\nabla\\phi_k|`."""
    s = wp.float64(0.0)
    for k in range(8):
        s += wp.abs(wp.dot(d, wp.vec3d(gn[k, 0], gn[k, 1], gn[k, 2])))
    return s


@wp.func
def _temperature(U: vec6d) -> wp.float64:
    """:math:`T = \\gamma p/\\rho`."""
    rho = U[0]
    u = wp.vec3d(U[1], U[2], U[3]) / rho
    p = GAMMA1 * (U[4] - wp.float64(0.5) * rho * wp.dot(u, u))
    return (GAMMA1 + wp.float64(1.0)) * p / rho


@wp.func
def _strong_residual(Uh: vec6d, gx: vec6d, gy: vec6d, gz: vec6d, S: vec6d) -> vec6d:
    return flux_divergence(Uh, _gradient_matrix(gx, gy, gz)) - S


@wp.func
def _supg_flux(U: vec6d, G: mat36d, S: vec6d, tau: mat66d, nu: wp.float64, sc_h: int) -> mat36d:
    """Tensor :math:`P_j = -F_j + A_j\\tau_e Z + \\nu_e\\,\\partial_j U` that multiplies :math:`\\partial_j\\phi_a`.

    ``S`` is the source of the strong residual :math:`Z`; with ``sc_h`` the last term diffuses
    :math:`\\rho h_t` instead of :math:`\\rho E`.
    """
    P = flux_tensor_tangent(U, tau * (flux_divergence(U, G) - S)) - flux_tensor(U) + nu * G
    if sc_h != 0:
        gp = nu * (G * _dp_du(U))
        P[0, 4] += gp[0]
        P[1, 4] += gp[1]
        P[2, 4] += gp[2]
    return P


@wp.func
def _supg_flux_dstate(U: vec6d, G: mat36d, X: vec6d, GX: mat36d, tau: mat66d, tZ: vec6d, nu: wp.float64, w: wp.float64,
                      sc_h: int, vs: int, v: vec6d, m: vec6d) -> mat36d:
    """Derivative of ``w`` times :func:`_supg_flux` along a change ``v`` of the unknowns at a fixed gradient of them.

    ``m`` is the change of the conservative state; ``tau``, ``tZ`` = :math:`\\tau_e Z` and ``nu`` contain the weight ``w``.
    """
    if vs == 1:
        dZ = flux_divergence_dprim(X, GX, v)
    else:
        dZ = flux_divergence_tangent(U, G, m)
    dP = flux_tensor_tangent(U, tau * dZ - w * m) + flux_tensor_second(U, tZ, m)
    if nu != wp.float64(0.0):
        dG = mat36d()
        if vs == 1:  # the conservative gradient changes with the state
            dG = wp.matrix_from_rows(state_second(X, GX[0], v, vs), state_second(X, GX[1], v, vs),
                                     state_second(X, GX[2], v, vs))
        dP += nu * dG
        if sc_h != 0:
            dgp = nu * (dG * _dp_du(U))
            for j in range(3):
                dP[j, 4] += dgp[j] + nu * wp.dot(_dp_du_dir(U, _row(G, j)), m)
    return dP


@wp.func
def _supg_flux_dgradient(U: vec6d, Am: mat36d, tau: mat66d, nu: wp.float64, sc_h: int, m: vec6d, k: int) -> mat36d:
    """Derivative of :func:`_supg_flux` along :math:`\\delta(\\partial_k U) = m` at a fixed state; ``Am[j]`` = :math:`A_j m`.

    ``tau`` and ``nu`` may contain a weight.
    """
    dP = flux_tensor_tangent(U, tau * Am[k])
    for c in range(6):
        dP[k, c] += nu * m[c]
    if sc_h != 0:
        dP[k, 4] += nu * wp.dot(_dp_du(U), m)
    return dP


@wp.func
def _flow_norm2(Yinv: vec6d, v: vec6d) -> wp.float64:
    s = wp.float64(0.0)
    for k in range(5):
        t = Yinv[k] * v[k]
        s += t * t
    return s


@wp.func
def _outlet_state(U: vec6d, Ub: vec6d) -> vec6d:
    """Interior state with the pressure of the boundary state."""
    mb = wp.vec3d(Ub[1], Ub[2], Ub[3])
    pb = GAMMA1 * (Ub[4] - wp.float64(0.5) * wp.dot(mb, mb) / Ub[0])
    m = wp.vec3d(U[1], U[2], U[3])
    return vec6d(U[0], U[1], U[2], U[3], pb / GAMMA1 + wp.float64(0.5) * wp.dot(m, m) / U[0], U[5])


@wp.func
def _boundary_flux(kind: int, U: vec6d, Ub: vec6d, n: wp.vec3d) -> vec6d:
    if kind == 0 or kind == 6:  # far field; Dirichlet faces (seen by the free rows of shared nodes only)
        return wp.float64(0.5) * (flux(U, n) + flux(Ub, n)) - wp.float64(0.5) * abs_jacobian_apply(
            Ub, n, Ub - U, wp.float64(0.0))
    if kind == 7:  # pressure outlet: interior density and velocity, boundary pressure
        return flux(_outlet_state(U, Ub), n)
    if kind == 1 or kind == 4 or kind == 5:  # slip wall; no-slip walls (momentum rows are replaced)
        m = wp.vec3d(U[1], U[2], U[3])
        p = GAMMA1 * (U[4] - wp.float64(0.5) * wp.dot(m, m) / U[0])
        return vec6d(wp.float64(0.0), p * n[0], p * n[1], p * n[2], wp.float64(0.0), wp.float64(0.0))
    if kind == 2:  # supersonic inflow
        return flux(Ub, n)
    return flux(U, n)  # supersonic outflow


@wp.func
def _boundary_flux_jacobian(kind: int, U: vec6d, Ub: vec6d, n: wp.vec3d) -> mat66d:
    if kind == 0 or kind == 6:
        return wp.float64(0.5) * (flux_jacobian(U, n) + abs_jacobian(Ub, n, wp.float64(0.0)))
    if kind == 7:
        Uo = _outlet_state(U, Ub)
        u = wp.vec3d(U[1], U[2], U[3]) / U[0]
        D = wp.identity(n=6, dtype=wp.float64)  # d(Uo)/dU: only the energy row changes
        D[4, 0] = wp.float64(-0.5) * wp.dot(u, u)
        D[4, 1] = u[0]
        D[4, 2] = u[1]
        D[4, 3] = u[2]
        D[4, 4] = wp.float64(0.0)
        return flux_jacobian(Uo, n) * D
    if kind == 1 or kind == 4 or kind == 5:
        rho = U[0]
        u = wp.vec3d(U[1], U[2], U[3]) / rho
        dp = vec6d(wp.float64(0.5) * wp.dot(u, u), -u[0], -u[1], -u[2], wp.float64(1.0), wp.float64(0.0)) * GAMMA1
        M = mat66d()
        for i in range(3):
            for c in range(6):
                M[1 + i, c] = n[i] * dp[c]
        return M
    if kind == 2:
        return mat66d()
    return flux_jacobian(U, n)


@wp.func
def _ramp(x: wp.float64, xs: wp.float64, xe: wp.float64) -> wp.float64:
    """Smooth ramp: 0 below ``xs``, :math:`(\\sin\\theta + 1)/2` between, 1 above ``xe``."""
    if x <= xs:
        return wp.float64(0.0)
    if x >= xe:
        return wp.float64(1.0)
    th = _HALF_PI * (wp.float64(2.0) * x - (xs + xe)) / (xe - xs)
    return wp.float64(0.5) * (wp.sin(th) + wp.float64(1.0))


@wp.func
def _smooth_abs(x: wp.float64, eps: wp.float64) -> wp.float64:
    if wp.abs(x) >= eps:
        return wp.abs(x)
    return wp.float64(0.5) * (x * x / eps + eps)


@wp.func
def _larsson_switch(Uc: vec6d, gx: vec6d, gy: vec6d, gz: vec6d, c: wp.float64, hs: wp.float64) -> wp.float64:
    """:math:`\\psi(\\xi)` with :math:`\\xi = -\\nabla\\cdot\\mathbf u / \\max(1.5|\\omega|, 0.05\\,c/h_s)` (compression only)."""
    rho = Uc[0]
    # velocity gradient D[i, j] = du_i/dx_j from the conservative gradient
    D = wp.mat33d()
    for i in range(3):
        ui = Uc[1 + i] / rho
        D[i, 0] = (gx[1 + i] - ui * gx[0]) / rho
        D[i, 1] = (gy[1 + i] - ui * gy[0]) / rho
        D[i, 2] = (gz[1 + i] - ui * gz[0]) / rho
    div = D[0, 0] + D[1, 1] + D[2, 2]
    w = wp.vec3d(D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1])
    comp = -hs * div  # compression across the cell (velocity units)
    sq = _ramp(comp, wp.float64(0.0), _COMPRESSION)
    if sq == wp.float64(0.0):
        return wp.float64(0.0)
    a = _W_VORT * wp.length(w) * hs
    b = _W_SOUND * c
    den = wp.float64(0.5) * (a + b + _smooth_abs(a - b, _SMOOTHING * c))
    xi = sq * comp / den
    return _ramp(xi, _XI_ON, _XI_FULL)


@wp.func
def _dp_du(U: vec6d) -> vec6d:
    """:math:`\\partial p/\\partial U` (conservative variables)."""
    u = velocity(U)
    return GAMMA1 * vec6d(wp.float64(0.5) * wp.dot(u, u), -u[0], -u[1], -u[2], wp.float64(1.0), wp.float64(0.0))


@wp.func
def _dp_du_dir(U: vec6d, g: vec6d) -> vec6d:
    """:math:`\\partial (\\partial p/\\partial U \\cdot g) / \\partial U` for a fixed vector ``g``."""
    s = GAMMA1 * (wp.float64(1.0) / U[0])
    u = velocity(U)
    gm = wp.vec3d(g[1], g[2], g[3])
    out = vec6d()
    out[0] = s * (wp.dot(u, gm) - wp.dot(u, u) * g[0])
    for k in range(3):
        out[1 + k] = s * (u[k] * g[0] - gm[k])
    return out


@wp.func
def _enthalpy_grad(U: vec6d, g: vec6d) -> vec6d:
    """Derivative of :math:`(\\rho, \\rho\\mathbf u, \\rho h_t, \\rho\\tilde\\nu)` along ``g = dU``."""
    out = g
    out[4] += wp.dot(_dp_du(U), g)
    return out


@wp.func
def _gradient_matrix(gx: vec6d, gy: vec6d, gz: vec6d) -> mat36d:
    """Rows :math:`\\partial_x U, \\partial_y U, \\partial_z U`."""
    G = mat36d()
    for m in range(6):
        G[0, m] = gx[m]
        G[1, m] = gy[m]
        G[2, m] = gz[m]
    return G


@wp.func
def _center_diffusivities(U: vec6d, vp: ViscousParams) -> wp.vec2d:
    """Diffusivities in tau and in the time-step scale: viscous and heat-conducting part, SA equation.

    :math:`c_\\mu\\max(4/3\\,\\mu_e, \\gamma(\\mu/Pr + \\mu_t/Pr_t))/\\rho` (zero for inviscid
    flow) and :math:`c_\\mu(\\mu + \\rho\\tilde\\nu f_n)/(\\sigma\\rho)`.
    """
    if vp.c_mu <= wp.float64(0.0):
        return wp.vec2d()
    rho = U[0]
    gam = GAMMA1 + wp.float64(1.0)
    mu = viscosity(_temperature(U), vp.law, vp.S)
    mut = wp.float64(0.0)
    if vp.turb != 0:
        mut = sa_eddy_viscosity(U[5], mu)
    kq = gam * GAMMA1 * (vp.c_q * mu + vp.c_qt * mut) / vp.c_mu
    nu_v = vp.c_mu * wp.max(wp.float64(4.0) / wp.float64(3.0) * (mu + mut), kq) / rho
    nu_sa = nu_v
    if vp.turb != 0:
        nu_sa = wp.max(vp.c_mu / SIGMA * (mu + U[5] * sa_fn(U[5] / mu)) / rho, wp.float64(0.0))
    return wp.vec2d(nu_v, nu_sa)


@wp.func
def _sa_stiffness(U: vec6d, G: mat36d, d: wp.float64, vp: ViscousParams) -> wp.float64:
    """SA source stiffness :math:`|\\partial S/\\partial(\\rho\\tilde\\nu)|` in tau at wall distance ``d``.

    With RC, :math:`f_{r1}` without the :math:`\\tilde r` term (no recovered strain-rate gradient here).
    """
    e5 = vec6d()
    e5[5] = wp.float64(1.0)
    return wp.abs(sa_source_tangent(U, G, wp.max(d, wp.float64(1.0e-30)), viscosity(_temperature(U), vp.law, vp.S), e5,
                                    mat36d(), wp.float64(0.0), vp.c_mu, vp.ft2, vp.rc, wp.mat33d(), wp.mat33d(),
                                    wp.mat33d())[1])


@wp.struct
class ShockParams:
    """Shock-capturing settings passed to kernels.

    Attributes
    ----------
    coef : float64
        Multiplier :math:`C` (0: no shock capturing).
    beta : int32
        YZ\\ :math:`\\beta` exponent (0: average of 1 and 2).
    kappa : float64
        Regularization of the :math:`\\beta = 1` term.
    method : int32
        Id in :data:`SC_METHODS`.
    ramp : vec3d
        Pressure switch: :math:`\\kappa_s p_\\infty, x_s, x_e`.
    Yinv : vec6d
        Reciprocal reference values of the YZ\\ :math:`\\beta` norms.
    """

    coef: wp.float64
    beta: wp.int32
    kappa: wp.float64
    method: wp.int32
    ramp: wp.vec3d
    Yinv: vec6d


@wp.func
def _shock_viscosity(U: vec6d, gx: vec6d, gy: vec6d, gz: vec6d, S: vec6d, gn: _mat83d, s_v: wp.float64, hs: wp.float64,
                     sc: ShockParams) -> wp.float64:
    """Shock-capturing viscosity :math:`\\nu_e` from the state and its gradient at the cell center.

    ``gn``: :func:`_node_gradients` (no array arguments: Warp 1.19 cannot
    apply ``wp.grad`` to functions that have them).
    """
    if sc.coef <= wp.float64(0.0):
        return wp.float64(0.0)
    rho = U[0]
    u = wp.vec3d(U[1], U[2], U[3]) / rho
    p = GAMMA1 * (U[4] - wp.float64(0.5) * rho * wp.dot(u, u))
    c = wp.sqrt((GAMMA1 + wp.float64(1.0)) * p / rho)
    if sc.method == 1:
        return sc.coef * (wp.length(u) + c) * hs * _larsson_switch(U, gx, gy, gz, c, hs)
    if sc.method == 2:
        # pressure switch of Ahrabi and Mavriplis: compression along the streamline across the cell
        un = wp.length(u)
        he = wp.float64(1.0) / wp.sqrt(s_v)
        if un > wp.float64(0.0):
            dpu = _dp_du(U)
            gp = wp.vec3d(wp.dot(dpu, gx), wp.dot(dpu, gy), wp.dot(dpu, gz))
            dps = he * wp.dot(u, gp) / un
            if dps > wp.float64(0.0):
                eps_s = dps / (dps + sc.ramp[0])
                return sc.coef * _ramp(eps_s, sc.ramp[1], sc.ramp[2]) * (un + c) * he
        return wp.float64(0.0)
    grho = wp.vec3d(gx[0], gy[0], gz[0])
    lg = wp.length(grho)
    # direction of the density gradient, unless it changes the density by less than 1e-8 across the cell
    # (round-off of a uniform density, e.g. an impulsive start: a random direction would give a huge h)
    if not lg > wp.float64(1.0e-8) * rho * _max_gradient(gn):
        return wp.float64(0.0)
    h2 = wp.float64(1.0) / _directional_sum(grho / lg, gn)  # h / 2
    g2 = _flow_norm2(sc.Yinv, gx) + _flow_norm2(sc.Yinv, gy) + _flow_norm2(sc.Yinv, gz)
    # off when the scaled state varies by less than 1e-10 across the cell (round-off)
    d = h2 * wp.sqrt(g2)  # scaled variation of the state across the cell
    if not d > wp.float64(1.0e-10):
        return wp.float64(0.0)
    zn = wp.sqrt(_flow_norm2(sc.Yinv, _strong_residual(U, gx, gy, gz, S)))
    nu2 = zn * h2 * h2
    nu1 = nu2 / wp.sqrt(d * d + sc.kappa * sc.kappa)  # regularized zn * h2 / |grad U|
    if sc.beta == 1:
        return sc.coef * nu1
    if sc.beta == 2:
        return sc.coef * nu2
    return sc.coef * wp.float64(0.5) * (nu1 + nu2)


# ----------------------------------------------------------------------------
# Kernels
# ----------------------------------------------------------------------------
@wp.kernel
def _coefficients_kernel(
    coords: wp.array(dtype=wp.vec3d),
    conn: wp.array2d(dtype=wp.int32),
    Nc: wp.array2d(dtype=wp.float64),
    dNc: wp.array3d(dtype=wp.float64),
    U: wp.array(dtype=vec6d),
    vs: int,
    Sc: wp.array(dtype=vec6d),
    eps: wp.float64,
    supg: int,
    sc: ShockParams,
    hs: wp.array(dtype=wp.float64),
    vp: ViscousParams,
    wd: wp.array(dtype=wp.float64),
    tau: wp.array(dtype=mat66d),
    nu: wp.array(dtype=wp.float64),
    dt: wp.array(dtype=wp.float64),
):
    e = wp.tid()
    J = cell_jacobian(coords, conn, e, dNc, 0)
    jinv_t = wp.transpose(wp.inverse(J))
    Xc = _interp_state(U, conn, e, Nc, 0)
    Uc = state_conservative(Xc, vs)
    # conservative gradient at the center
    G = state_gradient(Xc, _gradient(U, conn, e, jinv_t, dNc, 0), vs)
    gx = _row(G, 0)
    gy = _row(G, 1)
    gz = _row(G, 2)
    rho = Uc[0]
    u = wp.vec3d(Uc[1], Uc[2], Uc[3]) / rho
    p = GAMMA1 * (Uc[4] - wp.float64(0.5) * rho * wp.dot(u, u))
    c = wp.sqrt((GAMMA1 + wp.float64(1.0)) * p / rho)

    diffusivity = _center_diffusivities(Uc, vp)
    nu_v = diffusivity[0]
    nu_sa = diffusivity[1]
    # The sums over the nodes are used nonlinearly below, so they are formed in functions: reverse mode does not
    # restore values accumulated in a loop of the kernel itself (developer guide, Warp usage). The state-dependent
    # terms are functions because rans_warp.discretization.linearization differentiates them for the exact Jacobian.
    sums = _wave_sums(u, c, jinv_t, dNc)
    s_v = sums[1]
    s_dt = sums[0] + wp.max(nu_v, nu_sa) * s_v
    if supg != 0:
        d_sa = nu_sa * s_v
        if vp.turb != 0:
            d_sa += _sa_stiffness(Uc, G, _interp_scalar(wd, conn, e, Nc, 0), vp)
        tau[e] = _tau_matrix(Uc, jinv_t, dNc, eps, nu_v * s_v, d_sa)
    else:
        tau[e] = mat66d()
    dt[e] = wp.float64(1.0) / s_dt
    h = wp.float64(0.0)
    if sc.method == 1:
        h = hs[e]
    nu[e] = _shock_viscosity(Uc, gx, gy, gz, Sc[e], _node_gradients(jinv_t, dNc), s_v, h, sc)


@wp.kernel
def _residual_kernel(
    coords: wp.array(dtype=wp.vec3d),
    conn: wp.array2d(dtype=wp.int32),
    weights: wp.array(dtype=wp.float64),
    N: wp.array2d(dtype=wp.float64),
    dN: wp.array3d(dtype=wp.float64),
    U: wp.array(dtype=vec6d),
    vs: int,
    S: wp.array2d(dtype=vec6d),
    Sz: wp.array2d(dtype=vec6d),
    tau: wp.array(dtype=mat66d),
    nu: wp.array(dtype=wp.float64),
    sc_h: int,
    R: wp.array(dtype=vec6d),
):
    """Volume integrals of one cell: the state is evaluated once per quadrature point for all its nodes."""
    e = wp.tid()
    nv = conn.shape[1]
    acc = mat86d()  # local residual; the loops over the nodes have a constant length, to keep it in registers
    for q in range(weights.shape[0]):
        J = cell_jacobian(coords, conn, e, dN, q)
        jinv_t = wp.transpose(wp.inverse(J))
        w = weights[q] * wp.determinant(J)
        Xh = _interp_state(U, conn, e, N, q)
        G = state_gradient(Xh, _gradient(U, conn, e, jinv_t, dN, q), vs)
        P = w * _supg_flux(state_conservative(Xh, vs), G, S[e, q] + Sz[e, q], tau[e], nu[e], sc_h)
        for a in range(8):
            if a < nv:
                acc[a] += _grad_n(jinv_t, dN, q, a) * P - (w * N[q, a]) * S[e, q]
    for a in range(8):
        if a < nv:
            wp.atomic_add(R, conn[e, a], acc[a])


@wp.kernel(enable_backward=False)
def _linearization_kernel(
    coords: wp.array(dtype=wp.vec3d),
    conn: wp.array2d(dtype=wp.int32),
    weights: wp.array(dtype=wp.float64),
    N: wp.array2d(dtype=wp.float64),
    dN: wp.array3d(dtype=wp.float64),
    U: wp.array(dtype=vec6d),
    vs: int,
    S: wp.array2d(dtype=vec6d),
    Sz: wp.array2d(dtype=vec6d),
    tau: wp.array(dtype=mat66d),
    nu: wp.array(dtype=wp.float64),
    sc_h: int,
    first: int,
    grad: wp.array3d(dtype=wp.vec3d),
    flux: wp.array4d(dtype=mat36d),
    source: wp.array3d(dtype=wp.vec4d),
    energy: wp.array3d(dtype=mat34d),
):
    """Derivatives of the flux at one quadrature point by the unknowns and their gradients.

    See :mod:`rans_warp.discretization.element_matrix`.
    """
    i, q = wp.tid()
    e = first + i
    J = cell_jacobian(coords, conn, e, dN, q)
    Ji = wp.transpose(wp.inverse(J))
    w = weights[q] * wp.determinant(J)
    Xh = _interp_state(U, conn, e, N, q)
    GX = _gradient(U, conn, e, Ji, dN, q)
    Uh = state_conservative(Xh, vs)
    G = state_gradient(Xh, GX, vs)
    tau_w = w * tau[e]  # the derivatives are linear in these: the weight costs nothing per direction
    nu_w = w * nu[e]
    tZ = tau_w * (flux_divergence(Uh, G) - S[e, q] - Sz[e, q])
    for a in range(conn.shape[1]):
        grad[i, q, a] = _grad_n(Ji, dN, q, a)
    for c in range(flux.shape[2]):  # not a constant: one copy of the body, and what does not depend on c is hoisted
        v = _unit(c)
        m = state_tangent(Xh, v, vs)
        flux[i, q, c, 0] = _supg_flux_dstate(Uh, G, Xh, GX, tau_w, tZ, nu_w, w, sc_h, vs, v, m)
        Am = flux_tensor_tangent(Uh, m)
        for k in range(3):
            flux[i, q, c, 1 + k] = _supg_flux_dgradient(Uh, Am, tau_w, nu_w, sc_h, m, k)


@wp.kernel
def _bc_residual_kernel(
    coords: wp.array(dtype=wp.vec3d),
    faces: wp.array2d(dtype=wp.int32),
    markers: wp.array(dtype=wp.int32),
    bc_kind: wp.array(dtype=wp.int32),
    weights: wp.array(dtype=wp.float64),
    N: wp.array2d(dtype=wp.float64),
    dN: wp.array3d(dtype=wp.float64),
    U: wp.array(dtype=vec6d),
    vs: int,
    Ub: wp.array(dtype=vec6d),
    R: wp.array(dtype=vec6d),
):
    f, a = wp.tid()
    kind = bc_kind[markers[f]]
    acc = vec6d()
    for q in range(weights.shape[0]):
        n = face_area_vector(coords, faces, f, dN, q)
        Uh = state_conservative(_interp_state(U, faces, f, N, q), vs)
        Ubh = _interp_state(Ub, faces, f, N, q)
        acc += (weights[q] * N[q, a]) * _boundary_flux(kind, Uh, Ubh, n)
    wp.atomic_add(R, faces[f, a], acc)


@wp.kernel
def _bc_jacobian_kernel(
    coords: wp.array(dtype=wp.vec3d),
    faces: wp.array2d(dtype=wp.int32),
    markers: wp.array(dtype=wp.int32),
    bc_kind: wp.array(dtype=wp.int32),
    weights: wp.array(dtype=wp.float64),
    N: wp.array2d(dtype=wp.float64),
    dN: wp.array3d(dtype=wp.float64),
    U: wp.array(dtype=vec6d),
    vs: int,
    Ub: wp.array(dtype=vec6d),
    offsets: wp.array(dtype=wp.int32),
    columns: wp.array(dtype=wp.int32),
    values: wp.array(dtype=mat66d),
):
    f, a, b = wp.tid()
    kind = bc_kind[markers[f]]
    acc = mat66d()
    for q in range(weights.shape[0]):
        n = face_area_vector(coords, faces, f, dN, q)
        Xh = _interp_state(U, faces, f, N, q)
        Uh = state_conservative(Xh, vs)
        Ubh = _interp_state(Ub, faces, f, N, q)
        acc += (weights[q] * N[q, a] * N[q, b]) * (_boundary_flux_jacobian(kind, Uh, Ubh, n)
                                                    * state_jacobian(Xh, vs))
    blk = find_block(offsets, columns, faces[f, a], faces[f, b])
    wp.atomic_add(values, blk, acc)


@wp.kernel
def _state_jacobian_kernel(X: wp.array(dtype=vec6d), vs: int, out: wp.array(dtype=mat66d)):
    i = wp.tid()
    out[i] = state_jacobian(X[i], vs)


@wp.kernel
def _add_kernel(a: wp.array(dtype=vec6d), b: wp.array(dtype=vec6d), out: wp.array(dtype=vec6d)):
    i = wp.tid()
    out[i] = a[i] + b[i]


@wp.kernel
def _nodal_min_kernel(conn: wp.array2d(dtype=wp.int32), v: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64)):
    e, a = wp.tid()
    wp.atomic_min(out, conn[e, a], v[e])


@wp.kernel
def _clear_energy_residual_kernel(nodes: wp.array(dtype=wp.int32), R: wp.array(dtype=vec6d)):
    """Remove what the energy equation of the given nodes holds so far (``wall_energy = "diffusive"``)."""
    i = nodes[wp.tid()]
    R0 = R[i]
    R[i] = vec6d(R0[0], R0[1], R0[2], R0[3], wp.float64(0.0), R0[5])


@wp.kernel
def _clear_energy_jacobian_kernel(nodes: wp.array(dtype=wp.int32), offsets: wp.array(dtype=wp.int32),
                                  values: wp.array(dtype=mat66d)):
    i = nodes[wp.tid()]
    for blk in range(offsets[i], offsets[i + 1]):
        B = values[blk]
        for c in range(6):
            B[4, c] = wp.float64(0.0)
        values[blk] = B


# ----------------------------------------------------------------------------
# Discretization class
# ----------------------------------------------------------------------------
def _zero_field(shape: tuple[int, ...], device) -> wp.array:
    """A read-only ``vec6d`` array of zeros that stores one element (all strides are zero)."""
    zero = wp.zeros(1, dtype=vec6d, device=device)
    out = wp.array(ptr=zero.ptr, dtype=vec6d, shape=shape, strides=(0,) * len(shape), device=device)
    out._ref = zero  # keeps the element alive
    return out


class EulerDiscretization:
    """Residual and Jacobian of the SUPG Euler discretization on one device.

    Parameters
    ----------
    mesh : UnstructuredMesh
        Mesh with outward-oriented, marked boundary faces.
    freestream : FreeStream
        Free-stream conditions (default boundary state, scaling of the
        shock-capturing norms).
    bcs : mapping of str to BCKind or str, optional
        Boundary condition of each marker. Markers not listed are mapped
        from their CGNS ``bc_type`` with :data:`CGNS_BC_KINDS`.
    settings : EulerSettings, optional
        Numerical settings.
    device : warp.context.Device or str, optional
        Device.

    Attributes
    ----------
    mesh : UnstructuredMesh
        Host mesh.
    dmesh : DeviceMesh
        Device mesh.
    pattern : SparsityPattern
        Jacobian sparsity.
    freestream : FreeStream
        Free-stream conditions.
    settings : EulerSettings
        Numerical settings.
    bc_kinds : dict of str to BCKind
        Boundary condition of every marker.
    volumes : warp.array
        Lumped nodal volumes (``float64``).

    Raises
    ------
    ValueError
        If a marker that has faces gets no boundary condition.
    """

    def __init__(
        self,
        mesh: UnstructuredMesh,
        freestream: FreeStream,
        bcs: Mapping[str, BCKind | str] | None = None,
        settings: EulerSettings | None = None,
        device=None,
    ):
        self.mesh = mesh
        self.freestream = freestream
        self.settings = settings or EulerSettings()
        self._vs = variable_set_id(self.settings.variables)
        #: 1: the shock-capturing term diffuses rho h_t instead of rho E ("pressure" switch)
        self._sc_enthalpy = int(self.settings.shock_capturing and self.settings.sc_method == "pressure")
        self.dmesh = mesh.to_device(device)
        self.device = self.dmesh.device
        self.pattern: SparsityPattern = build_sparsity(self.dmesh)
        self.bc_kinds = self._resolve_bcs(bcs or {})
        self._bc_kind_dev = wp.array(np.array([int(self.bc_kinds.get(m.name, -1)) for m in mesh.markers] or [0],
                                              dtype=np.int32), dtype=wp.int32, device=self.device)
        self.volumes = nodal_volumes(self.dmesh, self.settings.degree)
        self.U_inf = np.asarray(freestream.state)
        self.Ub = wp.array(np.tile(self.U_inf, (mesh.n_nodes, 1)), dtype=vec6d, device=self.device)
        vref = max(freestream.mach, 1.0)
        rhoE = float(self.U_inf[4])
        self._Yinv = vec6d(1.0, 1.0 / vref, 1.0 / vref, 1.0 / vref, 1.0 / rhoE, 0.0)
        self._source_q: dict[CellType, wp.array] = {}
        self._source_c: dict[CellType, wp.array] = {}
        self.set_source(None)
        self._source_zero = {ct: _zero_field(a.shape, self.device) for ct, a in self._source_q.items()}

    #: Mapping from CGNS ``BCType_t`` names used for markers without an explicit condition.
    cgns_bc_kinds: dict[str, BCKind] = CGNS_BC_KINDS
    #: Whether the discretization has viscous terms (no-slip walls allowed).
    viscous: bool = False
    #: Whether the equations include the Spalart-Allmaras model (set by the RANS subclass).
    turbulent: bool = False
    #: Kernels of all volume integrals of the residual (one thread per cell) and of the derivatives that the Jacobian is
    #: assembled from (one per quadrature point, see :mod:`rans_warp.discretization.element_matrix`). They take the
    #: arguments of :meth:`_volume_args`, then those of :meth:`_physics_args`.
    #: Each class has its own pair, so that a point's geometry, state and gradient are evaluated once for all terms.
    _volume_residual_kernel = _residual_kernel
    _volume_linearization_kernel = _linearization_kernel
    #: Nodes with the reduced energy equation of ``wall_energy = "diffusive"``, and 1 at these in an array of all nodes.
    _diffusive_nodes: wp.array | None = None
    _diffusive_mask: wp.array | None = None
    # work arrays carry gradients while rans_warp.discretization.linearization records a tape
    _record_gradients: bool = False

    def _viscous_coefficient_args(self) -> list:
        """Kernel arguments of the viscous part of tau and of the time-step scale.

        Returns
        -------
        list
            ``[ViscousParams, wall distance per node]`` (zero coefficients and a
            dummy array here).
        """
        if not hasattr(self, "_no_wall_distance"):
            self._no_wall_distance = wp.zeros(1, dtype=wp.float64, device=self.device)
        return [viscous_params(None), self._no_wall_distance]

    def _strong_source_terms(self, U: wp.array):
        """Extra strong-residual terms at the cell centers and quadrature points (none here).

        Returns
        -------
        tuple of dict or None
            ``(center, points)``: ``vec6d`` arrays per cell type, shapes
            ``(n_cells,)`` and ``(n_cells, n_q)``; or ``None``.
        """
        return None

    @contextmanager
    def geometry(self, coords: np.ndarray | None = None, wall_distance: np.ndarray | None = None):
        """Evaluate the residual with other node positions, within a ``with`` block.

        Every quantity that depends on the coordinates is recomputed on
        entry, and the previous ones are restored on exit. :attr:`mesh` (used for forces and output), the nodal
        volumes of the pseudo-time term and assembled matrices are not touched.

        Parameters
        ----------
        coords : numpy.ndarray, optional
            Node coordinates ``(n_nodes, 3)`` (default: unchanged).
        wall_distance : numpy.ndarray, optional
            Nodal wall distance (RANS; default: unchanged).

        Yields
        ------
        dict of str to warp.array
            The arrays in use, ``coords`` and ``wall_distance``. They carry
            gradients while a :class:`~rans_warp.discretization.linearization.ResidualTape` records.

        Raises
        ------
        ValueError
            If a volume source is set: it was evaluated at the original positions.
        """
        if self._has_source:
            raise ValueError("the geometry cannot change with a volume source set")
        saved = self._geometry_state()
        rg = self._record_gradients
        x = self.dmesh.coords.numpy() if coords is None else np.asarray(coords, dtype=np.float64)
        self.dmesh = replace(self.dmesh, coords=wp.array(x, dtype=wp.vec3d, device=self.device, requires_grad=rg))
        self._hs = {}
        try:
            wd = self._update_geometry(wall_distance)
            yield {"coords": self.dmesh.coords, "wall_distance": wd}
        finally:
            for k, v in saved.items():
                setattr(self, k, v)

    def _geometry_state(self) -> dict:
        """Attributes that depend on the node positions."""
        return {"dmesh": self.dmesh, "_hs": getattr(self, "_hs", {})}

    def _update_geometry(self, wall_distance: np.ndarray | None) -> wp.array | None:
        """Recompute the tables that depend on :attr:`dmesh`; returns the wall distance in use (none here)."""
        return None

    def _shock_params(self) -> ShockParams:
        """Shock-capturing settings as a kernel struct."""
        st = self.settings
        sc = ShockParams()
        sc.coef = st.sc_coefficient if st.shock_capturing else 0.0
        sc.beta = 0 if st.sc_beta is None else st.sc_beta
        sc.kappa = st.sc_smoothing
        sc.method = SC_METHODS[st.sc_method]
        sc.ramp = wp.vec3d(st.sc_pressure_kappa * self.freestream.pressure, *st.sc_pressure_ramp)
        sc.Yinv = self._Yinv
        return sc

    def _shock_width(self, ct: CellType) -> wp.array:
        """Cell length scale :math:`h_s = V_e/S_e` of the Larsson shock capturing (a dummy array otherwise)."""
        if not hasattr(self, "_hs"):
            self._hs = {}
        if ct not in self._hs:
            if self.settings.sc_method == "larsson":
                self._hs[ct] = cell_widths(self.dmesh, ct, self.settings.degree, self.dmesh.coords.requires_grad)
            else:
                self._hs[ct] = wp.zeros(1, dtype=wp.float64, device=self.device)
        return self._hs[ct]

    def _strong_source(self, coeffs: CellCoefficients, ct: CellType) -> wp.array:
        if coeffs.strong_source is not None:
            return coeffs.strong_source[ct]
        return self._source_zero[ct]

    # ------------------------------------------------------------------ setup
    def _resolve_bcs(self, bcs: Mapping[str, BCKind | str]) -> dict[str, BCKind]:
        names = {m.name for m in self.mesh.markers}
        unknown = set(bcs) - names
        if unknown:
            raise ValueError(f"Boundary conditions given for unknown markers: {sorted(unknown)}")
        counts = self.mesh.marker_face_counts()
        out = {}
        for m in self.mesh.markers:
            if m.name in bcs:
                v = bcs[m.name]
                out[m.name] = BCKind[v.upper()] if isinstance(v, str) else BCKind(v)
            elif m.bc_type in self.cgns_bc_kinds:
                out[m.name] = self.cgns_bc_kinds[m.bc_type]
            elif counts.get(m.name, 0) > 0:
                raise ValueError(f"No boundary condition for marker {m.name!r} (bc_type {m.bc_type!r})")
        if not self.viscous:
            strong = [k for k, v in out.items()
                      if v in (BCKind.NO_SLIP_ADIABATIC, BCKind.NO_SLIP_ISOTHERMAL, BCKind.DIRICHLET)]
            if strong:
                raise ValueError(f"No-slip walls and Dirichlet markers {strong} need the Navier-Stokes discretization")
        return out

    def set_boundary_state(self, Ub: np.ndarray) -> None:
        """Set the boundary state :math:`U_b` used by far-field and supersonic-inflow faces.

        Parameters
        ----------
        Ub : numpy.ndarray
            One state per node, shape ``(n_nodes, 6)`` (only boundary nodes are used).
        """
        self.Ub = wp.array(np.asarray(Ub, dtype=np.float64), dtype=vec6d, device=self.device)

    def set_source(self, source: Callable[[np.ndarray], np.ndarray] | None) -> None:
        """Set a volume source :math:`S(\\mathbf x)` (for manufactured solutions).

        Parameters
        ----------
        source : callable or None
            ``S(x) -> (n, 6)`` for points ``(n, 3)``; ``None`` removes it.
        """
        self._has_source = source is not None
        for ct, conn in self.dmesh.cells.items():
            ref = device_reference(ct, self.settings.degree, self.device)
            ne, nq = conn.shape[0], ref.weights.shape[0]
            if source is None:
                self._source_q[ct] = _zero_field((ne, nq), self.device)
                self._source_c[ct] = _zero_field((ne,), self.device)
                continue
            xq = quadrature_points(self.dmesh, ct, self.settings.degree).numpy().reshape(-1, 3)
            self._source_q[ct] = wp.array(np.asarray(source(xq)).reshape(ne, nq, 6), dtype=vec6d, device=self.device)
            Nc = ref.N_center.numpy()[0]
            xc = np.einsum("a,eak->ek", Nc, self.mesh.coords[self.mesh.cells[ct]])
            self._source_c[ct] = wp.array(np.asarray(source(xc)).reshape(ne, 6), dtype=vec6d, device=self.device)

    def freestream_state(self) -> wp.array:
        """A uniform free-stream solution.

        Returns
        -------
        warp.array
            ``vec6d`` array of shape ``(n_nodes,)`` in the solution variables.
        """
        return self.solver_state(np.tile(self.U_inf, (self.mesh.n_nodes, 1)))

    # ------------------------------------------------------------ variables
    @property
    def variables(self) -> str:
        """str: The nodal unknowns, ``"conservative"`` or ``"primitive"`` (:attr:`EulerSettings.variables`)."""
        return self.settings.variables

    def conservative(self, X) -> np.ndarray:
        """Conservative state of nodal unknowns.

        Parameters
        ----------
        X : warp.array or numpy.ndarray
            Nodal unknowns ``(n_nodes, 6)`` in :attr:`variables`.

        Returns
        -------
        numpy.ndarray
            Conservative state ``(n_nodes, 6)`` (a copy).
        """
        return to_conservative(X.numpy() if isinstance(X, wp.array) else X, self.variables)

    def nodal_sampler(self, nodes: np.ndarray):
        """Function that brings the values at some nodes to the host.

        Parameters
        ----------
        nodes : numpy.ndarray
            Node indices.

        Returns
        -------
        callable
            ``sample(X) -> numpy.ndarray``: the rows ``nodes`` of a nodal array (``warp.array``). They are
            gathered on the device, so only they are copied.
        """
        index = wp.array(np.asarray(nodes, dtype=np.int32), dtype=wp.int32, device=self.device)
        return lambda X: wp.indexedarray(X, [index]).numpy()

    def solver_state(self, U: np.ndarray) -> wp.array:
        """Nodal unknowns on the device from a conservative state.

        Parameters
        ----------
        U : numpy.ndarray
            Conservative state ``(n_nodes, 6)``.

        Returns
        -------
        warp.array
            ``vec6d`` array in :attr:`variables`.
        """
        return wp.array(from_conservative(U, self.variables), dtype=vec6d, device=self.device)

    def time_matrix(self, X: wp.array) -> wp.array | None:
        """Nodal :math:`\\partial U/\\partial X` of the pseudo-time term (``None``: the identity).

        Parameters
        ----------
        X : warp.array
            Nodal unknowns.

        Returns
        -------
        warp.array or None
            ``mat66d`` per node for primitive variables, ``None`` for conservative ones.
        """
        if self._vs == 0:
            return None
        out = wp.empty(X.shape[0], dtype=mat66d, device=self.device)
        wp.launch(_state_jacobian_kernel, dim=X.shape[0], inputs=[X, self._vs], outputs=[out], device=self.device)
        return out

    # --------------------------------------------------------------- kernels
    def coefficients(self, U: wp.array) -> CellCoefficients:
        """Evaluate :math:`\\tau_e`, :math:`\\nu_e` and the cell time-step scale at a state.

        Parameters
        ----------
        U : warp.array
            Nodal state (``vec6d``).

        Returns
        -------
        CellCoefficients
            The frozen per-cell coefficients.
        """
        st = self.settings
        rg = self._record_gradients
        tau, nu, dt = {}, {}, {}
        extra = self._strong_source_terms(U)
        for ct, conn in self.dmesh.cells.items():
            ref = device_reference(ct, st.degree, self.device)
            ne = conn.shape[0]
            tau[ct] = wp.empty(ne, dtype=mat66d, device=self.device, requires_grad=rg)
            nu[ct] = wp.empty(ne, dtype=wp.float64, device=self.device, requires_grad=rg)
            dt[ct] = wp.empty(ne, dtype=wp.float64, device=self.device, requires_grad=rg)
            Sc = self._source_c[ct]
            if extra is not None:
                Sc = wp.empty_like(Sc, requires_grad=rg)
                wp.launch(_add_kernel, dim=ne, inputs=[self._source_c[ct], extra[0][ct]], outputs=[Sc],
                          device=self.device)
            wp.launch(
                _coefficients_kernel, dim=ne,
                inputs=[self.dmesh.coords, conn, ref.N_center, ref.dN_center, U, self._vs, Sc,
                        wp.float64(st.entropy_fix), int(st.stabilization == "supg"), self._shock_params(),
                        self._shock_width(ct), *self._viscous_coefficient_args()],
                outputs=[tau[ct], nu[ct], dt[ct]], device=self.device,
            )
        return CellCoefficients(tau, nu, dt, None if extra is None else extra[1])

    def _volume_args(self, ct: CellType, U: wp.array, coeffs: CellCoefficients) -> list:
        """Arguments that the volume kernels of every discretization start with."""
        ref = device_reference(ct, self.settings.degree, self.device)
        return [self.dmesh.coords, self.dmesh.cells[ct], ref.weights, ref.N, ref.dN, U, self._vs, self._source_q[ct],
                self._strong_source(coeffs, ct), coeffs.tau[ct], coeffs.nu[ct], self._sc_enthalpy]

    def _physics_args(self, U: wp.array, coeffs: CellCoefficients) -> list:
        """Further arguments of the volume kernels of this class (none here)."""
        return []

    def _residual_args(self, coeffs: CellCoefficients) -> list:
        """Further arguments of the residual kernel only (none here)."""
        return []

    def _coefficients_for_residual(self, U: wp.array) -> CellCoefficients:
        """:meth:`coefficients` for a residual at the same state, without what the volume kernel evaluates anyway."""
        return self.coefficients(U)

    def residual(self, U: wp.array, coeffs: CellCoefficients | None = None, out: wp.array | None = None) -> wp.array:
        """Steady residual :math:`R(U)`.

        Parameters
        ----------
        U : warp.array
            Nodal state (``vec6d``).
        coeffs : CellCoefficients, optional
            Frozen coefficients (default: evaluated at ``U``).
        out : warp.array, optional
            Output array, overwritten.

        Returns
        -------
        warp.array
            ``vec6d`` residual per node.
        """
        coeffs = coeffs or self._coefficients_for_residual(U)
        R = out if out is not None else wp.empty(self.mesh.n_nodes, dtype=vec6d, device=self.device,
                                                 requires_grad=self._record_gradients)
        R.zero_()
        deg = self.settings.degree
        for ft, faces in self.dmesh.faces.items():
            ref = device_face_reference(ft, deg, self.device)
            wp.launch(
                _bc_residual_kernel, dim=(faces.shape[0], faces.shape[1]),
                inputs=[self.dmesh.coords, faces, self.dmesh.face_markers[ft], self._bc_kind_dev, ref.weights, ref.N,
                        ref.dN, U, self._vs, self.Ub],
                outputs=[R], device=self.device,
            )
        if self._diffusive_nodes is not None:  # the volume kernel then adds only what these rows keep
            wp.launch(_clear_energy_residual_kernel, dim=len(self._diffusive_nodes), inputs=[self._diffusive_nodes],
                      outputs=[R], device=self.device)
        extra = self._physics_args(U, coeffs) + self._residual_args(coeffs)
        for ct, conn in self.dmesh.cells.items():
            wp.launch(self._volume_residual_kernel, dim=conn.shape[0], inputs=self._volume_args(ct, U, coeffs) + extra,
                      outputs=[R], device=self.device)
        return R

    def jacobian(self, U: wp.array, coeffs: CellCoefficients | None = None, out: wps.BsrMatrix | None = None
                 ) -> wps.BsrMatrix:
        """Jacobian :math:`\\partial R/\\partial U` with :math:`\\tau_e` and :math:`\\nu_e` frozen.

        Parameters
        ----------
        U : warp.array
            Nodal state (``vec6d``).
        coeffs : CellCoefficients, optional
            Frozen coefficients (default: evaluated at ``U``).
        out : warp.sparse.BsrMatrix, optional
            Matrix on :attr:`pattern` to overwrite.

        Returns
        -------
        warp.sparse.BsrMatrix
            ``mat66d`` block matrix.
        """
        A = out if out is not None else self.pattern.make_matrix(mat66d)
        for _ in self.jacobian_batches(U, coeffs or self.coefficients(U), A):
            pass
        return A

    def jacobian_batches(self, U: wp.array, coeffs: CellCoefficients, A: wps.BsrMatrix) -> Iterator[None]:
        """The launches of :meth:`jacobian` in portions, so that several GPUs can be supplied in turn.

        Parameters
        ----------
        U : warp.array
            Nodal state (``vec6d``).
        coeffs : CellCoefficients
            Frozen coefficients.
        A : warp.sparse.BsrMatrix
            Matrix on :attr:`pattern`, overwritten; complete when the iterator ends.

        Yields
        ------
        None
            After every batch of cells.
        """
        A.values.zero_()
        deg = self.settings.degree
        for ft, faces in self.dmesh.faces.items():
            ref = device_face_reference(ft, deg, self.device)
            nv = faces.shape[1]
            wp.launch(
                _bc_jacobian_kernel, dim=(faces.shape[0], nv, nv),
                inputs=[self.dmesh.coords, faces, self.dmesh.face_markers[ft], self._bc_kind_dev, ref.weights, ref.N,
                        ref.dN, U, self._vs, self.Ub, self.pattern.offsets, self.pattern.columns],
                outputs=[A.values], device=self.device,
            )
        if self._diffusive_nodes is not None:
            wp.launch(_clear_energy_jacobian_kernel, dim=len(self._diffusive_nodes),
                      inputs=[self._diffusive_nodes, self.pattern.offsets], outputs=[A.values], device=self.device)
        extra = self._physics_args(U, coeffs)
        for ct, conn in self.dmesh.cells.items():
            ref = device_reference(ct, deg, self.device)
            yield from element_matrix_batches(
                self._volume_linearization_kernel, self._volume_args(ct, U, coeffs) + extra, conn, ref.N,
                self.pattern.element_blocks[ct], block_entries(A.values), self.turbulent, self._diffusive_mask)

    def nodal_time_scale(self, coeffs: CellCoefficients) -> wp.array:
        """Local time-step scale of each node: the minimum cell scale around it.

        The pseudo-time step at CFL number :math:`\\sigma` is
        :math:`\\Delta t_i = \\sigma \\times` this value.

        Parameters
        ----------
        coeffs : CellCoefficients
            Coefficients holding the cell scales.

        Returns
        -------
        warp.array
            ``float64`` per node.
        """
        out = wp.full(self.mesh.n_nodes, 1.0e300, dtype=wp.float64, device=self.device)
        for ct, conn in self.dmesh.cells.items():
            wp.launch(_nodal_min_kernel, dim=conn.shape, inputs=[conn, coeffs.dt[ct]], outputs=[out],
                      device=self.device)
        return out
