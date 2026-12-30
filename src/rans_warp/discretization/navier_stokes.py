"""SUPG discretization of the laminar Navier-Stokes equations (milestone M5).

The residual is the Euler residual of :mod:`rans_warp.discretization.euler`
plus the Galerkin viscous terms,

.. math::

   R_i \\mathrel{+}= \\sum_e \\int_{\\Omega_e} \\partial_j\\phi_i\\, F^v_j(U_h, \\nabla U_h)\\, d\\Omega
      - \\int_{\\Gamma_{\\rm open}} \\phi_i\\, F^v_j(U_h, \\nabla U_h)\\, n_j\\, d\\Gamma,

with the viscous flux :math:`F^v` of :mod:`rans_warp.physics.viscous`. The
boundary integral runs over far-field, supersonic, outlet and Dirichlet boundaries,
with the gradient of the cell that owns the face. This one-sided gradient is
only first-order accurate, so these boundaries impose no viscous condition
of their own (an "open" boundary); it is harmless where viscous fluxes are
negligible, but manufactured solutions use strong Dirichlet conditions. The
integral is left out on slip walls and symmetry planes (zero shear stress and
heat flux) and on no-slip walls, where the momentum equations are replaced and
the work of the stress vanishes; the adiabatic condition :math:`q\\cdot n = 0`
is then natural.

Strong conditions replace equations at boundary nodes:

* no-slip walls: :math:`R_{i,1+k} = (\\rho u_k)_i - \\rho_i\\, u_{w,k}`, and on
  isothermal walls also
  :math:`R_{i,4} = (\\rho E)_i - \\rho_i\\big(T_w/(\\gamma(\\gamma-1)) + \\tfrac12|\\mathbf u_w|^2\\big)`
  (nondimensional :math:`T = \\gamma p/\\rho`); the continuity equation is kept;
* Dirichlet markers (``BCKind.DIRICHLET``): :math:`R_i = U_i - U_{b,i}`.

With primitive variables (:attr:`EulerSettings.variables`) the replaced rows
are linear in the unknowns: :math:`R_{i,1+k} = u_{k,i} - u_{w,k}`,
:math:`R_{i,4} = T_i - T_w` (isothermal), :math:`R_{i,5} = \\tilde\\nu_i`
(RANS) and :math:`R_i = Q_i - Q(U_{b,i})` (Dirichlet). The wall pressure, and
the wall temperature of adiabatic walls, stay unknowns of the continuity and
energy equations.

The rows are replaced in the Jacobian as well, and
:attr:`NavierStokesDiscretization.pseudo_time_mask` removes their
pseudo-time term.

The SUPG matrix :math:`\\tau_e` and the time-step scale include the viscous
diffusivity :math:`c_\\mu\\mu/\\rho\\,\\max(4/3, \\gamma/Pr)`. The strong residual
of the SUPG term needs :math:`\\partial_j F^v_j`, whose second-derivative part
is lost inside linear elements; neglecting the term costs one order of
accuracy wherever viscous terms matter. As in :cite:t:`jansen1999`, :math:`F^v(U_h, \\nabla U_h)` is
reconstructed at the nodes and the divergence of its interpolant is used,
frozen in the Jacobian like :math:`\\tau_e`; the reconstruction is a
least-squares patch recovery from the cell centroids (exact for linear
fluxes) instead of their lumped L2 projection. The shock-capturing sensor
uses the same strong residual, so it does not respond to resolved viscous
layers.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import warp as wp
import warp.sparse as wps

from rans_warp.discretization.euler import (
    BCKind, CGNS_BC_KINDS, CellCoefficients, EulerDiscretization, EulerSettings, _grad_n, _interp_state,
)
from rans_warp.mesh.connectivity import find_block
from rans_warp.mesh.elements import CellType, FaceType
from rans_warp.mesh.geometry import cell_jacobian, device_face_reference, device_reference, face_area_vector
from rans_warp.mesh.mesh import UnstructuredMesh
from rans_warp.mesh.reference import REFERENCE_NODES, reference_face, shape_functions, shape_gradients
from rans_warp.mesh.topology import _match, exterior_faces
from rans_warp.physics.gas import GAMMA, FreeStream
from rans_warp.physics.variables import (
    prim_from_cons, primitive_from_conservative, state_conservative, state_jacobian, state_jacobian_dir,
)
from rans_warp.physics.viscous import ViscousGas, ViscousParams, viscous_flux, viscous_flux_tangent, viscous_params
from rans_warp.types import mat36d, mat66d, vec6d

__all__ = ["NS_CGNS_BC_KINDS", "NavierStokesDiscretization"]

NS_CGNS_BC_KINDS: dict[str, BCKind] = {
    **CGNS_BC_KINDS,
    "BCWall": BCKind.NO_SLIP_ADIABATIC,
    "BCWallViscous": BCKind.NO_SLIP_ADIABATIC,
    "BCWallViscousHeatFlux": BCKind.NO_SLIP_ADIABATIC,
    "BCWallViscousIsothermal": BCKind.NO_SLIP_ISOTHERMAL,
}
"""Mapping from CGNS ``BCType_t`` names in viscous runs: walls are no-slip
(``BCWallInviscid`` and ``BCSymmetryPlane`` stay slip walls)."""

_MAX_NODES = 8  # nodes of the largest cell (hexahedron)


# ----------------------------------------------------------------------------
# Warp functions and kernels
# ----------------------------------------------------------------------------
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
def _col(M: mat66d, c: int) -> vec6d:
    return vec6d(M[0, c], M[1, c], M[2, c], M[3, c], M[4, c], M[5, c])


@wp.func
def _grad_tangent(M: mat66d, Hx: mat66d, Hy: mat66d, Hz: mat66d, Nb: wp.float64, gb: wp.vec3d, c: int) -> mat36d:
    """:math:`\\delta(\\partial_j U)` for a unit change of component ``c`` of a node with value ``Nb`` and gradient ``gb``.

    :math:`\\partial_j\\phi_b\\, M e_c + \\phi_b\\, M'[\\partial_j X] e_c`, with ``H`` the
    derivatives of :math:`M` along the three components of :math:`\\nabla X`.
    """
    dG = mat36d()
    for r in range(6):
        dG[0, r] = gb[0] * M[r, c] + Nb * Hx[r, c]
        dG[1, r] = gb[1] * M[r, c] + Nb * Hy[r, c]
        dG[2, r] = gb[2] * M[r, c] + Nb * Hz[r, c]
    return dG


@wp.func
def _unit_tangent(U: vec6d, G: mat36d, M: mat66d, Hx: mat66d, Hy: mat66d, Hz: mat66d, Nb: wp.float64,
                  gb: wp.vec3d, c: int, vp: ViscousParams) -> mat36d:
    """Derivative of :math:`F^v` with respect to component ``c`` of a node with value ``Nb`` and gradient ``gb``."""
    return viscous_flux_tangent(U, G, Nb * _col(M, c), _grad_tangent(M, Hx, Hy, Hz, Nb, gb, c), vp)


@wp.kernel
def _viscous_residual_kernel(
    coords: wp.array(dtype=wp.vec3d),
    conn: wp.array2d(dtype=wp.int32),
    weights: wp.array(dtype=wp.float64),
    N: wp.array2d(dtype=wp.float64),
    dN: wp.array3d(dtype=wp.float64),
    U: wp.array(dtype=vec6d),
    vs: int,
    vp: ViscousParams,
    R: wp.array(dtype=vec6d),
):
    e, a = wp.tid()
    acc = vec6d()
    for q in range(weights.shape[0]):
        J = cell_jacobian(coords, conn, e, dN, q)
        jinv_t = wp.transpose(wp.inverse(J))
        Xh = _interp_state(U, conn, e, N, q)
        Fv = viscous_flux(state_conservative(Xh, vs),
                          _cons_gradient(_gradient(U, conn, e, jinv_t, dN, q), state_jacobian(Xh, vs)), vp)
        ga = _grad_n(jinv_t, dN, q, a)
        w = weights[q] * wp.determinant(J)
        for c in range(6):
            acc[c] += w * (ga[0] * Fv[0, c] + ga[1] * Fv[1, c] + ga[2] * Fv[2, c])
    wp.atomic_add(R, conn[e, a], acc)


@wp.kernel
def _viscous_jacobian_kernel(
    coords: wp.array(dtype=wp.vec3d),
    conn: wp.array2d(dtype=wp.int32),
    weights: wp.array(dtype=wp.float64),
    N: wp.array2d(dtype=wp.float64),
    dN: wp.array3d(dtype=wp.float64),
    U: wp.array(dtype=vec6d),
    vs: int,
    vp: ViscousParams,
    blocks: wp.array2d(dtype=wp.int32),
    values: wp.array(dtype=mat66d),
):
    e, a, b = wp.tid()
    acc = mat66d()
    nc = 5  # laminar F^v does not depend on (and has no) sixth component
    if vp.turb != 0:
        nc = 6
    for q in range(weights.shape[0]):
        J = cell_jacobian(coords, conn, e, dN, q)
        jinv_t = wp.transpose(wp.inverse(J))
        Xh = _interp_state(U, conn, e, N, q)
        GX = _gradient(U, conn, e, jinv_t, dN, q)
        Uh = state_conservative(Xh, vs)
        M = state_jacobian(Xh, vs)
        G = _cons_gradient(GX, M)
        Hx = state_jacobian_dir(Xh, _row(GX, 0), vs)
        Hy = state_jacobian_dir(Xh, _row(GX, 1), vs)
        Hz = state_jacobian_dir(Xh, _row(GX, 2), vs)
        ga = _grad_n(jinv_t, dN, q, a)
        gb = _grad_n(jinv_t, dN, q, b)
        w = weights[q] * wp.determinant(J)
        for c in range(nc):
            dF = _unit_tangent(Uh, G, M, Hx, Hy, Hz, N[q, b], gb, c, vp)
            for r in range(nc):
                acc[r, c] = acc[r, c] + w * (ga[0] * dF[0, r] + ga[1] * dF[1, r] + ga[2] * dF[2, r])
    wp.atomic_add(values, blocks[e, a * conn.shape[1] + b], acc)


@wp.func
def _center_flux(U: wp.array(dtype=vec6d), conn: wp.array2d(dtype=wp.int32), e: int, jinv_t: wp.mat33d,
                 Nc: wp.array2d(dtype=wp.float64), dNc: wp.array3d(dtype=wp.float64), vs: int,
                 vp: ViscousParams) -> mat36d:
    Xc = _interp_state(U, conn, e, Nc, 0)
    return viscous_flux(state_conservative(Xc, vs),
                        _cons_gradient(_gradient(U, conn, e, jinv_t, dNc, 0), state_jacobian(Xc, vs)), vp)


@wp.func
def _cell_volume(coords: wp.array(dtype=wp.vec3d), conn: wp.array2d(dtype=wp.int32), e: int,
                 weights: wp.array(dtype=wp.float64), dN: wp.array3d(dtype=wp.float64)) -> wp.float64:
    v = wp.float64(0.0)
    for q in range(weights.shape[0]):
        v += weights[q] * wp.determinant(cell_jacobian(coords, conn, e, dN, q))
    return v


@wp.func
def _cell_center(coords: wp.array(dtype=wp.vec3d), conn: wp.array2d(dtype=wp.int32), e: int,
                 Nc: wp.array2d(dtype=wp.float64)) -> wp.vec3d:
    x = wp.vec3d()
    for b in range(conn.shape[1]):
        x += Nc[0, b] * coords[conn[e, b]]
    return x


@wp.func
def _first_adjacent(offsets: wp.array(dtype=wp.int32), columns: wp.array(dtype=wp.int32),
                    conn: wp.array2d(dtype=wp.int32), e: int, a: int, i: int) -> int:
    """1 if no node of cell ``e`` before local node ``a`` is adjacent to node ``i``, else 0."""
    first = int(1)
    for a2 in range(a):
        if find_block(offsets, columns, conn[e, a2], i) >= 0:
            first = 0
    return first


@wp.kernel
def _patch_fit_kernel(
    coords: wp.array(dtype=wp.vec3d),
    conn: wp.array2d(dtype=wp.int32),
    weights: wp.array(dtype=wp.float64),
    dN: wp.array3d(dtype=wp.float64),
    Nc: wp.array2d(dtype=wp.float64),
    dNc: wp.array3d(dtype=wp.float64),
    U: wp.array(dtype=vec6d),
    vs: int,
    vp: ViscousParams,
    boundary: wp.array(dtype=wp.int32),
    offsets: wp.array(dtype=wp.int32),
    columns: wp.array(dtype=wp.int32),
    M: wp.array(dtype=wp.mat44d),
    B: wp.array2d(dtype=mat36d),
):
    """Normal equations of the patch recovery of :math:`F^v` at the nodes.

    The sample of a cell is :math:`F^v` at its centroid (where the P1 gradient
    is most accurate), weighted by the cell volume. An interior node collects
    the cells around it; a boundary node, whose one-ring patch can be a single
    layer of cells, those that touch it or one of its neighbors (two rings),
    each once.
    """
    e = wp.tid()
    # values used inside the loops come from functions (reverse mode, see the developer guide)
    vol = _cell_volume(coords, conn, e, weights, dN)
    xc = _cell_center(coords, conn, e, Nc)
    jinv_t = wp.transpose(wp.inverse(cell_jacobian(coords, conn, e, dNc, 0)))
    Fv = _center_flux(U, conn, e, jinv_t, Nc, dNc, vs, vp)
    for a in range(conn.shape[1]):
        j = conn[e, a]
        if boundary[j] == 0:  # interior node: one ring
            d = xc - coords[j]
            p = wp.vec4d(wp.float64(1.0), d[0], d[1], d[2])
            wp.atomic_add(M, j, vol * wp.outer(p, p))
            for k in range(4):
                wp.atomic_add(B, j, k, (vol * p[k]) * Fv)
        for blk in range(offsets[j], offsets[j + 1]):
            i = columns[blk]
            if boundary[i] != 0:
                # count the cell once per boundary node: only through its first node adjacent to i
                if _first_adjacent(offsets, columns, conn, e, a, i) != 0:
                    d2 = xc - coords[i]
                    p2 = wp.vec4d(wp.float64(1.0), d2[0], d2[1], d2[2])
                    wp.atomic_add(M, i, vol * wp.outer(p2, p2))
                    for k in range(4):
                        wp.atomic_add(B, i, k, (vol * p2[k]) * Fv)


@wp.kernel
def _patch_solve_kernel(M: wp.array(dtype=wp.mat44d), B: wp.array2d(dtype=mat36d), Fp: wp.array(dtype=mat36d)):
    """Value at the node of the fitted linear function (the patch mean if the fit is singular)."""
    i = wp.tid()
    A = M[i]
    # scale the linear terms to O(1) for a well-conditioned inverse
    h = wp.sqrt(wp.max(A[1, 1] + A[2, 2] + A[3, 3], wp.float64(1.0e-300)) / A[0, 0])
    Dg = wp.diag(wp.vec4d(wp.float64(1.0), wp.float64(1.0) / h, wp.float64(1.0) / h, wp.float64(1.0) / h))
    As = Dg * A * Dg
    if wp.abs(wp.determinant(As)) > wp.float64(1.0e-10) * As[0, 0] * As[0, 0] * As[0, 0] * As[0, 0]:
        Ainv = Dg * wp.inverse(As) * Dg
        F = mat36d()
        for m in range(4):
            F += Ainv[0, m] * B[i, m]
        Fp[i] = F
    else:
        Fp[i] = B[i, 0] / A[0, 0]


@wp.func
def _flux_divergence(Fp: wp.array(dtype=mat36d), conn: wp.array2d(dtype=wp.int32), e: int, jinv_t: wp.mat33d,
                     dN: wp.array3d(dtype=wp.float64), q: int) -> vec6d:
    d = vec6d()
    for b in range(conn.shape[1]):
        g = _grad_n(jinv_t, dN, q, b)
        F = Fp[conn[e, b]]
        for c in range(6):
            d[c] += g[0] * F[0, c] + g[1] * F[1, c] + g[2] * F[2, c]
    return d


@wp.kernel
def _flux_divergence_kernel(
    coords: wp.array(dtype=wp.vec3d),
    conn: wp.array2d(dtype=wp.int32),
    dN: wp.array3d(dtype=wp.float64),
    dNc: wp.array3d(dtype=wp.float64),
    Fp: wp.array(dtype=mat36d),
    Dq: wp.array2d(dtype=vec6d),
    Dc: wp.array(dtype=vec6d),
):
    """Divergence of the interpolated projected flux at the quadrature points and the cell center."""
    e = wp.tid()
    for q in range(Dq.shape[1]):
        jinv_t = wp.transpose(wp.inverse(cell_jacobian(coords, conn, e, dN, q)))
        Dq[e, q] = _flux_divergence(Fp, conn, e, jinv_t, dN, q)
    jinv_t = wp.transpose(wp.inverse(cell_jacobian(coords, conn, e, dNc, 0)))
    Dc[e] = _flux_divergence(Fp, conn, e, jinv_t, dNc, 0)


@wp.func
def _face_state(U: wp.array(dtype=vec6d), own: wp.array2d(dtype=wp.int32), fN: wp.array3d(dtype=wp.float64),
                f: int, q: int) -> vec6d:
    s = vec6d()
    for b in range(_MAX_NODES):
        nb = own[f, b]
        if nb >= 0:
            s += fN[f, q, b] * U[nb]
    return s


@wp.func
def _face_gradient(U: wp.array(dtype=vec6d), own: wp.array2d(dtype=wp.int32), fG: wp.array3d(dtype=wp.vec3d),
                   f: int, q: int) -> mat36d:
    G = mat36d()
    for b in range(_MAX_NODES):
        nb = own[f, b]
        if nb >= 0:
            g = fG[f, q, b]
            Ub = U[nb]
            for j in range(3):
                for c in range(6):
                    G[j, c] += g[j] * Ub[c]
    return G


@wp.func
def _owner_jacobian(coords: wp.array(dtype=wp.vec3d), own: wp.array2d(dtype=wp.int32), fD: wp.array3d(dtype=wp.vec3d),
                    f: int, q: int) -> wp.mat33d:
    """Jacobian of the owner cell of face ``f`` at the face quadrature point ``q``."""
    J = wp.mat33d()
    for a in range(own.shape[1]):
        if own[f, a] >= 0:
            J += wp.outer(coords[own[f, a]], fD[f, q, a])
    return J


@wp.kernel
def _face_gradient_kernel(coords: wp.array(dtype=wp.vec3d), own: wp.array2d(dtype=wp.int32),
                          fD: wp.array3d(dtype=wp.vec3d), fG: wp.array3d(dtype=wp.vec3d)):
    """Physical gradients of the owner's shape functions at the face quadrature points."""
    f, q = wp.tid()
    jinv_t = wp.transpose(wp.inverse(_owner_jacobian(coords, own, fD, f, q)))
    for a in range(own.shape[1]):
        fG[f, q, a] = jinv_t * fD[f, q, a]


@wp.kernel
def _viscous_bc_residual_kernel(
    coords: wp.array(dtype=wp.vec3d),
    faces: wp.array2d(dtype=wp.int32),
    active: wp.array(dtype=wp.int32),
    weights: wp.array(dtype=wp.float64),
    N: wp.array2d(dtype=wp.float64),
    dN: wp.array3d(dtype=wp.float64),
    own: wp.array2d(dtype=wp.int32),
    fN: wp.array3d(dtype=wp.float64),
    fG: wp.array3d(dtype=wp.vec3d),
    U: wp.array(dtype=vec6d),
    vs: int,
    vp: ViscousParams,
    R: wp.array(dtype=vec6d),
):
    f, a = wp.tid()
    if active[f] == 0:
        return
    acc = vec6d()
    for q in range(weights.shape[0]):
        n = face_area_vector(coords, faces, f, dN, q)
        Xh = _face_state(U, own, fN, f, q)
        Fv = viscous_flux(state_conservative(Xh, vs),
                          _cons_gradient(_face_gradient(U, own, fG, f, q), state_jacobian(Xh, vs)), vp)
        w = weights[q] * N[q, a]
        for c in range(6):
            acc[c] -= w * (n[0] * Fv[0, c] + n[1] * Fv[1, c] + n[2] * Fv[2, c])
    wp.atomic_add(R, faces[f, a], acc)


@wp.kernel
def _viscous_bc_jacobian_kernel(
    coords: wp.array(dtype=wp.vec3d),
    faces: wp.array2d(dtype=wp.int32),
    active: wp.array(dtype=wp.int32),
    weights: wp.array(dtype=wp.float64),
    N: wp.array2d(dtype=wp.float64),
    dN: wp.array3d(dtype=wp.float64),
    own: wp.array2d(dtype=wp.int32),
    fN: wp.array3d(dtype=wp.float64),
    fG: wp.array3d(dtype=wp.vec3d),
    U: wp.array(dtype=vec6d),
    vs: int,
    vp: ViscousParams,
    offsets: wp.array(dtype=wp.int32),
    columns: wp.array(dtype=wp.int32),
    values: wp.array(dtype=mat66d),
):
    f, a, b = wp.tid()
    nb = own[f, b]
    if active[f] == 0 or nb < 0:
        return
    acc = mat66d()
    nc = 5
    if vp.turb != 0:
        nc = 6
    for q in range(weights.shape[0]):
        n = face_area_vector(coords, faces, f, dN, q)
        Xh = _face_state(U, own, fN, f, q)
        GX = _face_gradient(U, own, fG, f, q)
        Uh = state_conservative(Xh, vs)
        M = state_jacobian(Xh, vs)
        G = _cons_gradient(GX, M)
        Hx = state_jacobian_dir(Xh, _row(GX, 0), vs)
        Hy = state_jacobian_dir(Xh, _row(GX, 1), vs)
        Hz = state_jacobian_dir(Xh, _row(GX, 2), vs)
        w = weights[q] * N[q, a]
        for c in range(nc):
            dF = _unit_tangent(Uh, G, M, Hx, Hy, Hz, fN[f, q, b], fG[f, q, b], c, vp)
            for r in range(nc):
                acc[r, c] = acc[r, c] - w * (n[0] * dF[0, r] + n[1] * dF[1, r] + n[2] * dF[2, r])
    wp.atomic_add(values, find_block(offsets, columns, faces[f, a], nb), acc)


@wp.kernel
def _strong_bc_residual_kernel(nodes: wp.array(dtype=wp.int32), rows: wp.array(dtype=vec6d),
                               coef: wp.array(dtype=vec6d), dirichlet: wp.array(dtype=wp.int32), vs: int,
                               U: wp.array(dtype=vec6d), Ub: wp.array(dtype=vec6d), R: wp.array(dtype=vec6d)):
    """Replaced rows.

    Conservative variables: :math:`R_c = U_c - a_c \\rho` (no-slip) or
    :math:`R_c = U_c - U_{b,c}` (Dirichlet). Primitive variables:
    :math:`R_c = Q_c - a_c` (no-slip) or :math:`R_c = Q_c - Q(U_b)_c` (Dirichlet).
    """
    k = wp.tid()
    i = nodes[k]
    Ui = U[i]
    R0 = R[i]
    r = vec6d()  # each component is written once (reverse mode, see the developer guide)
    target = Ub[i]
    if vs != 0:
        target = prim_from_cons(Ub[i])
    for c in range(6):
        if rows[k][c] != wp.float64(0.0):
            if dirichlet[k] != 0:
                r[c] = Ui[c] - target[c]
            elif vs != 0:
                r[c] = Ui[c] - coef[k][c]
            else:
                r[c] = Ui[c] - coef[k][c] * Ui[0]
        else:
            r[c] = R0[c]
    R[i] = r


@wp.kernel
def _strong_bc_jacobian_kernel(nodes: wp.array(dtype=wp.int32), rows: wp.array(dtype=vec6d),
                               coef: wp.array(dtype=vec6d), dirichlet: wp.array(dtype=wp.int32), vs: int,
                               offsets: wp.array(dtype=wp.int32), columns: wp.array(dtype=wp.int32),
                               values: wp.array(dtype=mat66d)):
    k = wp.tid()
    i = nodes[k]
    for blk in range(offsets[i], offsets[i + 1]):
        B = values[blk]
        for r in range(6):
            if rows[k][r] != wp.float64(0.0):
                for c in range(6):
                    B[r, c] = wp.float64(0.0)
                if columns[blk] == i:
                    B[r, r] = wp.float64(1.0)
                    if dirichlet[k] == 0 and vs == 0:
                        B[r, 0] = B[r, 0] - coef[k][r]
        values[blk] = B


# ----------------------------------------------------------------------------
# Host-side face tables
# ----------------------------------------------------------------------------
@wp.kernel
def _clear_energy_residual_kernel(nodes: wp.array(dtype=wp.int32), R: wp.array(dtype=vec6d)):
    """Remove what the energy equation of the given nodes holds so far (``wall_energy = "diffusive"``)."""
    i = nodes[wp.tid()]
    R0 = R[i]
    R[i] = vec6d(R0[0], R0[1], R0[2], R0[3], wp.float64(0.0), R0[5])


@wp.kernel
def _energy_source_kernel(coords: wp.array(dtype=wp.vec3d), conn: wp.array2d(dtype=wp.int32),
                          weights: wp.array(dtype=wp.float64), N: wp.array2d(dtype=wp.float64),
                          dN: wp.array3d(dtype=wp.float64), S: wp.array2d(dtype=vec6d), diffusive: wp.array(dtype=wp.int32),
                          R: wp.array(dtype=vec6d)):
    """Put the body source back into the cleared rows; without it a nonzero source acts like a wall heat flux."""
    e, a = wp.tid()
    i = conn[e, a]
    if diffusive[i] == 0:
        return
    s = wp.float64(0.0)
    for q in range(weights.shape[0]):
        s += weights[q] * wp.determinant(cell_jacobian(coords, conn, e, dN, q)) * N[q, a] * S[e, q][4]
    wp.atomic_add(R, i, vec6d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0), wp.float64(0.0), -s, wp.float64(0.0)))


@wp.kernel
def _clear_energy_jacobian_kernel(nodes: wp.array(dtype=wp.int32), offsets: wp.array(dtype=wp.int32),
                                  values: wp.array(dtype=mat66d)):
    i = nodes[wp.tid()]
    for blk in range(offsets[i], offsets[i + 1]):
        B = values[blk]
        for c in range(6):
            B[4, c] = wp.float64(0.0)
        values[blk] = B


def _owner_tables(mesh: UnstructuredMesh, degree: int) -> dict[FaceType, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Owner-cell nodes, shape functions and reference gradients at the face quadrature points.

    Returns, per boundary face type, ``own (nf, 8)`` (owner node indices,
    ``-1`` padded), ``fN (nf, nq, 8)`` and ``fD (nf, nq, 8, 3)``. They do not depend on the
    node positions; :func:`_face_gradient_kernel` turns ``fD`` into physical gradients.
    """
    ext = exterior_faces(mesh)
    out = {}
    for ft, faces in mesh.faces.items():
        if len(faces) == 0:
            continue
        idx = _match(faces, ext.faces[ft])
        if np.any(idx < 0):
            raise ValueError(f"{int(np.sum(idx < 0))} boundary faces are not exterior faces of the volume mesh")
        otype, ocell = ext.owner_type[ft][idx], ext.owner_cell[ft][idx]
        Nf = reference_face(ft, degree).N  # (nq, nfn)
        nf, nq = len(faces), Nf.shape[0]
        own = np.full((nf, _MAX_NODES), -1, dtype=np.int32)
        fN = np.zeros((nf, nq, _MAX_NODES))
        fD = np.zeros((nf, nq, _MAX_NODES, 3))
        for ct in np.unique(otype):
            ct = CellType(int(ct))
            sel = np.nonzero(otype == ct)[0]
            cells = mesh.cells[ct][ocell[sel]]  # (m, nn)
            nn = cells.shape[1]
            # local index of each face node in its owner cell
            loc = np.argmax(cells[:, None, :] == faces[sel][:, :, None], axis=2)  # (m, nfn)
            # the face is affine in reference space: map its quadrature points into the owner cell
            xi = np.einsum("qa,mad->mqd", Nf, REFERENCE_NODES[ct][loc])
            pts = xi.reshape(-1, 3)
            Nc = shape_functions(ct, pts).reshape(len(sel), nq, nn)
            dNc = shape_gradients(ct, pts).reshape(len(sel), nq, nn, 3)
            own[sel, :nn] = cells
            fN[sel, :, :nn] = Nc
            fD[sel, :, :nn] = dNc
        out[ft] = (own, fN, fD)
    return out


# ----------------------------------------------------------------------------
# Discretization class
# ----------------------------------------------------------------------------
class NavierStokesDiscretization(EulerDiscretization):
    """Residual and Jacobian of the SUPG laminar Navier-Stokes discretization.

    Parameters
    ----------
    mesh : UnstructuredMesh
        Mesh with outward-oriented, marked boundary faces.
    freestream : FreeStream
        Free-stream conditions (positive Mach number).
    gas : ViscousGas
        Reynolds number and transport properties.
    bcs : mapping of str to BCKind or str, optional
        Boundary condition of each marker; markers not listed are mapped from
        their CGNS ``bc_type`` with :data:`NS_CGNS_BC_KINDS`.
    settings : EulerSettings, optional
        Numerical settings.
    wall_temperature : float or mapping of str to float, optional
        Nondimensional temperature :math:`T_w/T_\\infty` of isothermal walls,
        one value for all or one per marker (default 1).
    wall_velocity : mapping of str to sequence of float, optional
        Velocity of moving no-slip walls per marker, in units of the free-stream
        speed of sound (default: at rest).
    viscous_strong_residual : bool, optional
        Include the divergence of the reconstructed viscous flux in the SUPG
        strong residual (default). Without it the scheme is first-order
        accurate where viscous terms are significant and :math:`\\tau_e` is
        not diffusion-limited.
    device : warp.context.Device or str, optional
        Device.

    Attributes
    ----------
    gas : ViscousGas
        Transport properties.
    c_mu, c_q : float
        Scaling factors of the stress and the heat flux.
    wall_markers, dirichlet_markers : list of str
        Markers with no-slip and with Dirichlet conditions.
    strong_nodes : numpy.ndarray
        Nodes with strong conditions (no-slip or Dirichlet).
    wall_nodes : numpy.ndarray
        Nodes with strong no-slip conditions (no-slip wins over Dirichlet at
        shared nodes, isothermal over adiabatic).
    pseudo_time_mask : warp.array or None
        ``vec6d`` per node, 0 for the equations replaced by strong conditions
        (``None`` without strong conditions).

    Raises
    ------
    ValueError
        For unknown markers in ``wall_temperature`` or ``wall_velocity``, a
        non-positive wall temperature, or an invalid boundary.
    """

    cgns_bc_kinds = NS_CGNS_BC_KINDS
    viscous = True
    #: Whether the equations include the Spalart-Allmaras model (set by the RANS subclass).
    turbulent = False

    def __init__(
        self,
        mesh: UnstructuredMesh,
        freestream: FreeStream,
        gas: ViscousGas,
        bcs: Mapping[str, BCKind | str] | None = None,
        settings: EulerSettings | None = None,
        wall_temperature: float | Mapping[str, float] = 1.0,
        wall_velocity: Mapping[str, Sequence[float]] | None = None,
        viscous_strong_residual: bool | None = None,
        device=None,
    ):
        self.gas = gas
        self.c_mu, self.c_q = gas.coefficients(freestream.mach)
        self.viscous_params = viscous_params(gas, freestream.mach, getattr(self, "turbulence", None))
        super().__init__(mesh, freestream, bcs, settings, device)
        self.viscous_strong_residual = (self.settings.viscous_strong_residual if viscous_strong_residual is None
                                        else bool(viscous_strong_residual))
        self._setup_walls(wall_temperature, wall_velocity or {})
        self._boundary_nodes = mesh.boundary_nodes()
        flag = np.zeros(mesh.n_nodes, dtype=np.int32)
        flag[self._boundary_nodes] = 1
        self._boundary_flag = wp.array(flag, dtype=wp.int32, device=self.device)
        tables = _owner_tables(mesh, self.settings.degree)
        open_kinds = (BCKind.FARFIELD, BCKind.SUPERSONIC_INFLOW, BCKind.SUPERSONIC_OUTFLOW, BCKind.DIRICHLET,
                      BCKind.PRESSURE_OUTLET)
        is_open = np.array([self.bc_kinds.get(m.name) in open_kinds for m in mesh.markers] or [False])
        self._face_reference = {}
        for ft, (own, fN, fD) in tables.items():
            active = is_open[mesh.face_markers[ft]].astype(np.int32)
            self._face_reference[ft] = (
                wp.array(active, dtype=wp.int32, device=self.device),
                wp.array(own, dtype=wp.int32, device=self.device),
                wp.array(fN, dtype=wp.float64, device=self.device),
                wp.array(fD, dtype=wp.vec3d, device=self.device),
            )
        self._update_face_tables()

    def _update_face_tables(self) -> None:
        """Owner-cell gradients at the boundary-face quadrature points for the current node positions."""
        self._face_tables = {}
        for ft, (active, own, fN, fD) in self._face_reference.items():
            fG = wp.empty(fD.shape, dtype=wp.vec3d, device=self.device, requires_grad=self.dmesh.coords.requires_grad)
            wp.launch(_face_gradient_kernel, dim=fD.shape[:2], inputs=[self.dmesh.coords, own, fD], outputs=[fG],
                      device=self.device)
            self._face_tables[ft] = (active, own, fN, fG)

    def _geometry_state(self) -> dict:
        return {**super()._geometry_state(), "_face_tables": self._face_tables}

    def _update_geometry(self, wall_distance: np.ndarray | None) -> wp.array | None:
        self._update_face_tables()
        return super()._update_geometry(wall_distance)

    def _viscous_coefficient_args(self) -> list:
        return [self.viscous_params, self._wall_distance_dev()]

    def _wall_distance_dev(self) -> wp.array:
        """Nodal wall distance on the device (a dummy array for laminar flow)."""
        if not hasattr(self, "_no_wall_distance"):
            self._no_wall_distance = wp.zeros(1, dtype=wp.float64, device=self.device)
        return self._no_wall_distance

    def _strong_source_terms(self, U: wp.array):
        """Divergence of the reconstructed viscous flux, the viscous part of the strong residual.

        Nodal values :math:`\\tilde F^v_i` of the viscous flux are recovered from
        its cell-centroid values by a linear least-squares fit over the patch of
        each node (one ring of cells, two at boundary nodes), which is exact for
        linear fluxes on any mesh; :math:`\\partial_j \\tilde F^v_j` of the
        interpolant is then evaluated in each cell. This replaces the lumped L2
        projection of :cite:t:`jansen1999`, which is only first-order accurate at
        boundary nodes and on non-symmetric patches.
        """
        if not self.viscous_strong_residual:
            return None
        deg, law, dev = self.settings.degree, self._law_args(), self.device
        n = self.mesh.n_nodes
        rg = self._record_gradients
        Fp = wp.empty(n, dtype=mat36d, device=dev, requires_grad=rg)
        M = wp.zeros(n, dtype=wp.mat44d, device=dev, requires_grad=rg)
        B = wp.zeros((n, 4), dtype=mat36d, device=dev, requires_grad=rg)
        for ct, conn in self.dmesh.cells.items():
            ref = device_reference(ct, deg, dev)
            wp.launch(_patch_fit_kernel, dim=conn.shape[0],
                      inputs=[self.dmesh.coords, conn, ref.weights, ref.dN, ref.N_center, ref.dN_center, U, self._vs, *law,
                              self._boundary_flag, self.pattern.offsets, self.pattern.columns],
                      outputs=[M, B], device=dev)
        wp.launch(_patch_solve_kernel, dim=n, inputs=[M, B], outputs=[Fp], device=dev)
        center, points = {}, {}
        for ct, conn in self.dmesh.cells.items():
            ref = device_reference(ct, deg, dev)
            ne = conn.shape[0]
            points[ct] = wp.empty((ne, ref.weights.shape[0]), dtype=vec6d, device=dev, requires_grad=rg)
            center[ct] = wp.empty(ne, dtype=vec6d, device=dev, requires_grad=rg)
            wp.launch(_flux_divergence_kernel, dim=ne, inputs=[self.dmesh.coords, conn, ref.dN, ref.dN_center, Fp],
                      outputs=[points[ct], center[ct]], device=dev)
        return center, points

    def _law_args(self) -> list:
        return [self.viscous_params]

    def _extra_residual(self, U: wp.array, R: wp.array, coeffs: CellCoefficients | None = None) -> None:
        """Add further volume terms to the residual before the strong rows are replaced (none here)."""

    def _extra_jacobian(self, U: wp.array, A: wps.BsrMatrix, coeffs: CellCoefficients | None = None) -> None:
        """Add the Jacobian of :meth:`_extra_residual` (none here)."""

    # ------------------------------------------------------- strong conditions
    def _setup_walls(self, wall_temperature, wall_velocity) -> None:
        names = {m.name for m in self.mesh.markers}
        if isinstance(wall_temperature, Mapping):
            unknown = set(wall_temperature) - names
            if unknown:
                raise ValueError(f"wall_temperature given for unknown markers: {sorted(unknown)}")
        unknown = set(wall_velocity) - names
        if unknown:
            raise ValueError(f"wall_velocity given for unknown markers: {sorted(unknown)}")
        n = self.mesh.n_nodes
        rows = np.zeros((n, 6))
        coef = np.zeros((n, 6))
        target = np.zeros((n, 6))  # primitive variables: values of the replaced unknowns
        dirichlet = np.zeros(n, dtype=np.int32)
        u_w = np.zeros((n, 3))
        T_w = np.ones(n)
        iso = np.zeros(n, dtype=bool)
        # later conditions win at shared nodes: Dirichlet, then adiabatic, then isothermal walls
        priority = {BCKind.DIRICHLET: 0, BCKind.NO_SLIP_ADIABATIC: 1, BCKind.NO_SLIP_ISOTHERMAL: 2}
        strong = sorted(((priority[k], name, k) for name, k in self.bc_kinds.items() if k in priority))
        self.wall_markers = [name for _, name, k in strong if k != BCKind.DIRICHLET]
        self.dirichlet_markers = [name for _, name, k in strong if k == BCKind.DIRICHLET]
        for _, name, kind in strong:
            nodes = self.mesh.boundary_nodes([name])
            rows[nodes] = 0.0
            coef[nodes] = 0.0
            iso[nodes] = False
            u_w[nodes] = 0.0
            if kind == BCKind.DIRICHLET:
                dirichlet[nodes] = 1
                rows[nodes] = 1.0
                continue
            dirichlet[nodes] = 0
            u_w[nodes] = np.asarray(wall_velocity.get(name, (0.0, 0.0, 0.0)), dtype=np.float64)
            rows[nodes, 1:4] = 1.0
            coef[nodes, 1:4] = u_w[nodes]
            target[nodes] = 0.0
            target[nodes, 1:4] = u_w[nodes]
            if self.turbulent:
                rows[nodes, 5] = 1.0  # rho nut = 0 at the wall
            if kind == BCKind.NO_SLIP_ISOTHERMAL:
                T = wall_temperature.get(name, 1.0) if isinstance(wall_temperature, Mapping) else wall_temperature
                if not T > 0.0:
                    raise ValueError(f"Wall temperature of {name!r} must be positive, got {T}")
                iso[nodes] = True
                T_w[nodes] = T
                rows[nodes, 4] = 1.0
                target[nodes, 4] = T
                # specific total energy at the wall
                coef[nodes, 4] = T / (GAMMA * (GAMMA - 1.0)) + 0.5 * np.sum(u_w[nodes] ** 2, axis=1)
        strong_nodes = np.nonzero(rows.any(axis=1))[0].astype(np.int32)
        self.strong_nodes = strong_nodes
        self.wall_nodes = strong_nodes[dirichlet[strong_nodes] == 0]
        self.wall_velocity = u_w
        self.wall_isothermal = iso
        self.wall_temperature = T_w
        self._strong_rows, self._strong_coef, self._strong_dirichlet = rows, coef, dirichlet.astype(bool)
        s, dev = strong_nodes, self.device
        if self.settings.wall_energy == "diffusive":
            adiabatic = self.wall_nodes[~iso[self.wall_nodes]].astype(np.int32)
            if len(adiabatic):
                self._diffusive_nodes = wp.array(adiabatic, dtype=wp.int32, device=dev)
                mask = np.zeros(n, dtype=np.int32)
                mask[adiabatic] = 1
                self._diffusive_mask = wp.array(mask, dtype=wp.int32, device=dev)
        self._strong_dev = (
            wp.array(s, dtype=wp.int32, device=dev),
            wp.array(rows[s], dtype=vec6d, device=dev),
            wp.array((target if self._vs else coef)[s], dtype=vec6d, device=dev),
            wp.array(dirichlet[s], dtype=wp.int32, device=dev),
            self._vs,
        )
        self.pseudo_time_mask = None if len(s) == 0 else wp.array(1.0 - rows, dtype=vec6d, device=dev)

    def apply_strong_conditions(self, U: np.ndarray, keep_pressure: bool = False) -> np.ndarray:
        """Overwrite the values of a host state that strong conditions determine.

        No-slip nodes get the wall momentum (and the wall energy on isothermal
        walls) at their current density; Dirichlet nodes get the boundary state.
        With ``keep_pressure``, the energy of adiabatic no-slip nodes is reset so
        that their pressure is unchanged (an impulsive start without the
        pressure jump that dropping the kinetic energy would create).

        Parameters
        ----------
        U : numpy.ndarray
            Conservative state ``(n_nodes, 6)`` (modified in place).
        keep_pressure : bool, optional
            Keep the pressure of adiabatic wall nodes.

        Returns
        -------
        numpy.ndarray
            ``U``.
        """
        s = self.strong_nodes
        if len(s) == 0:
            return U
        rows = self._strong_rows[s] != 0.0
        d = self._strong_dirichlet[s]
        p = (GAMMA - 1.0) * (U[s, 4] - 0.5 * np.sum(U[s, 1:4] ** 2, axis=1) / U[s, 0])
        target = self._strong_coef[s] * U[s, :1]
        target[d] = self.Ub.numpy()[s[d]]
        U[s] = np.where(rows, target, U[s])
        if keep_pressure:
            adiabatic = ~d & ~rows[:, 4]
            Us = U[s]
            Us[adiabatic, 4] = p[adiabatic] / (GAMMA - 1.0) + 0.5 * np.sum(Us[adiabatic, 1:4] ** 2, axis=1) / Us[
                adiabatic, 0]
            U[s] = Us
        return U

    def freestream_state(self) -> wp.array:
        """Free stream with the strong conditions imposed.

        Adiabatic walls keep the free-stream pressure. Isothermal walls keep the
        free-stream density with conservative unknowns (their pressure follows
        from :math:`T_w`) and the free-stream pressure with primitive unknowns.

        Returns
        -------
        warp.array
            ``vec6d`` array of shape ``(n_nodes,)`` in the solution variables.
        """
        U = self.apply_strong_conditions(np.tile(self.U_inf, (self.mesh.n_nodes, 1)), keep_pressure=True)
        if self._vs == 0:
            return self.solver_state(U)
        X = primitive_from_conservative(U)
        iso = np.nonzero(self.wall_isothermal)[0]
        X[iso, 0] = self.freestream.pressure
        return wp.array(X, dtype=vec6d, device=self.device)

    # --------------------------------------------------------------- kernels
    def residual(self, U: wp.array, coeffs: CellCoefficients | None = None, out: wp.array | None = None,
                 strong: bool = True) -> wp.array:
        """Steady residual :math:`R(U)` with viscous terms and strong conditions.

        Parameters
        ----------
        U : warp.array
            Nodal state (``vec6d``).
        coeffs : CellCoefficients, optional
            Frozen coefficients (default: evaluated at ``U``).
        out : warp.array, optional
            Output array, overwritten.
        strong : bool, optional
            Replace the rows of strong conditions (default). ``False`` keeps the
            weak-form rows, whose momentum part at no-slip nodes is the wall
            traction (see :meth:`wall_forces`).

        Returns
        -------
        warp.array
            ``vec6d`` residual per node.
        """
        R = super().residual(U, coeffs, out)
        if self._diffusive_nodes is not None:  # before the viscous terms, which these rows keep
            wp.launch(_clear_energy_residual_kernel, dim=len(self._diffusive_nodes), inputs=[self._diffusive_nodes],
                      outputs=[R], device=self.device)
            if self._has_source:
                for ct, conn in self.dmesh.cells.items():
                    ref = device_reference(ct, self.settings.degree, self.device)
                    wp.launch(_energy_source_kernel, dim=conn.shape,
                              inputs=[self.dmesh.coords, conn, ref.weights, ref.N, ref.dN, self._source_q[ct],
                                      self._diffusive_mask], outputs=[R], device=self.device)
        deg, law = self.settings.degree, self._law_args()
        for ct, conn in self.dmesh.cells.items():
            ref = device_reference(ct, deg, self.device)
            wp.launch(_viscous_residual_kernel, dim=(conn.shape[0], conn.shape[1]),
                      inputs=[self.dmesh.coords, conn, ref.weights, ref.N, ref.dN, U, self._vs, *law], outputs=[R],
                      device=self.device)
        for ft, faces in self.dmesh.faces.items():
            ref = device_face_reference(ft, deg, self.device)
            active, own, fN, fG = self._face_tables[ft]
            wp.launch(_viscous_bc_residual_kernel, dim=(faces.shape[0], faces.shape[1]),
                      inputs=[self.dmesh.coords, faces, active, ref.weights, ref.N, ref.dN, own, fN, fG, U, self._vs,
                              *law],
                      outputs=[R], device=self.device)
        self._extra_residual(U, R, coeffs)
        if strong and len(self.strong_nodes):
            wp.launch(_strong_bc_residual_kernel, dim=len(self.strong_nodes), inputs=[*self._strong_dev, U, self.Ub],
                      outputs=[R], device=self.device)
        return R

    def jacobian(self, U: wp.array, coeffs: CellCoefficients | None = None, out: wps.BsrMatrix | None = None
                 ) -> wps.BsrMatrix:
        """Jacobian :math:`\\partial R/\\partial U` (viscous terms exact, :math:`\\tau_e` and :math:`\\nu_e` frozen).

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
        A = super().jacobian(U, coeffs, out)
        if self._diffusive_nodes is not None:
            wp.launch(_clear_energy_jacobian_kernel, dim=len(self._diffusive_nodes),
                      inputs=[self._diffusive_nodes, self.pattern.offsets], outputs=[A.values], device=self.device)
        deg, law = self.settings.degree, self._law_args()
        for ct, conn in self.dmesh.cells.items():
            ref = device_reference(ct, deg, self.device)
            nv = conn.shape[1]
            wp.launch(_viscous_jacobian_kernel, dim=(conn.shape[0], nv, nv),
                      inputs=[self.dmesh.coords, conn, ref.weights, ref.N, ref.dN, U, self._vs, *law,
                              self.pattern.element_blocks[ct]],
                      outputs=[A.values], device=self.device)
        for ft, faces in self.dmesh.faces.items():
            ref = device_face_reference(ft, deg, self.device)
            active, own, fN, fG = self._face_tables[ft]
            wp.launch(_viscous_bc_jacobian_kernel, dim=(faces.shape[0], faces.shape[1], _MAX_NODES),
                      inputs=[self.dmesh.coords, faces, active, ref.weights, ref.N, ref.dN, own, fN, fG, U, self._vs,
                              *law, self.pattern.offsets, self.pattern.columns],
                      outputs=[A.values], device=self.device)
        self._extra_jacobian(U, A, coeffs)
        if len(self.strong_nodes):
            wp.launch(_strong_bc_jacobian_kernel, dim=len(self.strong_nodes),
                      inputs=[*self._strong_dev, self.pattern.offsets, self.pattern.columns], outputs=[A.values],
                      device=self.device)
        return A

    def wall_forces(self, U: wp.array) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Force of the fluid on the no-slip walls, per wall node.

        The viscous traction is recovered from the weak-form momentum residual
        at the wall nodes (the discrete reaction): with
        :math:`P_i = \\int_{\\Gamma_w} \\phi_i\\, p_h \\mathbf n\\, d\\Gamma` (outward
        normal of the fluid domain) and the unreplaced momentum residual
        :math:`\\mathbf R_i`, which includes :math:`P_i`, the force on the wall is
        :math:`P_i - \\mathbf R_i`: pressure :math:`P_i` plus viscous part
        :math:`-\\mathbf R_i`. This is consistent with discrete conservation and
        more accurate than one-sided gradients. The split is exact for the
        tangential (shear) part; the wall-normal part of the viscous force also
        holds the discretization error of the normal momentum balance.

        Parameters
        ----------
        U : warp.array
            Converged state (``vec6d``).

        Returns
        -------
        pressure, viscous : numpy.ndarray
            ``(n_wall_nodes, 3)``: pressure and viscous force on the wall at
            each node of :attr:`wall_nodes` (units :math:`\\rho_\\infty a_\\infty^2 L^2`).
        area : numpy.ndarray
            ``(n_wall_nodes,)``: lumped wall area :math:`\\int \\phi_i\\, d\\Gamma`;
            ``viscous / area[:, None]`` is the nodal shear stress.
        """
        R = self.residual(U, strong=False).numpy()[:, 1:4]
        Un = self.conservative(U)
        p = (GAMMA - 1.0) * (Un[:, 4] - 0.5 * np.sum(Un[:, 1:4] ** 2, axis=1) / Un[:, 0])
        P = np.zeros((self.mesh.n_nodes, 3))
        area = np.zeros(self.mesh.n_nodes)
        ids = [self.mesh.marker_index(m) for m in self.wall_markers]
        for ft, faces in self.mesh.faces.items():
            if len(faces) == 0:
                continue
            f = faces[np.isin(self.mesh.face_markers[ft], ids)]
            if len(f) == 0:
                continue
            ref = reference_face(ft, self.settings.degree)
            X = self.mesh.coords[f]  # (m, nn, 3)
            ds = np.einsum("mai,qa->mqi", X, ref.dN[:, :, 0])
            dt = np.einsum("mai,qa->mqi", X, ref.dN[:, :, 1])
            nvec = np.cross(ds, dt) * ref.weights[None, :, None]  # n dGamma at each point
            ph = np.einsum("qa,ma->mq", ref.N, p[f])
            np.add.at(P, f, np.einsum("qa,mq,mqi->mai", ref.N, ph, nvec))
            np.add.at(area, f, np.einsum("qa,mq->ma", ref.N, np.linalg.norm(nvec, axis=2)))
        w = self.wall_nodes
        return P[w], -R[w], area[w]
