"""SUPG discretization of the RANS equations with the SA-neg model (milestone M6).

The Navier-Stokes discretization of
:mod:`rans_warp.discretization.navier_stokes` with the sixth equation
active:

* the convective flux :math:`\\rho\\mathbf u\\tilde\\nu` is part of the Euler flux
  (and of its SUPG and far-field terms);
* the viscous flux carries the eddy viscosity and the SA diffusion flux
  (:func:`rans_warp.physics.viscous.viscous_flux` with ``turb = 1``);
* the Galerkin source term :math:`-\\int \\phi_i S(U_h, \\nabla U_h, d_h)\\, d\\Omega`
  of :func:`rans_warp.physics.sa_neg.sa_source`, linearized exactly, with the
  nodal wall distance interpolated to the quadrature points;
* the SUPG strong residual includes :math:`-S`, evaluated with the state and
  frozen in the Jacobian like the reconstructed viscous-flux divergence;
* :math:`\\tau_e` gets the SA diffusivity and the source stiffness
  :math:`|\\partial S/\\partial(\\rho\\tilde\\nu)|` in its last diagonal entry;
* no-slip walls impose :math:`\\rho\\tilde\\nu = 0` strongly; the free stream
  has :math:`\\chi_\\infty = \\tilde\\nu_\\infty/\\nu_\\infty`
  (:attr:`rans_warp.physics.sa_neg.SAModel.chi_inf`).

Corrections (:class:`~rans_warp.physics.sa_neg.SAModel`): QCR2000 lives in the
viscous flux, so its Galerkin term, Jacobian, reconstructed strong residual
and wall forces follow. The RC rotation function needs
:math:`DS_{ij}/Dt = u_k\\partial_k S_{ij}`, a second derivative of the
velocity, which is zero inside linear elements. The velocity Hessian is
recovered at each node by a weighted least-squares fit of a quadratic to the
nodal velocities of its neighbors (two rings of neighbors at boundary nodes
and where one ring has fewer than 18 nodes), and interpolated to the
quadrature points; this is consistent (first-order accurate) on any mesh,
unlike differentiating a recovered gradient. Like :math:`\\tau_e` the Hessian
is evaluated with the coefficients of a Newton step
(:attr:`CellCoefficients.rc_hessian
<rans_warp.discretization.euler.CellCoefficients.rc_hessian>`) and held fixed
in the Jacobian; the rest of :math:`f_{r1}` is linearized exactly.
:math:`\\tau_e` uses :math:`f_{r1}` without the :math:`\\tilde r` term.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace

import numpy as np
import warp as wp

from rans_warp.discretization.element_matrix import mat34d
from rans_warp.discretization.euler import (
    BCKind, CellCoefficients, EulerSettings, _grad_n, _gradient, _interp_scalar,
    _interp_state, _supg_flux, _supg_flux_dgradient, _supg_flux_dstate, _unit, mat86d,
)
from rans_warp.discretization.navier_stokes import NavierStokesDiscretization, _energy_flux, _test_flux
from rans_warp.mesh.geometry import cell_jacobian, device_reference
from rans_warp.mesh.mesh import UnstructuredMesh
from rans_warp.mesh.wall_distance import wall_distance as compute_wall_distance
from rans_warp.physics.gas import FreeStream, use_gamma
from rans_warp.physics.inviscid import GAMMA1, flux_divergence, flux_tensor_tangent
from rans_warp.physics.sa_neg import SAModel, sa_eddy_viscosity, sa_source, sa_source_partials
from rans_warp.physics.variables import (
    cons_from_prim, prim_from_cons, prim_second, prim_tangent, state_conservative, state_gradient, state_tangent,
)
from rans_warp.physics.viscous import (
    ViscousGas, ViscousParams, viscosity, viscosity_dT, viscous_flux, viscous_flux_dgradient, viscous_flux_dstate,
    viscous_point,
)
from rans_warp.types import mat36d, mat66d, vec6d

__all__ = ["RANSDiscretization"]

_D_FLOOR = 1.0e-30  # wall-distance floor (interior quadrature points never reach it)


_vec9d = wp.types.vector(length=9, dtype=wp.float64)
_mat99d = wp.types.matrix(shape=(9, 9), dtype=wp.float64)
_mat39d = wp.types.matrix(shape=(3, 9), dtype=wp.float64)
_MIN_RING = 18  # neighbors below which the Hessian fit takes two rings


@wp.func
def _velocity(X: vec6d, vs: int) -> wp.vec3d:
    U = state_conservative(X, vs)
    return wp.vec3d(U[1], U[2], U[3]) / U[0]


@wp.func
def _quadratic_basis(d: wp.vec3d) -> _vec9d:
    """Monomials of the fit: :math:`d_x, d_y, d_z, d_x^2/2, d_y^2/2, d_z^2/2, d_xd_y, d_xd_z, d_yd_z`."""
    h = wp.float64(0.5)
    return _vec9d(d[0], d[1], d[2], h * d[0] * d[0], h * d[1] * d[1], h * d[2] * d[2], d[0] * d[1], d[0] * d[2],
                  d[1] * d[2])


@wp.func
def _neighbor_distance(coords: wp.array(dtype=wp.vec3d), offsets: wp.array(dtype=wp.int32),
                       columns: wp.array(dtype=wp.int32), i: int) -> wp.float64:
    """Sum of the distances from node ``i`` to its neighbors."""
    s = wp.float64(0.0)
    for blk in range(offsets[i], offsets[i + 1]):
        if columns[blk] != i:
            s += wp.length(coords[columns[blk]] - coords[i])
    return s


@wp.func
def _fit_matrix_term(d: wp.vec3d) -> _mat99d:
    p = _quadratic_basis(d)
    return (wp.float64(1.0) / wp.dot(d, d)) * wp.outer(p, p)


@wp.func
def _fit_rhs_term(d: wp.vec3d, du: wp.vec3d) -> _mat39d:
    return (wp.float64(1.0) / wp.dot(d, d)) * wp.outer(du, _quadratic_basis(d))


@wp.func
def _fit_matrix(coords: wp.array(dtype=wp.vec3d), offsets: wp.array(dtype=wp.int32), columns: wp.array(dtype=wp.int32),
                i: int, h: wp.float64, two_rings: int) -> _mat99d:
    """Normal matrix of the quadratic fit around node ``i``."""
    A = _mat99d()
    for blk in range(offsets[i], offsets[i + 1]):
        j = columns[blk]
        if j != i:
            A += _fit_matrix_term((coords[j] - coords[i]) / h)
            if two_rings != 0:
                for blk2 in range(offsets[j], offsets[j + 1]):
                    m = columns[blk2]
                    if m != i and m != j:
                        A += _fit_matrix_term((coords[m] - coords[i]) / h)
    return A


@wp.func
def _fit_rhs(coords: wp.array(dtype=wp.vec3d), U: wp.array(dtype=vec6d), vs: int, offsets: wp.array(dtype=wp.int32),
             columns: wp.array(dtype=wp.int32), i: int, h: wp.float64, two_rings: int) -> _mat39d:
    """Right-hand sides of the quadratic fit around node ``i`` (one row per velocity component)."""
    ui = _velocity(U[i], vs)
    B = _mat39d()
    for blk in range(offsets[i], offsets[i + 1]):
        j = columns[blk]
        if j != i:
            B += _fit_rhs_term((coords[j] - coords[i]) / h, _velocity(U[j], vs) - ui)
            if two_rings != 0:
                for blk2 in range(offsets[j], offsets[j + 1]):
                    m = columns[blk2]
                    if m != i and m != j:
                        B += _fit_rhs_term((coords[m] - coords[i]) / h, _velocity(U[m], vs) - ui)
    return B


@wp.func
def _solve_rows(A: _mat99d, B: _mat39d) -> _mat39d:
    """:math:`B A^{-1}` for a symmetric positive definite ``A`` (Cholesky); zero if ``A`` is singular."""
    # factorization A = L L^T
    L = _mat99d()
    ok = int(1)
    for c in range(9):
        s = A[c, c]
        for k in range(c):
            s -= L[c, k] * L[c, k]
        if s <= wp.float64(1.0e-12) * A[c, c] or s <= wp.float64(0.0):
            ok = 0
        else:
            L[c, c] = wp.sqrt(s)
            for r in range(c + 1, 9):
                t = A[r, c]
                for k in range(c):
                    t -= L[r, k] * L[c, k]
                L[r, c] = t / L[c, c]
    Z = _mat39d()
    if ok != 0:
        for comp in range(3):
            y = _vec9d()
            for r in range(9):
                t = B[comp, r]
                for k in range(r):
                    t -= L[r, k] * y[k]
                y[r] = t / L[r, r]
            for rr in range(9):
                r = 8 - rr
                t = y[r]
                for k in range(r + 1, 9):
                    t -= L[k, r] * Z[comp, k]
                Z[comp, r] = t / L[r, r]
    return Z


@wp.func_grad(_solve_rows)
def _solve_rows_adjoint(A: _mat99d, B: _mat39d, adj_ret: _mat39d):
    """For :math:`Z = B A^{-1}`: :math:`\\bar B = \\bar Z A^{-1}`, :math:`\\bar A = -Z^T \\bar B` (one more solve)."""
    S = _solve_rows(A, adj_ret)
    wp.adjoint[B] += S
    wp.adjoint[A] += -(wp.transpose(_solve_rows(A, B)) * S)


@wp.kernel
def _hessian_fit_kernel(
    coords: wp.array(dtype=wp.vec3d),
    U: wp.array(dtype=vec6d),
    vs: int,
    boundary: wp.array(dtype=wp.int32),
    offsets: wp.array(dtype=wp.int32),
    columns: wp.array(dtype=wp.int32),
    H: wp.array(dtype=mat36d),
):
    """Velocity Hessian at a node by a weighted least-squares quadratic fit to its neighbors.

    ``H[i][c, m]`` holds :math:`\\partial^2 u_c` for :math:`m` = xx, yy, zz, xy, xz, yz.
    The fit uses :math:`u_m - u_i` at the neighbors (one ring; two at
    boundary nodes and small rings), offsets scaled by the mean neighbor
    distance and weights :math:`1/|d|^2`; a singular fit gives zero.
    """
    i = wp.tid()
    cnt = offsets[i + 1] - offsets[i] - 1  # neighbors (the row also holds the node itself)
    if cnt == 0:
        H[i] = mat36d()
        return
    h = _neighbor_distance(coords, offsets, columns, i) / wp.float64(cnt)
    two_rings = int(0)
    if boundary[i] != 0 or cnt < _MIN_RING:
        two_rings = 1
    # sums in functions: the factorization below needs their values in reverse mode (developer guide)
    A = _fit_matrix(coords, offsets, columns, i, h, two_rings)
    B = _fit_rhs(coords, U, vs, offsets, columns, i, h, two_rings)
    Z = _solve_rows(A, B)
    out = mat36d()
    for comp in range(3):
        for m in range(6):
            out[comp, m] = Z[comp, 3 + m] / (h * h)
    H[i] = out


@wp.func
def _interp_hessian(Hp: wp.array(dtype=mat36d), conn: wp.array2d(dtype=wp.int32), e: int,
                    N: wp.array2d(dtype=wp.float64), q: int) -> mat36d:
    s = mat36d()
    for b in range(conn.shape[1]):
        s += N[q, b] * Hp[conn[e, b]]
    return s


@wp.func
def _hidx(a: int, b: int) -> int:
    if a == b:
        return a
    return a + b + 2  # xy -> 3, xz -> 4, yz -> 5


@wp.func
def _strain_gradient(Hq: mat36d, k: int) -> wp.mat33d:
    """:math:`\\partial_k S_{ij} = (\\partial_k\\partial_j u_i + \\partial_k\\partial_i u_j)/2` from the Hessian ``Hq``."""
    out = wp.mat33d()
    for i in range(3):
        for j in range(3):
            out[i, j] = wp.float64(0.5) * (Hq[i, _hidx(k, j)] + Hq[j, _hidx(k, i)])
    return out


@wp.func
def _temperature_tangent(U: vec6d, dU: vec6d) -> wp.vec2d:
    """Temperature :math:`T = \\gamma p/\\rho` and its derivative along :math:`\\delta U`."""
    rho = U[0]
    ri = wp.float64(1.0) / rho
    u = ri * wp.vec3d(U[1], U[2], U[3])
    uu = wp.dot(u, u)
    p = GAMMA1 * (U[4] - wp.float64(0.5) * rho * uu)
    dp = GAMMA1 * (dU[4] - wp.dot(u, wp.vec3d(dU[1], dU[2], dU[3])) + wp.float64(0.5) * uu * dU[0])
    gam = GAMMA1 + wp.float64(1.0)
    T = gam * p * ri
    return wp.vec2d(T, ri * (gam * dp - T * dU[0]))


@wp.func
def _sa_source_at(U: vec6d, G: mat36d, conn: wp.array2d(dtype=wp.int32), e: int, N: wp.array2d(dtype=wp.float64), q: int,
                  wd: wp.array(dtype=wp.float64), vp: ViscousParams, Hp: wp.array(dtype=mat36d)) -> wp.float64:
    """SA source at a point of a cell with state ``U`` and gradient ``G`` (``Hp``: nodal Hessians, read with RC only)."""
    d = wp.max(_interp_scalar(wd, conn, e, N, q), wp.float64(_D_FLOOR))
    mu = viscosity(_temperature_tangent(U, vec6d())[0], vp.law, vp.S)
    gSx = wp.mat33d()
    gSy = wp.mat33d()
    gSz = wp.mat33d()
    if vp.rc != 0:
        Hq = _interp_hessian(Hp, conn, e, N, q)
        gSx = _strain_gradient(Hq, 0)
        gSy = _strain_gradient(Hq, 1)
        gSz = _strain_gradient(Hq, 2)
    return sa_source(U, G, d, mu, vp.c_mu, vp.ft2, vp.rc, gSx, gSy, gSz)


@wp.kernel
def _rans_residual_kernel(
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
    vp: ViscousParams,
    diffusive: wp.array(dtype=wp.int32),
    wd: wp.array(dtype=wp.float64),
    Hp: wp.array(dtype=mat36d),
    strong_sa: int,
    R: wp.array(dtype=vec6d),
):
    """All volume integrals of one cell: inviscid, viscous and SA source (see ``_residual_kernel`` of the Euler equations).

    ``strong_sa = 1``: ``Sz`` lacks the SA source, which this kernel then adds to the strong residual.
    """
    e = wp.tid()
    nv = conn.shape[1]
    acc = mat86d()
    for q in range(weights.shape[0]):
        J = cell_jacobian(coords, conn, e, dN, q)
        jinv_t = wp.transpose(wp.inverse(J))
        w = weights[q] * wp.determinant(J)
        Xh = _interp_state(U, conn, e, N, q)
        Uh = state_conservative(Xh, vs)
        G = state_gradient(Xh, _gradient(U, conn, e, jinv_t, dN, q), vs)
        sa = vec6d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0), wp.float64(0.0), wp.float64(0.0),
                   _sa_source_at(Uh, G, conn, e, N, q, wd, vp, Hp))
        Fv = viscous_flux(Uh, G, vp)
        P = w * (_supg_flux(Uh, G, S[e, q] + Sz[e, q] + wp.float64(strong_sa) * sa, tau[e], nu[e], sc_h) + Fv)
        Fe = w * _energy_flux(Fv)
        for a in range(8):
            if a < nv:
                acc[a] += (_test_flux(_grad_n(jinv_t, dN, q, a), P, Fe, diffusive, conn[e, a])
                           - (w * N[q, a]) * (S[e, q] + sa))
    for a in range(8):
        if a < nv:
            wp.atomic_add(R, conn[e, a], acc[a])


@wp.kernel(enable_backward=False)
def _rans_linearization_kernel(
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
    vp: ViscousParams,
    diffusive: wp.array(dtype=wp.int32),
    wd: wp.array(dtype=wp.float64),
    Hp: wp.array(dtype=mat36d),
    first: int,
    grad: wp.array3d(dtype=wp.vec3d),
    flux: wp.array4d(dtype=mat36d),
    source: wp.array3d(dtype=wp.vec4d),
    energy: wp.array3d(dtype=mat34d),
):
    """Derivatives of the flux and of the SA source at one quadrature point by the unknowns and their gradients.

    See :mod:`rans_warp.discretization.element_matrix`.
    """
    i, q = wp.tid()
    e = first + i
    J = cell_jacobian(coords, conn, e, dN, q)
    Ji = wp.transpose(wp.inverse(J))
    w = weights[q] * wp.determinant(J)
    Uh = _interp_state(U, conn, e, N, q)
    G = _gradient(U, conn, e, Ji, dN, q)
    Q = Uh  # primitive state and gradient
    GQ = G
    if vs == 1:
        Uh = cons_from_prim(Q)
        G = state_gradient(Q, GQ, 1)
    else:
        Q = prim_from_cons(Uh)
        GQ = wp.matrix_from_rows(prim_tangent(Uh, G[0]), prim_tangent(Uh, G[1]), prim_tangent(Uh, G[2]))
    tau_w = w * tau[e]  # the derivatives are linear in these: the weight costs nothing per direction
    nu_w = w * nu[e]
    vw = vp
    vw.c_mu = w * vp.c_mu
    vw.c_q = w * vp.c_q
    vw.c_qt = w * vp.c_qt
    pt = viscous_point(Q, GQ, Uh[5], vw)
    tZ = tau_w * (flux_divergence(Uh, G) - S[e, q] - Sz[e, q])
    for a in range(conn.shape[1]):
        grad[i, q, a] = _grad_n(Ji, dN, q, a)
    d = wp.max(_interp_scalar(wd, conn, e, N, q), wp.float64(_D_FLOOR))
    dmu_dT = viscosity_dT(Q[4], vp.law, vp.S)
    gSx = wp.mat33d()
    gSy = wp.mat33d()
    gSz = wp.mat33d()
    if vp.rc != 0:
        Hq = _interp_hessian(Hp, conn, e, N, q)
        gSx = _strain_gradient(Hq, 0)
        gSy = _strain_gradient(Hq, 1)
        gSz = _strain_gradient(Hq, 2)
    sa = sa_source_partials(Uh, G, d, viscosity(Q[4], vp.law, vp.S), vp.c_mu, vp.ft2, vp.rc, gSx, gSy, gSz)
    # the density gradient changes with the primitive state: -(drho grad T + dT grad rho) / T
    r1 = wp.dot(sa.grho, wp.vec3d(GQ[0, 4], GQ[1, 4], GQ[2, 4])) / Q[4]
    r2 = wp.dot(sa.grho, wp.vec3d(G[0, 0], G[1, 0], G[2, 0])) / Q[4]
    for c in range(flux.shape[2]):  # see _linearization_kernel
        v = _unit(c)  # change of the primitive state and of one primitive gradient
        m = v  # change of the conservative state
        if vs == 1:
            m = state_tangent(Q, v, 1)
        else:
            v = prim_tangent(Uh, m)
        Am = flux_tensor_tangent(Uh, m)
        E = mat34d()  # viscous part of the energy flux
        dF0 = viscous_flux_dstate(pt, v, m[5])
        for k in range(3):
            if vs != 1:  # the primitive gradient changes with the state
                dF0 += viscous_flux_dgradient(pt, prim_second(Uh, G[k], m), k, vp.qcr)
            dFv = viscous_flux_dgradient(pt, v, k, vp.qcr)
            flux[i, q, c, 1 + k] = _supg_flux_dgradient(Uh, Am, tau_w, nu_w, sc_h, m, k) + dFv
            for j in range(3):
                E[j, 1 + k] = dFv[j, 4]
        flux[i, q, c, 0] = _supg_flux_dstate(Uh, G, Q, GQ, tau_w, tZ, nu_w, w, sc_h, vs, v, m) + dF0
        for j in range(3):
            E[j, 0] = dF0[j, 4]
        if energy.shape[0] > 0:
            energy[i, q, c] = E
        dv = wp.vec3d(v[1], v[2], v[3])
        ds = sa.rho * m[0] + sa.nut * v[5] + sa.mu * dmu_dT * v[4] + wp.dot(sa.u, dv)
        dsk = sa.Gu * dv + v[5] * sa.gnu + m[0] * sa.grho  # by the gradient in the three directions
        if vs == 1:
            ds -= m[0] * r1 + v[4] * r2
        else:
            for k in range(3):
                dg = prim_second(Uh, G[k], m)
                ds += sa.Gu[k, 0] * dg[1] + sa.Gu[k, 1] * dg[2] + sa.Gu[k, 2] * dg[3] + sa.gnu[k] * dg[5]
        source[i, q, c] = w * wp.vec4d(ds, dsk[0], dsk[1], dsk[2])


@wp.kernel
def _sa_strong_source_kernel(
    coords: wp.array(dtype=wp.vec3d),
    conn: wp.array2d(dtype=wp.int32),
    N: wp.array2d(dtype=wp.float64),
    dN: wp.array3d(dtype=wp.float64),
    Nc: wp.array2d(dtype=wp.float64),
    dNc: wp.array3d(dtype=wp.float64),
    U: wp.array(dtype=vec6d),
    vs: int,
    wd: wp.array(dtype=wp.float64),
    vp: ViscousParams,
    Hp: wp.array(dtype=mat36d),
    nq: int,
    center: int,
    Sq: wp.array2d(dtype=vec6d),
    Sc: wp.array(dtype=vec6d),
):
    """Add the SA source to the strong-residual source at the first ``nq`` quadrature points and, on request, the center."""
    e = wp.tid()
    for q in range(nq):
        jinv_t = wp.transpose(wp.inverse(cell_jacobian(coords, conn, e, dN, q)))
        Xh = _interp_state(U, conn, e, N, q)
        G = state_gradient(Xh, _gradient(U, conn, e, jinv_t, dN, q), vs)
        s = Sq[e, q]
        s[5] += _sa_source_at(state_conservative(Xh, vs), G, conn, e, N, q, wd, vp, Hp)
        Sq[e, q] = s
    if center == 0:
        return
    jinv_t = wp.transpose(wp.inverse(cell_jacobian(coords, conn, e, dNc, 0)))
    Xh = _interp_state(U, conn, e, Nc, 0)
    G = state_gradient(Xh, _gradient(U, conn, e, jinv_t, dNc, 0), vs)
    s = Sc[e]
    s[5] += _sa_source_at(state_conservative(Xh, vs), G, conn, e, Nc, 0, wd, vp, Hp)
    Sc[e] = s


@wp.kernel
def _eddy_viscosity_kernel(U: wp.array(dtype=vec6d), vs: int, vp: ViscousParams, out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    Ui = state_conservative(U[i], vs)
    mu = viscosity(_temperature_tangent(Ui, vec6d())[0], vp.law, vp.S)
    out[i] = sa_eddy_viscosity(Ui[5], mu)


class RANSDiscretization(NavierStokesDiscretization):
    """Residual and Jacobian of the SUPG RANS discretization with the SA-neg model.

    Parameters
    ----------
    mesh : UnstructuredMesh
        Mesh with outward-oriented, marked boundary faces.
    freestream : FreeStream
        Free-stream conditions (its ``nut`` is replaced by ``turbulence.chi_inf``).
    gas : ViscousGas
        Reynolds number and transport properties.
    turbulence : SAModel, optional
        Model options (default: standard SA-neg, :math:`\\chi_\\infty = 3`, :math:`Pr_t = 0.9`).
    bcs : mapping of str to BCKind or str, optional
        Boundary condition of each marker (see
        :class:`~rans_warp.discretization.navier_stokes.NavierStokesDiscretization`).
    settings : EulerSettings, optional
        Numerical settings.
    wall_temperature : float or mapping of str to float, optional
        Temperature of isothermal walls.
    wall_velocity : mapping of str to sequence of float, optional
        Velocity of moving walls.
    viscous_strong_residual : bool, optional
        Include the reconstructed viscous-flux divergence in the SUPG strong residual (default:
        :attr:`EulerSettings.viscous_strong_residual`, on).
    wall_distance : numpy.ndarray, optional
        Precomputed nodal wall distance (default: computed from the no-slip markers).
    device : warp.context.Device or str, optional
        Device.

    Attributes
    ----------
    turbulence : SAModel
        Model options.
    wall_distance : numpy.ndarray
        Nodal distance to the nearest no-slip wall (``inf`` without walls).
    """

    turbulent = True
    # False while the coefficients of a residual at the same state are evaluated (see _strong_source_terms)
    _sa_points: bool = True
    _volume_residual_kernel = _rans_residual_kernel
    _volume_linearization_kernel = _rans_linearization_kernel

    def __init__(
        self,
        mesh: UnstructuredMesh,
        freestream: FreeStream,
        gas: ViscousGas,
        turbulence: SAModel | None = None,
        bcs: Mapping[str, BCKind | str] | None = None,
        settings: EulerSettings | None = None,
        wall_temperature: float | Mapping[str, float] = 1.0,
        wall_velocity: Mapping[str, Sequence[float]] | None = None,
        viscous_strong_residual: bool | None = None,
        wall_distance: np.ndarray | None = None,
        device=None,
    ):
        self.turbulence = turbulence or SAModel()
        # rho nut = chi mu at the free-stream temperature, where mu = rho = 1
        freestream = replace(freestream, nut=self.turbulence.chi_inf)
        super().__init__(mesh, freestream, gas, bcs, settings, wall_temperature, wall_velocity,
                         viscous_strong_residual, device)
        if wall_distance is None:
            walls = [m for m in self.wall_markers if mesh.marker_face_counts().get(m, 0)]
            wall_distance = compute_wall_distance(mesh, walls, self.device) if walls else \
                np.full(mesh.n_nodes, np.inf)
        self.wall_distance = np.asarray(wall_distance, dtype=np.float64)
        if self.wall_distance.shape != (mesh.n_nodes,):
            raise ValueError("wall_distance needs one value per node")
        self._set_wall_distance(self.wall_distance)
        self._no_hessian = wp.zeros(1, dtype=mat36d, device=self.device)

    def _set_wall_distance(self, d: np.ndarray) -> None:
        self._wd_dev = wp.array(np.minimum(d, 1.0e300), dtype=wp.float64, device=self.device,
                                requires_grad=self._record_gradients)

    def _geometry_state(self) -> dict:
        return {**super()._geometry_state(), "_wd_dev": self._wd_dev}

    def _update_geometry(self, wall_distance: np.ndarray | None) -> wp.array | None:
        super()._update_geometry(wall_distance)
        self._set_wall_distance(self.wall_distance if wall_distance is None else np.asarray(wall_distance, np.float64))
        return self._wd_dev

    def velocity_hessian(self, U: wp.array) -> wp.array:
        """Recovered nodal velocity Hessian (quadratic least-squares fit, see the module description).

        Parameters
        ----------
        U : warp.array
            Nodal state (``vec6d``).

        Returns
        -------
        warp.array
            ``mat36d`` per node: row :math:`c` holds :math:`\\partial^2 u_c` for xx, yy, zz, xy, xz, yz.
        """
        H = wp.empty(self.mesh.n_nodes, dtype=mat36d, device=self.device, requires_grad=self._record_gradients)
        wp.launch(_hessian_fit_kernel, dim=self.mesh.n_nodes,
                  inputs=[self.dmesh.coords, U, self._vs, self._boundary_flag, self.pattern.offsets,
                          self.pattern.columns],
                  outputs=[H], device=self.device)
        return H

    def _rc_hessian(self, U: wp.array, coeffs: CellCoefficients | None = None) -> wp.array:
        """Velocity Hessian of the RC term: the frozen one of ``coeffs``, or that of ``U``; a dummy without RC."""
        if not self.turbulence.rc:
            return self._no_hessian
        if coeffs is not None and coeffs.rc_hessian is not None:
            return coeffs.rc_hessian
        return self.velocity_hessian(U)

    def coefficients(self, U: wp.array) -> CellCoefficients:
        """Frozen coefficients of :meth:`~rans_warp.discretization.euler.EulerDiscretization.coefficients`.

        With RC they also hold the recovered velocity Hessian.
        """
        c = super().coefficients(U)
        c.sa_in_source = self._sa_points
        if self.turbulence.rc:
            c.rc_hessian = self.velocity_hessian(U)
        return c

    def _coefficients_for_residual(self, U: wp.array) -> CellCoefficients:
        self._sa_points = False
        try:
            return self.coefficients(U)
        finally:
            self._sa_points = True

    def _wall_distance_dev(self) -> wp.array:
        return self._wd_dev

    def _strong_source_terms(self, U: wp.array):
        """Reconstructed viscous-flux divergence plus the SA source (strong residual of the SUPG term).

        The SA source at the cell centers is evaluated only for the shock sensor that reads it, and the one at the
        quadrature points is left out while the coefficients of a residual at the same state are computed.
        """
        base = super()._strong_source_terms(U)
        sensor = self.settings.shock_capturing and self.settings.sc_method == "yzbeta"
        if not (self._sa_points or sensor):
            return base
        dev = self.device
        if base is None:
            center, points = {}, {}
            for ct, conn in self.dmesh.cells.items():
                ref = device_reference(ct, self.settings.degree, dev)
                points[ct] = wp.zeros((conn.shape[0], ref.weights.shape[0]), dtype=vec6d, device=dev,
                                      requires_grad=self._record_gradients)
                center[ct] = wp.zeros(conn.shape[0], dtype=vec6d, device=dev, requires_grad=self._record_gradients)
        else:
            center, points = base
        Hp = self._rc_hessian(U)
        for ct, conn in self.dmesh.cells.items():
            ref = device_reference(ct, self.settings.degree, dev)
            wp.launch(_sa_strong_source_kernel, dim=conn.shape[0],
                      inputs=[self.dmesh.coords, conn, ref.N, ref.dN, ref.N_center, ref.dN_center, U, self._vs, self._wd_dev,
                              self.viscous_params, Hp, points[ct].shape[1] if self._sa_points else 0, int(sensor)],
                      outputs=[points[ct], center[ct]], device=dev)
        return center, points

    def _physics_args(self, U: wp.array, coeffs: CellCoefficients) -> list:
        """Further arguments of the volume kernels: those of the laminar equations, wall distance and RC Hessian.

        The Jacobian of the SA source is exact, except that with RC :math:`\\partial_k S_{ij}` is held fixed.
        """
        return [*super()._physics_args(U, coeffs), self._wd_dev, self._rc_hessian(U, coeffs)]

    def _residual_args(self, coeffs: CellCoefficients) -> list:
        return [int(not coeffs.sa_in_source)]

    def eddy_viscosity(self, U: wp.array) -> np.ndarray:
        """Nodal eddy viscosity :math:`\\mu_t/\\mu_\\infty`.

        Parameters
        ----------
        U : warp.array
            Nodal state (``vec6d``).

        Returns
        -------
        numpy.ndarray
            ``float64`` per node.
        """
        use_gamma(self.freestream.gamma)
        out = wp.empty(self.mesh.n_nodes, dtype=wp.float64, device=self.device)
        wp.launch(_eddy_viscosity_kernel, dim=self.mesh.n_nodes, inputs=[U, self._vs, self.viscous_params], outputs=[out],
                  device=self.device)
        return out.numpy()
