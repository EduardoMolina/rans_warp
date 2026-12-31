"""Unsteady residual on a moving mesh and its derivatives (milestone M15).

With node velocities :math:`\\mathbf w` and :math:`\\dot U` the time derivative of the conservative state *at the moving
nodes*, interpolated with the shape functions, the semi-discrete equations are

.. math::

   R_a = \\int_\\Omega \\Big[ -F_{\\nabla\\phi_a}(U) + (\\mathbf w\\cdot\\nabla\\phi_a)(U - U_a)
      + \\phi_a\\big(\\dot U + (\\nabla\\cdot\\mathbf w)(U - U_a)\\big)
      + (A_{\\nabla\\phi_a} - \\mathbf w\\cdot\\nabla\\phi_a)\\,\\tau_e Z + \\dots \\Big] d\\Omega
      + \\int_\\Gamma \\phi_a\\,(\\hat F - w_n\\hat U + w_n U_a)\\,d\\Gamma, \\qquad
   Z = \\dot U + (A_j - w_j)\\,\\partial_j U - S .

The dots are the shock-capturing, viscous and source terms of the steady residual. The terms with the nodal value :math:`U_a` add up to zero
when the quadrature integrates the divergence theorem for :math:`\\phi_a\\mathbf w` exactly. Written this way
a uniform flow stays uniform for any motion of any mesh (the geometric conservation law), without a
condition on the time integration.

The cell coefficients :math:`\\tau_e` and :math:`\\nu_e` are those of the steady scheme for an observer moving with the cell:
the state is taken to the frame of the cell velocity, and :math:`\\tau_e` back
(:func:`moving_coefficients`). A mesh and a flow that move together at constant velocity therefore have the residual of
the steady flow, transformed, to round-off.

At walls the fluid moves with the mesh. Slip walls get the work of the pressure :math:`p\\,w_n`; at no-slip nodes
:math:`\\mathbf u = \\mathbf w` replaces the momentum rows, and the energy row gets the work of the whole wall
reaction :math:`\\mathbf R_m` (the unreplaced momentum rows), :math:`-\\mathbf w\\cdot\\mathbf R_m + \\tfrac12|\\mathbf w|^2 R_\\rho`.

The linearized frequency domain (:mod:`rans_warp.solver.lfd`) needs two derivatives of this residual about a steady state on a mesh at
rest: the mass matrix :math:`\\partial R/\\partial\\dot X` (:func:`mass_matrix`, assembled) and the product
:math:`(\\partial R/\\partial\\mathbf w)\\,\\hat{\\mathbf w}` (:func:`residual_velocity_product`, central differences). The other two,
in the state and in the node positions, are those of the steady residual.
"""

from __future__ import annotations

from contextlib import nullcontext

import numpy as np
import warp as wp
import warp.sparse as wps

from rans_warp.discretization.distributed import DistributedDiscretization
from rans_warp.discretization.euler import (
    CellCoefficients, EulerDiscretization, ShockParams, _center_diffusivities, _enthalpy_grad, _grad_n,
    _gradient_matrix, _interp_scalar, _interp_state, _mat83d, _node_gradients, _outlet_state, _sa_stiffness,
    _shock_viscosity, _state_gradient, _strong_residual, _tau_matrix, _wave_sums,
)
from rans_warp.discretization.navier_stokes import _strong_bc_residual_kernel
from rans_warp.linalg.distributed import DistributedMatrix, DistributedVector
from rans_warp.mesh.geometry import cell_jacobian, device_face_reference, device_reference, face_area_vector
from rans_warp.physics.inviscid import abs_jacobian_apply, flux_jacobian, pressure
from rans_warp.physics.variables import state_conservative, state_jacobian
from rans_warp.physics.viscous import ViscousParams
from rans_warp.types import mat66d, vec6d

__all__ = ["mass_matrix", "moving_coefficients", "residual_velocity_product", "unsteady_residual"]

wp.set_module_options({"enable_backward": False})


# ----------------------------------------------------------------------------
# Change of frame
# ----------------------------------------------------------------------------
@wp.func
def _to_frame(U: vec6d, w: wp.vec3d) -> vec6d:
    """Conservative state seen by an observer moving at velocity ``w`` (linear in ``U``)."""
    m = wp.vec3d(U[1], U[2], U[3])
    return vec6d(U[0], U[1] - w[0] * U[0], U[2] - w[1] * U[0], U[3] - w[2] * U[0],
                 U[4] - wp.dot(w, m) + wp.float64(0.5) * wp.dot(w, w) * U[0], U[5])


@wp.func
def _frame_matrix(w: wp.vec3d) -> mat66d:
    """Matrix of :func:`_to_frame`."""
    T = wp.identity(n=6, dtype=wp.float64)
    for i in range(3):
        T[1 + i, 0] = -w[i]
        T[4, 1 + i] = -w[i]
    T[4, 0] = wp.float64(0.5) * wp.dot(w, w)
    return T


@wp.func
def _interp_vector(v: wp.array(dtype=wp.vec3d), conn: wp.array2d(dtype=wp.int32), e: int, N: wp.array2d(dtype=wp.float64),
                   q: int) -> wp.vec3d:
    s = wp.vec3d()
    for a in range(conn.shape[1]):
        s += N[q, a] * v[conn[e, a]]
    return s


@wp.func
def _divergence(v: wp.array(dtype=wp.vec3d), conn: wp.array2d(dtype=wp.int32), e: int, jinv_t: wp.mat33d,
                dN: wp.array3d(dtype=wp.float64), q: int) -> wp.float64:
    s = wp.float64(0.0)
    for a in range(conn.shape[1]):
        s += wp.dot(_grad_n(jinv_t, dN, q, a), v[conn[e, a]])
    return s


# ----------------------------------------------------------------------------
# Residual
# ----------------------------------------------------------------------------
@wp.kernel
def _moving_coefficients_kernel(
    coords: wp.array(dtype=wp.vec3d),
    conn: wp.array2d(dtype=wp.int32),
    Nc: wp.array2d(dtype=wp.float64),
    dNc: wp.array3d(dtype=wp.float64),
    U: wp.array(dtype=vec6d),
    vs: int,
    rate: wp.array(dtype=vec6d),
    vel: wp.array(dtype=wp.vec3d),
    Sc: wp.array(dtype=vec6d),
    eps: wp.float64,
    supg: int,
    sc: ShockParams,
    hs: wp.array(dtype=wp.float64),
    vp: ViscousParams,
    wd: wp.array(dtype=wp.float64),
    tau: wp.array(dtype=mat66d),
    nu: wp.array(dtype=wp.float64),
):
    """Coefficients of the steady scheme (``_coefficients_kernel``) in the frame of the cell velocity."""
    e = wp.tid()
    jinv_t = wp.transpose(wp.inverse(cell_jacobian(coords, conn, e, dNc, 0)))
    w = _interp_vector(vel, conn, e, Nc, 0)
    Xc = _interp_state(U, conn, e, Nc, 0)
    Mc = state_jacobian(Xc, vs)
    Uc = _to_frame(state_conservative(Xc, vs), w)
    gx = _to_frame(Mc * _state_gradient(U, conn, e, jinv_t, dNc, 0, 0), w)
    gy = _to_frame(Mc * _state_gradient(U, conn, e, jinv_t, dNc, 0, 1), w)
    gz = _to_frame(Mc * _state_gradient(U, conn, e, jinv_t, dNc, 0, 2), w)
    s_v = _wave_sums(wp.vec3d(), wp.float64(0.0), jinv_t, dNc)[1]
    if supg != 0:
        diffusivity = _center_diffusivities(Uc, vp)
        d_sa = diffusivity[1] * s_v
        if vp.turb != 0:
            d_sa += _sa_stiffness(Uc, _gradient_matrix(gx, gy, gz), _interp_scalar(wd, conn, e, Nc, 0), vp)
        tau[e] = _frame_matrix(-w) * _tau_matrix(Uc, jinv_t, dNc, eps, diffusivity[0] * s_v, d_sa) * _frame_matrix(w)
    else:
        tau[e] = mat66d()
    h = wp.float64(0.0)
    if sc.method == 1:
        h = hs[e]
    S = _to_frame(Sc[e] - _interp_state(rate, conn, e, Nc, 0), w)
    nu[e] = _shock_viscosity(Uc, gx, gy, gz, S, _node_gradients(jinv_t, dNc), s_v, h, sc)


@wp.kernel
def _moving_source_kernel(
    coords: wp.array(dtype=wp.vec3d),
    conn: wp.array2d(dtype=wp.int32),
    N: wp.array2d(dtype=wp.float64),
    dN: wp.array3d(dtype=wp.float64),
    U: wp.array(dtype=vec6d),
    vs: int,
    rate: wp.array(dtype=vec6d),
    vel: wp.array(dtype=wp.vec3d),
    Sz: wp.array2d(dtype=vec6d),
    out: wp.array2d(dtype=vec6d),
):
    """Source of the strong residual less the time derivative at a fixed point, :math:`\\dot U - \\mathbf w\\cdot\\nabla U`."""
    e, q = wp.tid()
    jinv_t = wp.transpose(wp.inverse(cell_jacobian(coords, conn, e, dN, q)))
    w = _interp_vector(vel, conn, e, N, q)
    M = state_jacobian(_interp_state(U, conn, e, N, q), vs)
    s = Sz[e, q] - _interp_state(rate, conn, e, N, q)
    for j in range(3):
        s += w[j] * (M * _state_gradient(U, conn, e, jinv_t, dN, q, j))
    out[e, q] = s


@wp.kernel
def _moving_residual_kernel(
    coords: wp.array(dtype=wp.vec3d),
    conn: wp.array2d(dtype=wp.int32),
    weights: wp.array(dtype=wp.float64),
    N: wp.array2d(dtype=wp.float64),
    dN: wp.array3d(dtype=wp.float64),
    U: wp.array(dtype=vec6d),
    vs: int,
    rate: wp.array(dtype=vec6d),
    vel: wp.array(dtype=wp.vec3d),
    S: wp.array2d(dtype=vec6d),
    Sz: wp.array2d(dtype=vec6d),
    tau: wp.array(dtype=mat66d),
    R: wp.array(dtype=vec6d),
):
    """Volume terms that the steady kernels do not have; ``Sz`` is that of ``_moving_source_kernel``."""
    e, a = wp.tid()
    Ua = state_conservative(U[conn[e, a]], vs)
    acc = vec6d()
    for q in range(weights.shape[0]):
        J = cell_jacobian(coords, conn, e, dN, q)
        jinv_t = wp.transpose(wp.inverse(J))
        Xh = _interp_state(U, conn, e, N, q)
        Uh = state_conservative(Xh, vs)
        M = state_jacobian(Xh, vs)
        gx = M * _state_gradient(U, conn, e, jinv_t, dN, q, 0)
        gy = M * _state_gradient(U, conn, e, jinv_t, dN, q, 1)
        gz = M * _state_gradient(U, conn, e, jinv_t, dN, q, 2)
        Z = _strong_residual(Uh, gx, gy, gz, S[e, q] + Sz[e, q])
        wa = wp.dot(_interp_vector(vel, conn, e, N, q), _grad_n(jinv_t, dN, q, a))
        div = _divergence(vel, conn, e, jinv_t, dN, q)
        acc += (weights[q] * wp.determinant(J)) * (
            (wa + N[q, a] * div) * (Uh - Ua) + N[q, a] * _interp_state(rate, conn, e, N, q) - wa * (tau[e] * Z))
    wp.atomic_add(R, conn[e, a], acc)


@wp.func
def _moving_boundary_flux(kind: int, U: vec6d, Ub: vec6d, n: wp.vec3d, w: wp.vec3d) -> vec6d:
    """Boundary flux through a face moving at ``w`` less the flux of the steady scheme."""
    wn = wp.dot(w, n)
    half = wp.float64(0.5)
    zero = wp.float64(0.0)
    if kind == 1 or kind == 4 or kind == 5:  # walls: work of the pressure
        return vec6d(zero, zero, zero, zero, pressure(U) * wn, zero)
    if kind == 0 or kind == 6:  # the upwind part belongs to the waves relative to the face
        dU = Ub - U
        up = _to_frame(abs_jacobian_apply(_to_frame(Ub, w), n, _to_frame(dU, w), zero), -w)
        return -half * wn * (U + Ub) - half * (up - abs_jacobian_apply(Ub, n, dU, zero))
    if kind == 7:
        return -wn * _outlet_state(U, Ub)
    if kind == 2:
        return -wn * Ub
    return -wn * U


@wp.kernel
def _moving_bc_kernel(
    coords: wp.array(dtype=wp.vec3d),
    faces: wp.array2d(dtype=wp.int32),
    markers: wp.array(dtype=wp.int32),
    bc_kind: wp.array(dtype=wp.int32),
    weights: wp.array(dtype=wp.float64),
    N: wp.array2d(dtype=wp.float64),
    dN: wp.array3d(dtype=wp.float64),
    U: wp.array(dtype=vec6d),
    vs: int,
    vel: wp.array(dtype=wp.vec3d),
    Ub: wp.array(dtype=vec6d),
    R: wp.array(dtype=vec6d),
):
    f, a = wp.tid()
    kind = bc_kind[markers[f]]
    Ua = state_conservative(U[faces[f, a]], vs)
    acc = vec6d()
    for q in range(weights.shape[0]):
        n = face_area_vector(coords, faces, f, dN, q)
        w = _interp_vector(vel, faces, f, N, q)
        Uh = state_conservative(_interp_state(U, faces, f, N, q), vs)
        acc += (weights[q] * N[q, a]) * (_moving_boundary_flux(kind, Uh, _interp_state(Ub, faces, f, N, q), n, w)
                                         + wp.dot(w, n) * Ua)
    wp.atomic_add(R, faces[f, a], acc)


@wp.kernel
def _wall_work_kernel(nodes: wp.array(dtype=wp.int32), coef: wp.array(dtype=vec6d), dirichlet: wp.array(dtype=wp.int32),
                      vs: int, vel: wp.array(dtype=wp.vec3d), R: wp.array(dtype=vec6d), out: wp.array(dtype=vec6d)):
    """Work of the wall reaction in the energy row, and the targets of the strong rows of a moving wall.

    Overwritten afterwards where the energy row itself is replaced (isothermal walls).
    """
    k = wp.tid()
    c = coef[k]
    if dirichlet[k] == 0:
        i = nodes[k]
        w = vel[i]
        r = R[i]
        r[4] += -wp.dot(w, wp.vec3d(r[1], r[2], r[3])) + wp.float64(0.5) * wp.dot(w, w) * r[0]
        R[i] = r
        u0 = wp.vec3d(c[1], c[2], c[3])
        u = u0 + w
        for j in range(3):
            c[1 + j] = u[j]
        if vs == 0:  # specific total energy of an isothermal wall
            c[4] += wp.float64(0.5) * (wp.dot(u, u) - wp.dot(u0, u0))
    out[k] = c


def _check_model(disc) -> None:
    if getattr(disc, "turbulent", False) and disc.turbulence.rc:
        raise ValueError("unsteady flow needs a turbulence model without RC: the time derivative of the strain rate in "
                         "the rotation term is not implemented")
    if disc.viscous and disc.settings.wall_energy != "full":
        raise ValueError("unsteady flow needs wall_energy = 'full': the reduced energy equation of adiabatic walls has "
                         "no time derivative")
    if len(getattr(disc, "wall_function_nodes", [])):
        raise ValueError("unsteady flow needs walls without wall functions: the law of the wall is that of a steady flow")


def _strong_points(disc: EulerDiscretization, U: wp.array) -> tuple[dict, dict]:
    """Source of the strong residual at the cell centers and extra part at the quadrature points."""
    extra = disc._strong_source_terms(U)
    if extra is None:
        return disc._source_c, disc._source_zero
    center = {}
    for ct, s in extra[0].items():
        center[ct] = wp.empty_like(s)
        wp.launch(_sum_kernel, dim=len(s), inputs=[s, disc._source_c[ct]], outputs=[center[ct]], device=disc.device)
    return center, extra[1]


@wp.kernel
def _sum_kernel(a: wp.array(dtype=vec6d), b: wp.array(dtype=vec6d), out: wp.array(dtype=vec6d)):
    i = wp.tid()
    out[i] = a[i] + b[i]


def moving_coefficients(disc: EulerDiscretization, U: wp.array, rate: wp.array, velocity: wp.array) -> CellCoefficients:
    """Cell coefficients on a moving mesh, with the time derivative in the strong residual.

    Parameters
    ----------
    disc : EulerDiscretization
        Discretization on one device.
    U : warp.array
        Nodal unknowns (``vec6d``).
    rate : warp.array
        Time derivative of the conservative state at the nodes (``vec6d``).
    velocity : warp.array
        Node velocities (``vec3d``), in units of the free-stream speed of sound.

    Returns
    -------
    CellCoefficients
        :math:`\\tau_e` and :math:`\\nu_e` of the steady scheme in the frame of each cell. The extra source of the strong residual holds
        :math:`-(\\dot U - \\mathbf w\\cdot\\nabla U)`. There is no time-step scale.
    """
    st, dev = disc.settings, disc.device
    center, points = _strong_points(disc, U)
    tau, nu, source = {}, {}, {}
    for ct, conn in disc.dmesh.cells.items():
        ref = device_reference(ct, st.degree, dev)
        tau[ct] = wp.empty(conn.shape[0], dtype=mat66d, device=dev)
        nu[ct] = wp.empty(conn.shape[0], dtype=wp.float64, device=dev)
        source[ct] = wp.empty_like(points[ct])
        wp.launch(_moving_coefficients_kernel, dim=conn.shape[0],
                  inputs=[disc.dmesh.coords, conn, ref.N_center, ref.dN_center, U, disc._vs, rate, velocity, center[ct],
                          wp.float64(st.entropy_fix), int(st.stabilization == "supg"), disc._shock_params(),
                          disc._shock_width(ct), *disc._viscous_coefficient_args()],
                  outputs=[tau[ct], nu[ct]], device=dev)
        wp.launch(_moving_source_kernel, dim=source[ct].shape,
                  inputs=[disc.dmesh.coords, conn, ref.N, ref.dN, U, disc._vs, rate, velocity, points[ct]],
                  outputs=[source[ct]], device=dev)
    return CellCoefficients(tau, nu, {}, source)


def _local_residual(disc: EulerDiscretization, U: wp.array, rate: wp.array, velocity: wp.array, strong: bool) -> wp.array:
    st, dev = disc.settings, disc.device
    coeffs = moving_coefficients(disc, U, rate, velocity)
    R = disc.residual(U, coeffs, **({"strong": False} if disc.viscous else {}))
    for ct, conn in disc.dmesh.cells.items():
        ref = device_reference(ct, st.degree, dev)
        wp.launch(_moving_residual_kernel, dim=conn.shape,
                  inputs=[disc.dmesh.coords, conn, ref.weights, ref.N, ref.dN, U, disc._vs, rate, velocity,
                          disc._source_q[ct], coeffs.strong_source[ct], coeffs.tau[ct]],
                  outputs=[R], device=dev)
    for ft, faces in disc.dmesh.faces.items():
        ref = device_face_reference(ft, st.degree, dev)
        wp.launch(_moving_bc_kernel, dim=faces.shape,
                  inputs=[disc.dmesh.coords, faces, disc.dmesh.face_markers[ft], disc._bc_kind_dev, ref.weights, ref.N,
                          ref.dN, U, disc._vs, velocity, disc.Ub],
                  outputs=[R], device=dev)
    if strong and disc.viscous and len(disc.strong_nodes):
        nodes, rows, coef, dirichlet, vs = disc._strong_dev
        moved = wp.empty_like(coef)
        wp.launch(_wall_work_kernel, dim=len(nodes), inputs=[nodes, coef, dirichlet, vs, velocity, R], outputs=[moved],
                  device=dev)
        wp.launch(_strong_bc_residual_kernel, dim=len(nodes), inputs=[nodes, rows, moved, dirichlet, vs, U, disc.Ub],
                  outputs=[R], device=dev)
    return R


def _pieces(disc, *vectors) -> list[tuple]:
    """``(discretization, global nodes or None, local vectors...)`` of every partition."""
    _check_model(disc)
    if isinstance(disc, DistributedDiscretization):
        return [(d, p.global_nodes, *(None if v is None else v.parts[k] for v in vectors))
                for k, (p, d) in enumerate(zip(disc.pmesh.parts, disc.parts))]
    if not isinstance(disc, EulerDiscretization):
        raise TypeError(f"a flow discretization is needed, got {type(disc).__name__}")
    return [(disc, None, *vectors)]


def unsteady_residual(disc, U, rate=None, velocity: np.ndarray | None = None, coords: np.ndarray | None = None,
                      wall_distance: np.ndarray | None = None, strong: bool = True):
    """Residual of the unsteady equations on a moving mesh.

    Parameters
    ----------
    disc : EulerDiscretization or DistributedDiscretization
        The discretization.
    U : warp.array or DistributedVector
        Nodal unknowns.
    rate : warp.array or DistributedVector, optional
        Time derivative of the *conservative* state at the (moving) nodes (default: zero).
    velocity : numpy.ndarray, optional
        Node velocities ``(n_nodes, 3)`` in global numbering, in units of the free-stream speed of sound (default: at rest).
    coords : numpy.ndarray, optional
        Current node positions ``(n_nodes, 3)`` (default: those of the mesh).
    wall_distance : numpy.ndarray, optional
        Wall distance at these positions (RANS; default: that of the discretization, right for rigid motions).
    strong : bool, optional
        Replace the rows of strong conditions (default). ``False`` keeps the weak-form rows, whose momentum part at no-slip
        nodes is minus the viscous force on the wall.

    Returns
    -------
    warp.array or DistributedVector
        One ``vec6d`` per node. With no rate and no velocity it is the steady residual.

    Raises
    ------
    ValueError
        For the SA rotation correction (RC), whose material derivative of the strain rate has no unsteady part here.
    """
    out = []
    for d, nodes, x, r in _pieces(disc, U, rate):
        def local(a, nodes=nodes):
            return None if a is None else np.asarray(a, dtype=np.float64) if nodes is None else np.asarray(a)[nodes]

        n = d.mesh.n_nodes
        r = wp.zeros(n, dtype=vec6d, device=d.device) if r is None else r
        v = (wp.zeros(n, dtype=wp.vec3d, device=d.device) if velocity is None
             else wp.array(local(velocity), dtype=wp.vec3d, device=d.device))
        moved = coords is not None or wall_distance is not None
        with d.geometry(local(coords), local(wall_distance)) if moved else nullcontext():
            out.append(_local_residual(d, x, r, v, strong))
    return disc.vector(out) if isinstance(disc, DistributedDiscretization) else out[0]


def residual_velocity_product(disc, U, velocity: np.ndarray, strong: bool = True, step: float = 2e-3) -> np.ndarray:
    """Product :math:`(\\partial R/\\partial\\mathbf w)\\,\\hat{\\mathbf w}` at a steady state on a mesh at rest.

    Parameters
    ----------
    disc : EulerDiscretization or DistributedDiscretization
        The discretization.
    U : warp.array or DistributedVector
        Nodal unknowns.
    velocity : numpy.ndarray
        Node velocities :math:`\\hat{\\mathbf w}`, ``(n_nodes, 3)``, of any magnitude.
    strong : bool, optional
        As in :func:`unsteady_residual`.
    step : float, optional
        Largest node velocity of the inner points of the difference formula, in units of the speed of sound.

    Returns
    -------
    numpy.ndarray
        ``(n_nodes, 6)``. Four residual evaluations (fourth-order central differences).
    """
    velocity = np.asarray(velocity, dtype=np.float64)
    size = float(np.linalg.norm(velocity, axis=1).max())
    if size == 0.0:
        return np.zeros((disc.mesh.n_nodes, 6))
    h = step / size
    acc = sum(c * unsteady_residual(disc, U, velocity=s * h * velocity, strong=strong).numpy()
              for s, c in ((1.0, 8.0), (-1.0, -8.0), (2.0, -1.0), (-2.0, 1.0)))
    return acc / (12.0 * h)


# ----------------------------------------------------------------------------
# Mass matrix
# ----------------------------------------------------------------------------
@wp.kernel(enable_backward=True)
def _reverse_code_kernel(U: wp.array(dtype=vec6d), gn: wp.array(dtype=_mat83d), sc: ShockParams,
                         out: wp.array(dtype=wp.float64)):
    """Never launched: makes Warp generate the reverse code :func:`warp.grad` needs (see the linearization module)."""
    x = U[0][0]
    out[0] = _shock_viscosity(U[0], U[1], U[2], U[3], U[4], gn[0], x, x, sc)


@wp.kernel
def _mass_kernel(
    coords: wp.array(dtype=wp.vec3d),
    conn: wp.array2d(dtype=wp.int32),
    weights: wp.array(dtype=wp.float64),
    N: wp.array2d(dtype=wp.float64),
    dN: wp.array3d(dtype=wp.float64),
    Nc: wp.array2d(dtype=wp.float64),
    dNc: wp.array3d(dtype=wp.float64),
    U: wp.array(dtype=vec6d),
    vs: int,
    Sc: wp.array(dtype=vec6d),
    tau: wp.array(dtype=mat66d),
    sc: ShockParams,
    hs: wp.array(dtype=wp.float64),
    blocks: wp.array2d(dtype=wp.int32),
    values: wp.array(dtype=mat66d),
):
    e, a = wp.tid()
    nv = conn.shape[1]
    zero = wp.float64(0.0)
    I = wp.identity(n=6, dtype=wp.float64)
    sensor = sc.coef > zero and sc.method == 0  # the YZbeta viscosity depends on the strong residual
    rn = vec6d()
    for q in range(weights.shape[0]):
        J = cell_jacobian(coords, conn, e, dN, q)
        jinv_t = wp.transpose(wp.inverse(J))
        w = weights[q] * wp.determinant(J)
        Xh = _interp_state(U, conn, e, N, q)
        Uh = state_conservative(Xh, vs)
        ga = _grad_n(jinv_t, dN, q, a)
        B = w * (N[q, a] * I + flux_jacobian(Uh, ga) * tau[e])
        for b in range(nv):
            wp.atomic_add(values, blocks[e, a * nv + b], N[q, b] * B)
        if sensor:
            M = state_jacobian(Xh, vs)
            for j in range(3):
                rn += (w * ga[j]) * (M * _state_gradient(U, conn, e, jinv_t, dN, q, j))
    if sensor:
        jc = wp.transpose(wp.inverse(cell_jacobian(coords, conn, e, dNc, 0)))
        Xc = _interp_state(U, conn, e, Nc, 0)
        Mc = state_jacobian(Xc, vs)
        s_v = _wave_sums(wp.vec3d(), zero, jc, dNc)[1]
        dU, dgx, dgy, dgz, dS, dgn, ds, dh, dsc = wp.grad(_shock_viscosity)(
            state_conservative(Xc, vs), Mc * _state_gradient(U, conn, e, jc, dNc, 0, 0),
            Mc * _state_gradient(U, conn, e, jc, dNc, 0, 1), Mc * _state_gradient(U, conn, e, jc, dNc, 0, 2), Sc[e],
            _node_gradients(jc, dNc), s_v, zero, sc)
        for b in range(nv):
            wp.atomic_add(values, blocks[e, a * nv + b], wp.outer(-Nc[0, b] * rn, dS))


@wp.kernel
def _scale_columns_kernel(columns: wp.array(dtype=wp.int32), D: wp.array(dtype=mat66d), values: wp.array(dtype=mat66d)):
    p = wp.tid()
    values[p] = values[p] * D[columns[p]]


@wp.kernel
def _clear_rows_kernel(nodes: wp.array(dtype=wp.int32), rows: wp.array(dtype=vec6d), offsets: wp.array(dtype=wp.int32),
                       values: wp.array(dtype=mat66d)):
    k = wp.tid()
    i = nodes[k]
    for p in range(offsets[i], offsets[i + 1]):
        B = values[p]
        for r in range(6):
            if rows[k][r] != wp.float64(0.0):
                for c in range(6):
                    B[r, c] = wp.float64(0.0)
        values[p] = B


def mass_matrix(disc, U, strong: bool = True) -> wps.BsrMatrix | DistributedMatrix:
    """Mass matrix :math:`\\partial R/\\partial\\dot X` of the stabilized scheme at a steady state on a mesh at rest.

    .. math::

       M_{ab} = \\int_\\Omega \\big(\\phi_a I + A_{\\nabla\\phi_a}\\tau_e\\big)\\phi_b\\,d\\Omega\\;
       \\frac{\\partial U}{\\partial X}\\Big|_b ,

    the consistent Galerkin and SUPG parts, and for the YZ\\ :math:`\\beta` shock capturing the derivative of its viscosity,
    which contains the strong residual.

    Parameters
    ----------
    disc : EulerDiscretization or DistributedDiscretization
        The discretization.
    U : warp.array or DistributedVector
        Nodal unknowns :math:`X`.
    strong : bool, optional
        Clear the rows of strong conditions, which have no time derivative (default). ``False`` gives the rows of the wall
        reactions.

    Returns
    -------
    warp.sparse.BsrMatrix or DistributedMatrix
        ``mat66d`` block matrix on the pattern of the Jacobian (partitioned: the rows of the owned nodes are exact).
    """
    if isinstance(disc, DistributedDiscretization):
        return DistributedMatrix([mass_matrix(d, x, strong) for d, x in zip(disc.parts, U.parts)], disc.layout)
    _check_model(disc)
    st, dev = disc.settings, disc.device
    coeffs = disc.coefficients(U)
    center, _ = _strong_points(disc, U)
    A = disc.pattern.make_matrix(mat66d)
    A.values.zero_()
    for ct, conn in disc.dmesh.cells.items():
        ref = device_reference(ct, st.degree, dev)
        wp.launch(_mass_kernel, dim=conn.shape,
                  inputs=[disc.dmesh.coords, conn, ref.weights, ref.N, ref.dN, ref.N_center, ref.dN_center, U, disc._vs,
                          center[ct], coeffs.tau[ct], disc._shock_params(), disc._shock_width(ct),
                          disc.pattern.element_blocks[ct]],
                  outputs=[A.values], device=dev)
    D = disc.time_matrix(U)
    if D is not None:
        wp.launch(_scale_columns_kernel, dim=disc.pattern.nnz, inputs=[disc.pattern.columns, D], outputs=[A.values],
                  device=dev)
    if strong and disc.viscous and len(disc.strong_nodes):
        nodes, rows = disc._strong_dev[:2]
        wp.launch(_clear_rows_kernel, dim=len(nodes), inputs=[nodes, rows, disc.pattern.offsets], outputs=[A.values],
                  device=dev)
    return A
