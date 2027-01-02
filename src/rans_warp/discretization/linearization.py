"""Exact transposed linearization of the discrete residual (milestone M11).

The Jacobian assembled for Newton's method freezes the cell coefficients
(:math:`\\tau_e`, :math:`\\nu_e`, the strong-residual sources and the SA-RC
Hessian, :class:`~rans_warp.discretization.euler.CellCoefficients`). Adjoint
gradients need the derivative of the residual that is actually driven to zero,

.. math::

   J = \\frac{\\partial R}{\\partial U}\\Big|_{c} + \\frac{\\partial R}{\\partial c}\\,\\frac{\\partial c}{\\partial U},

with the coefficients :math:`c(U)` differentiated too. :class:`ResidualTape`
records the residual and the coefficients at one state on a :class:`warp.Tape`
and evaluates :math:`J^T w` for any number of vectors ``w`` by reverse mode,
through the kernels of the residual themselves: there is no separate adjoint
code to keep consistent.

:func:`exact_jacobian` assembles :math:`J` itself. The coefficients of a cell
depend on its nodes only, as long as the strong residual has no reconstructed
viscous flux and the SA model no rotation correction (both use neighboring
cells), so the second term fits on the sparsity of the frozen Jacobian. With
:math:`T = \\tau_e^{-1}`, :math:`\\delta\\tau_e = -\\tau_e\\,\\delta T\\,\\tau_e`, and
:math:`Z` the strong residual with SA source :math:`S_{SA}` in its last
component, it adds to row :math:`a` and node :math:`b` of a cell

.. math::

   \\int_{\\Omega_e} \\Big[ -A_{\\nabla\\phi_a}\\tau_e\\Big(\\frac{\\partial T}{\\partial U_b}\\,\\tau_e Z
   + \\mathbf e_6\\frac{\\partial S_{SA}}{\\partial U_b}\\Big)
   + (\\nabla\\phi_a\\cdot\\nabla U_h)\\,\\frac{\\partial\\nu_e}{\\partial U_b}\\Big]\\, d\\Omega .

:math:`T` and :math:`\\nu_e` are functions of the state and its gradient at the
cell center. Their derivatives come from :func:`warp.grad` applied to the
functions that the residual itself calls.

Reverse mode in Warp gives wrong derivatives, without a message, for some ways
of writing a kernel (developer guide, *Warp usage*). Every residual kernel is
therefore covered by a derivative test in
``tests/discretization/test_linearization.py``; a new kernel needs one too.
"""

from __future__ import annotations

from contextlib import nullcontext

import warp as wp
import warp.sparse as wps

from rans_warp.discretization.distributed import DistributedDiscretization
from rans_warp.discretization.euler import (
    CellCoefficients, EulerDiscretization, ShockParams, _center_diffusivities, _cons_gradient, _enthalpy_grad, _grad_n,
    _gradient, _gradient_matrix, _interp_scalar, _interp_state, _mat83d, _node_gradients, _row, _sa_stiffness,
    _shock_viscosity, _strong_residual, _temperature,
)
from rans_warp.discretization.navier_stokes import _strong_bc_jacobian_kernel
from rans_warp.linalg.distributed import DistributedMatrix, DistributedVector
from rans_warp.mesh.geometry import cell_jacobian, device_reference
from rans_warp.physics.gas import use_gamma
from rans_warp.physics.inviscid import abs_jacobian_apply, flux_jacobian
from rans_warp.physics.sa_neg import sa_source
from rans_warp.physics.variables import state_conservative, state_jacobian, state_jacobian_dir
from rans_warp.physics.viscous import ViscousParams, viscosity
from rans_warp.types import mat36d, mat66d, vec6d

__all__ = ["ResidualTape", "exact_jacobian"]


class ResidualTape:
    """Residual recorded at one state, for products with the transposed Jacobian.

    Parameters
    ----------
    disc : EulerDiscretization
        Euler, Navier-Stokes or RANS discretization on one device.
    U : warp.array
        Nodal state (``vec6d``); copied.
    frozen : bool, optional
        Hold the cell coefficients fixed, as in the assembled Jacobian
        (default: differentiate them).
    strong : bool, optional
        Replace the rows of strong conditions (default). ``False`` keeps the
        weak-form rows, which hold the wall reactions (viscous
        discretizations only; :func:`rans_warp.post.forces.force_derivatives`).
    geometry : bool, optional
        Record the dependence on the node positions and the wall distance too, for :meth:`mesh_vjp`.

    Attributes
    ----------
    disc : EulerDiscretization
        The discretization.
    residual : warp.array
        :math:`R(U)`, strong rows included unless ``strong`` is false.

    Raises
    ------
    TypeError
        If ``disc`` is not a single-device flow discretization.

    Notes
    -----
    The recording keeps every intermediate array and its gradient until the
    object is deleted; each product costs one reverse sweep over all kernels.
    Points where the residual is not differentiable (switches, absolute values
    at zero) get a one-sided or subgradient value.
    """

    def __init__(self, disc: EulerDiscretization, U: wp.array, frozen: bool = False, strong: bool = True,
                 geometry: bool = False):
        if not isinstance(disc, EulerDiscretization):
            raise TypeError(f"ResidualTape needs a single-device flow discretization, got {type(disc).__name__}")
        self.disc = disc
        self._U = wp.clone(U, requires_grad=True)
        coeffs = disc.coefficients(U) if frozen else None
        kw = {"strong": strong} if disc.viscous else {}  # Euler has no strong rows
        self._tape = wp.Tape()
        disc._record_gradients = True
        try:
            # the tables that depend on the coordinates are recomputed inside the tape
            with self._tape, disc.geometry() if geometry else nullcontext() as self._leaves:
                self.residual = disc.residual(self._U, coeffs, **kw)
        finally:
            disc._record_gradients = False

    def vjp(self, w: wp.array, out: wp.array | None = None) -> wp.array:
        """Transposed product :math:`J^T w`.

        Parameters
        ----------
        w : warp.array
            One ``vec6d`` per node (unchanged).
        out : warp.array, optional
            Output array, overwritten; may be ``w``.

        Returns
        -------
        warp.array
            ``vec6d`` per node.
        """
        use_gamma(self.disc.freestream.gamma)  # the tape launches the kernels again
        self._tape.zero()
        wp.copy(self.residual.grad, w)
        self._tape.backward()
        if out is None:
            out = wp.empty(self._U.shape[0], dtype=vec6d, device=self.disc.device)
        wp.copy(out, self._U.grad)
        return out

    def mesh_vjp(self, w: wp.array) -> tuple[wp.array, wp.array | None]:
        """Transposed products with the derivatives in the node positions and in the wall distance.

        The total derivative adds the dependence of the wall distance on the positions, which couples
        the whole mesh to the walls (:func:`rans_warp.discretization.mesh_derivatives.residual_mesh_transpose`).

        Parameters
        ----------
        w : warp.array
            One ``vec6d`` per node.

        Returns
        -------
        coords : warp.array
            :math:`(\\partial R/\\partial\\mathbf x)^T w` at fixed wall distance, ``vec3d`` per node.
        wall_distance : warp.array or None
            :math:`(\\partial R/\\partial d)^T w`, ``float64`` per node (RANS only).

        Raises
        ------
        ValueError
            If the tape was recorded without ``geometry=True``.
        """
        if self._leaves is None:
            raise ValueError("record the tape with geometry=True for derivatives in the node positions")
        self.vjp(w)
        x, d = self._leaves["coords"], self._leaves["wall_distance"]
        return wp.clone(x.grad), None if d is None else wp.clone(d.grad)


# ----------------------------------------------------------------------------
# Assembled exact Jacobian
# ----------------------------------------------------------------------------
@wp.func
def _abs_form(U: vec6d, z: vec6d, y: vec6d, n: wp.vec3d, eps: wp.float64) -> wp.float64:
    """:math:`z^T |A_n(U)|\\, y`."""
    return wp.dot(z, abs_jacobian_apply(U, n, y, eps))


@wp.func
def _viscous_diffusivity(U: vec6d, vp: ViscousParams) -> wp.float64:
    return _center_diffusivities(U, vp)[0]


@wp.func
def _sa_diffusivity(U: vec6d, vp: ViscousParams) -> wp.float64:
    return _center_diffusivities(U, vp)[1]


@wp.func
def _sa_point_source(U: vec6d, G: mat36d, d: wp.float64, vp: ViscousParams) -> wp.float64:
    """SA source with the viscosity of the state (no rotation correction)."""
    return sa_source(U, G, wp.max(d, wp.float64(1.0e-30)), viscosity(_temperature(U), vp.law, vp.S), vp.c_mu, vp.ft2, 0,
                     wp.mat33d(), wp.mat33d(), wp.mat33d())


@wp.func
def _row6(A: mat66d, r: int) -> vec6d:
    return vec6d(A[r, 0], A[r, 1], A[r, 2], A[r, 3], A[r, 4], A[r, 5])


@wp.struct
class _Chain:
    """Point values that take derivatives in :math:`(U, \\nabla U)` to the nodal unknowns."""

    M: mat66d
    Hx: mat66d
    Hy: mat66d
    Hz: mat66d


@wp.func
def _chain(X: vec6d, GX: mat36d, vs: int) -> _Chain:
    ch = _Chain()
    ch.M = state_jacobian(X, vs)
    ch.Hx = state_jacobian_dir(X, _row(GX, 0), vs)
    ch.Hy = state_jacobian_dir(X, _row(GX, 1), vs)
    ch.Hz = state_jacobian_dir(X, _row(GX, 2), vs)
    return ch


@wp.func
def _value_part(ch: _Chain, dU: vec6d, dG: mat36d) -> vec6d:
    """Derivative with respect to the interpolated unknowns (coefficient of :math:`\\phi_b`)."""
    return dU * ch.M + _row(dG, 0) * ch.Hx + _row(dG, 1) * ch.Hy + _row(dG, 2) * ch.Hz


@wp.kernel(enable_backward=True)
def _reverse_code_kernel(U: wp.array(dtype=vec6d), G: wp.array(dtype=mat36d), gn: wp.array(dtype=_mat83d), sc: ShockParams,
                         vp: ViscousParams, out: wp.array(dtype=wp.float64)):
    """Never launched: makes Warp generate the reverse code of the functions that :func:`warp.grad` is applied to.

    Warp 1.19 omits that of the functions *they* call when every kernel of the
    module has ``enable_backward=False``; ``wp.grad`` then gives zeros without
    a message (developer guide, *Warp usage*).
    """
    x = U[0][0]
    out[0] = _abs_form(U[0], U[1], U[2], wp.vec3d(x, x, x), x)
    out[1] = _viscous_diffusivity(U[0], vp)
    out[2] = _sa_diffusivity(U[0], vp)
    out[3] = _sa_stiffness(U[0], G[0], x, vp)
    out[4] = _sa_point_source(U[0], G[0], x, vp)
    out[5] = _shock_viscosity(U[0], U[1], U[2], U[3], U[4], gn[0], x, x, sc)


@wp.kernel(enable_backward=False)
def _coefficient_jacobian_kernel(
    coords: wp.array(dtype=wp.vec3d),
    conn: wp.array2d(dtype=wp.int32),
    weights: wp.array(dtype=wp.float64),
    N: wp.array2d(dtype=wp.float64),
    dN: wp.array3d(dtype=wp.float64),
    Nc: wp.array2d(dtype=wp.float64),
    dNc: wp.array3d(dtype=wp.float64),
    U: wp.array(dtype=vec6d),
    vs: int,
    S: wp.array2d(dtype=vec6d),
    Sz: wp.array2d(dtype=vec6d),
    Sc: wp.array(dtype=vec6d),
    tau: wp.array(dtype=mat66d),
    eps: wp.float64,
    supg: int,
    sc: ShockParams,
    sc_h: int,
    hs: wp.array(dtype=wp.float64),
    vp: ViscousParams,
    wd: wp.array(dtype=wp.float64),
    diffusive: wp.array(dtype=wp.int32),
    blocks: wp.array2d(dtype=wp.int32),
    values: wp.array(dtype=mat66d),
):
    """Add the derivatives through tau, the shock-capturing viscosity and the SA source of the strong residual.

    ``diffusive``: 1 at nodes whose energy equation has none of these terms (``wall_energy``; ``None``: no such nodes).
    """
    e, a = wp.tid()
    nv = conn.shape[1]
    zero = wp.float64(0.0)
    jc = wp.transpose(wp.inverse(cell_jacobian(coords, conn, e, dNc, 0)))
    Xc = _interp_state(U, conn, e, Nc, 0)
    Uc = state_conservative(Xc, vs)
    GXc = _gradient(U, conn, e, jc, dNc, 0)
    cc = _chain(Xc, GXc, vs)
    Gc = _cons_gradient(GXc, cc.M)
    s_v = zero
    for k in range(nv):
        g = _grad_n(jc, dNc, 0, k)
        s_v += wp.dot(g, g)

    C = mat66d()  # derivative with respect to the conservative center state, through |A| in tau
    rv = vec6d()  # factors of the derivatives of the diagonal terms of T: mean flow, SA
    rs = vec6d()
    rn = vec6d()  # factor of the derivative of nu_e
    no_energy = 0
    if diffusive.shape[0] > 0:
        no_energy = diffusive[conn[e, a]]
    for q in range(weights.shape[0]):
        J = cell_jacobian(coords, conn, e, dN, q)
        jinv_t = wp.transpose(wp.inverse(J))
        w = weights[q] * wp.determinant(J)
        Xh = _interp_state(U, conn, e, N, q)
        GX = _gradient(U, conn, e, jinv_t, dN, q)
        ch = _chain(Xh, GX, vs)
        Uh = state_conservative(Xh, vs)
        G = _cons_gradient(GX, ch.M)
        gx = _row(G, 0)
        gy = _row(G, 1)
        gz = _row(G, 2)
        ga = _grad_n(jinv_t, dN, q, a)
        if sc.coef > zero:
            gsc = ga[0] * gx + ga[1] * gy + ga[2] * gz
            if sc_h != 0:
                gsc = _enthalpy_grad(Uh, gsc)
            if no_energy != 0:
                gsc[4] = zero
            rn += w * gsc
        if supg == 0:
            continue
        At = w * (flux_jacobian(Uh, ga) * tau[e])
        if no_energy != 0:
            for c in range(6):
                At[4, c] = zero
        y = tau[e] * _strong_residual(Uh, gx, gy, gz, S[e, q] + Sz[e, q])
        for r in range(6):
            z = _row6(At, r)
            dU = vec6d()
            for k in range(nv):
                dUk, dz, dy, dn, de = wp.grad(_abs_form)(Uc, z, y, _grad_n(jc, dNc, 0, k), eps)
                dU += dUk
            for c in range(6):
                C[r, c] -= dU[c]
            yv = zero
            for c in range(5):
                yv += z[c] * y[c]
            rv[r] -= yv
            rs[r] -= z[5] * y[5]
        if vp.turb != 0:
            # the strong residual contains -S_SA
            dU, dG, dd, dvp = wp.grad(_sa_point_source)(Uh, G, _interp_scalar(wd, conn, e, N, q), vp)
            col = vec6d(-At[0, 5], -At[1, 5], -At[2, 5], -At[3, 5], -At[4, 5], -At[5, 5])
            sv = _value_part(ch, dU, dG)
            sg = dG * ch.M
            for b in range(nv):
                gb = _grad_n(jinv_t, dN, q, b)
                wp.atomic_add(values, blocks[e, a * nv + b], wp.outer(col, N[q, b] * sv + gb * sg))

    none = mat36d()
    K = C * cc.M  # factor of phi_b(center)
    Kg = none  # the gradient parts have rank one in the rows: factors rs (SA stiffness) and rn (nu_e)
    if supg != 0 and vp.c_mu > zero:
        dU, dvp = wp.grad(_viscous_diffusivity)(Uc, vp)
        K += wp.outer(rv, s_v * _value_part(cc, dU, none))
        dU, dvp = wp.grad(_sa_diffusivity)(Uc, vp)
        K += wp.outer(rs, s_v * _value_part(cc, dU, none))
        if vp.turb != 0:
            dU, dG, dd, dvp = wp.grad(_sa_stiffness)(Uc, Gc, _interp_scalar(wd, conn, e, Nc, 0), vp)
            K += wp.outer(rs, _value_part(cc, dU, dG))
            Kg = dG * cc.M
    Kn = none
    if sc.coef > zero:
        h = zero
        if sc.method == 1:
            h = hs[e]
        dU, dgx, dgy, dgz, dS, dgn, ds, dh, dsc = wp.grad(_shock_viscosity)(
            Uc, _row(Gc, 0), _row(Gc, 1), _row(Gc, 2), Sc[e], _node_gradients(jc, dNc), s_v, h, sc)
        dG = _gradient_matrix(dgx, dgy, dgz)
        K += wp.outer(rn, _value_part(cc, dU, dG))
        Kn = dG * cc.M
    for b in range(nv):
        gb = _grad_n(jc, dNc, 0, b)
        wp.atomic_add(values, blocks[e, a * nv + b], Nc[0, b] * K + wp.outer(rs, gb * Kg) + wp.outer(rn, gb * Kn))


def exact_jacobian(disc: EulerDiscretization | DistributedDiscretization, U: wp.array | DistributedVector,
                   coeffs: CellCoefficients | list | None = None,
                   out: wps.BsrMatrix | DistributedMatrix | None = None) -> wps.BsrMatrix | DistributedMatrix:
    """Jacobian of the residual with the cell coefficients differentiated.

    Parameters
    ----------
    disc : EulerDiscretization or DistributedDiscretization
        Euler, Navier-Stokes or RANS discretization, without the reconstructed
        viscous flux in the strong residual (``viscous_strong_residual = false``)
        and without the SA rotation correction: those terms couple nodes outside
        the sparsity pattern.
    U : warp.array or DistributedVector
        Nodal state (``vec6d``).
    coeffs : CellCoefficients or list, optional
        Coefficients at ``U``, one per partition if partitioned (default:
        evaluated here).
    out : warp.sparse.BsrMatrix or DistributedMatrix, optional
        Matrix on the pattern of the discretization to overwrite.

    Returns
    -------
    warp.sparse.BsrMatrix or DistributedMatrix
        ``mat66d`` block matrix, strong rows included (partitioned: the rows of
        the owned nodes are exact).

    Raises
    ------
    TypeError
        If ``disc`` is not a flow discretization.
    ValueError
        If the exact Jacobian does not fit on the sparsity pattern.
    """
    if isinstance(disc, DistributedDiscretization):
        none = [None] * len(disc.parts)
        mats = [exact_jacobian(d, x, c, o) for d, x, c, o in
                zip(disc.parts, U.parts, coeffs or none, out.mats if out is not None else none)]
        return DistributedMatrix(mats, disc.layout) if out is None else out
    if not isinstance(disc, EulerDiscretization):
        raise TypeError(f"exact_jacobian needs a flow discretization, got {type(disc).__name__}")
    st = disc.settings
    supg = st.stabilization == "supg"
    if disc.viscous and disc.viscous_strong_residual and (supg or st.shock_capturing):
        raise ValueError("the exact Jacobian needs viscous_strong_residual = false: the reconstructed viscous flux "
                         "couples nodes outside the sparsity pattern (use ResidualTape for products)")
    if disc.viscous and disc.turbulent and disc.turbulence.rc:
        raise ValueError("the exact Jacobian needs a turbulence model without RC: the recovered velocity Hessian "
                         "couples nodes outside the sparsity pattern (use ResidualTape for products)")
    coeffs = coeffs or disc.coefficients(U)
    A = disc.jacobian(U, coeffs, out)
    if not (supg or st.shock_capturing):
        return A
    for ct, conn in disc.dmesh.cells.items():
        ref = device_reference(ct, st.degree, disc.device)
        wp.launch(_coefficient_jacobian_kernel, dim=conn.shape,
                  inputs=[disc.dmesh.coords, conn, ref.weights, ref.N, ref.dN, ref.N_center, ref.dN_center, U, disc._vs,
                          disc._source_q[ct], disc._strong_source(coeffs, ct), disc._source_c[ct], coeffs.tau[ct],
                          wp.float64(st.entropy_fix), int(supg), disc._shock_params(), disc._sc_enthalpy,
                          disc._shock_width(ct), *disc._viscous_coefficient_args(), disc._diffusive_mask,
                          disc.pattern.element_blocks[ct]],
                  outputs=[A.values], device=disc.device)
    if disc.viscous and len(disc.strong_nodes):  # the replaced rows have no such terms
        wp.launch(_strong_bc_jacobian_kernel, dim=len(disc.strong_nodes),
                  inputs=[*disc._strong_dev, disc.pattern.offsets, disc.pattern.columns], outputs=[A.values],
                  device=disc.device)
    return A
