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
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace

import numpy as np
import warp as wp
import warp.sparse as wps

from rans_warp.discretization.euler import BCKind, EulerSettings, _grad_n, _interp_state
from rans_warp.discretization.navier_stokes import (
    NavierStokesDiscretization, _col, _cons_gradient, _grad_tangent, _gradient, _row,
)
from rans_warp.mesh.geometry import cell_jacobian, device_reference
from rans_warp.mesh.mesh import UnstructuredMesh
from rans_warp.mesh.wall_distance import wall_distance as compute_wall_distance
from rans_warp.physics.gas import FreeStream
from rans_warp.physics.inviscid import GAMMA1
from rans_warp.physics.sa_neg import SAModel, sa_eddy_viscosity, sa_source, sa_source_tangent
from rans_warp.physics.variables import state_conservative, state_jacobian, state_jacobian_dir
from rans_warp.physics.viscous import ViscousGas, ViscousParams, viscosity, viscosity_dT
from rans_warp.types import mat66d, vec6d

__all__ = ["RANSDiscretization"]

_D_FLOOR = 1.0e-30  # wall-distance floor (interior quadrature points never reach it)


@wp.func
def _interp_scalar(v: wp.array(dtype=wp.float64), conn: wp.array2d(dtype=wp.int32), e: int,
                   N: wp.array2d(dtype=wp.float64), q: int) -> wp.float64:
    s = wp.float64(0.0)
    for a in range(conn.shape[1]):
        s += N[q, a] * v[conn[e, a]]
    return s


@wp.func
def _temperature_tangent(U: vec6d, dU: vec6d) -> wp.vec2d:
    """Temperature :math:`T = \\gamma p/\\rho` and its derivative along :math:`\\delta U`."""
    rho = U[0]
    u = wp.vec3d(U[1], U[2], U[3]) / rho
    uu = wp.dot(u, u)
    p = GAMMA1 * (U[4] - wp.float64(0.5) * rho * uu)
    dp = GAMMA1 * (dU[4] - wp.dot(u, wp.vec3d(dU[1], dU[2], dU[3])) + wp.float64(0.5) * uu * dU[0])
    gam = GAMMA1 + wp.float64(1.0)
    T = gam * p / rho
    return wp.vec2d(T, (gam * dp - T * dU[0]) / rho)


@wp.kernel
def _sa_residual_kernel(
    coords: wp.array(dtype=wp.vec3d),
    conn: wp.array2d(dtype=wp.int32),
    weights: wp.array(dtype=wp.float64),
    N: wp.array2d(dtype=wp.float64),
    dN: wp.array3d(dtype=wp.float64),
    U: wp.array(dtype=vec6d),
    vs: int,
    wd: wp.array(dtype=wp.float64),
    vp: ViscousParams,
    R: wp.array(dtype=vec6d),
):
    e, a = wp.tid()
    acc = wp.float64(0.0)
    for q in range(weights.shape[0]):
        J = cell_jacobian(coords, conn, e, dN, q)
        jinv_t = wp.transpose(wp.inverse(J))
        Xh = _interp_state(U, conn, e, N, q)
        Uh = state_conservative(Xh, vs)
        G = _cons_gradient(_gradient(U, conn, e, jinv_t, dN, q), state_jacobian(Xh, vs))
        d = wp.max(_interp_scalar(wd, conn, e, N, q), wp.float64(_D_FLOOR))
        mu = viscosity(_temperature_tangent(Uh, vec6d())[0], vp.law, vp.S)
        acc -= weights[q] * wp.determinant(J) * N[q, a] * sa_source(Uh, G, d, mu, vp.c_mu, vp.ft2)
    r = vec6d()
    r[5] = acc
    wp.atomic_add(R, conn[e, a], r)


@wp.kernel
def _sa_jacobian_kernel(
    coords: wp.array(dtype=wp.vec3d),
    conn: wp.array2d(dtype=wp.int32),
    weights: wp.array(dtype=wp.float64),
    N: wp.array2d(dtype=wp.float64),
    dN: wp.array3d(dtype=wp.float64),
    U: wp.array(dtype=vec6d),
    vs: int,
    wd: wp.array(dtype=wp.float64),
    vp: ViscousParams,
    blocks: wp.array2d(dtype=wp.int32),
    values: wp.array(dtype=mat66d),
):
    e, a, b = wp.tid()
    acc = mat66d()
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
        d = wp.max(_interp_scalar(wd, conn, e, N, q), wp.float64(_D_FLOOR))
        gb = _grad_n(jinv_t, dN, q, b)
        w = weights[q] * wp.determinant(J) * N[q, a]
        T = _temperature_tangent(Uh, vec6d())[0]
        mu = viscosity(T, vp.law, vp.S)
        dmu_dT = viscosity_dT(T, vp.law, vp.S)
        for c in range(6):
            dU = N[q, b] * _col(M, c)
            dG = _grad_tangent(M, Hx, Hy, Hz, N[q, b], gb, c)
            dmu = dmu_dT * _temperature_tangent(Uh, dU)[1]
            acc[5, c] = acc[5, c] - w * sa_source_tangent(Uh, G, d, mu, dU, dG, dmu, vp.c_mu, vp.ft2)[1]
    wp.atomic_add(values, blocks[e, a * conn.shape[1] + b], acc)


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
    Sq: wp.array2d(dtype=vec6d),
    Sc: wp.array(dtype=vec6d),
):
    """Add the SA source to the strong-residual source at the quadrature points and the cell center."""
    e = wp.tid()
    for q in range(Sq.shape[1]):
        jinv_t = wp.transpose(wp.inverse(cell_jacobian(coords, conn, e, dN, q)))
        Xh = _interp_state(U, conn, e, N, q)
        Uh = state_conservative(Xh, vs)
        G = _cons_gradient(_gradient(U, conn, e, jinv_t, dN, q), state_jacobian(Xh, vs))
        d = wp.max(_interp_scalar(wd, conn, e, N, q), wp.float64(_D_FLOOR))
        mu = viscosity(_temperature_tangent(Uh, vec6d())[0], vp.law, vp.S)
        s = Sq[e, q]
        s[5] = s[5] + sa_source(Uh, G, d, mu, vp.c_mu, vp.ft2)
        Sq[e, q] = s
    jinv_t = wp.transpose(wp.inverse(cell_jacobian(coords, conn, e, dNc, 0)))
    Xh = _interp_state(U, conn, e, Nc, 0)
    Uh = state_conservative(Xh, vs)
    G = _cons_gradient(_gradient(U, conn, e, jinv_t, dNc, 0), state_jacobian(Xh, vs))
    d = wp.max(_interp_scalar(wd, conn, e, Nc, 0), wp.float64(_D_FLOOR))
    mu = viscosity(_temperature_tangent(Uh, vec6d())[0], vp.law, vp.S)
    s = Sc[e]
    s[5] = s[5] + sa_source(Uh, G, d, mu, vp.c_mu, vp.ft2)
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
        self._wd_dev = wp.array(np.minimum(self.wall_distance, 1.0e300), dtype=wp.float64, device=self.device)

    def _wall_distance_dev(self) -> wp.array:
        return self._wd_dev

    def _strong_source_terms(self, U: wp.array):
        """Reconstructed viscous-flux divergence plus the SA source (strong residual of the SUPG term)."""
        base = super()._strong_source_terms(U)
        dev = self.device
        if base is None:
            center, points = {}, {}
            for ct, conn in self.dmesh.cells.items():
                ref = device_reference(ct, self.settings.degree, dev)
                points[ct] = wp.zeros((conn.shape[0], ref.weights.shape[0]), dtype=vec6d, device=dev)
                center[ct] = wp.zeros(conn.shape[0], dtype=vec6d, device=dev)
        else:
            center, points = base
        for ct, conn in self.dmesh.cells.items():
            ref = device_reference(ct, self.settings.degree, dev)
            wp.launch(_sa_strong_source_kernel, dim=conn.shape[0],
                      inputs=[self.dmesh.coords, conn, ref.N, ref.dN, ref.N_center, ref.dN_center, U, self._vs, self._wd_dev,
                              self.viscous_params],
                      outputs=[points[ct], center[ct]], device=dev)
        return center, points

    def _extra_residual(self, U: wp.array, R: wp.array) -> None:
        """Galerkin SA source term."""
        for ct, conn in self.dmesh.cells.items():
            ref = device_reference(ct, self.settings.degree, self.device)
            wp.launch(_sa_residual_kernel, dim=(conn.shape[0], conn.shape[1]),
                      inputs=[self.dmesh.coords, conn, ref.weights, ref.N, ref.dN, U, self._vs, self._wd_dev,
                              self.viscous_params],
                      outputs=[R], device=self.device)

    def _extra_jacobian(self, U: wp.array, A: wps.BsrMatrix) -> None:
        """Exact Jacobian of the Galerkin SA source term."""
        for ct, conn in self.dmesh.cells.items():
            ref = device_reference(ct, self.settings.degree, self.device)
            nv = conn.shape[1]
            wp.launch(_sa_jacobian_kernel, dim=(conn.shape[0], nv, nv),
                      inputs=[self.dmesh.coords, conn, ref.weights, ref.N, ref.dN, U, self._vs, self._wd_dev,
                              self.viscous_params, self.pattern.element_blocks[ct]],
                      outputs=[A.values], device=self.device)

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
        out = wp.empty(self.mesh.n_nodes, dtype=wp.float64, device=self.device)
        wp.launch(_eddy_viscosity_kernel, dim=self.mesh.n_nodes, inputs=[U, self._vs, self.viscous_params], outputs=[out],
                  device=self.device)
        return out.numpy()
