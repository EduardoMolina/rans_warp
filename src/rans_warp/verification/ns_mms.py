"""Exact and manufactured solutions of the laminar Navier-Stokes equations.

* :class:`NavierStokesManufacturedSolution` -- the trigonometric fields of
  :class:`~rans_warp.verification.euler_mms.EulerManufacturedSolution` with
  the source :math:`S = \\partial_j\\big(F_j(U) - F^v_j(U, \\nabla U)\\big)`.
  The state gradient is analytic, so the divergence of the viscous flux is
  again a complex-step derivative (exact to round-off).
* :class:`CouetteFlow` -- compressible Couette flow between an isothermal wall
  at rest (:math:`y = 0`) and a moving isothermal wall (:math:`y = H`) with
  constant viscosity: :math:`u = U_w y/H`, constant pressure and

  .. math::

     T(y) = T_0 + (T_1 - T_0)\\frac{y}{H} + \\frac{(\\gamma-1)Pr\\,U_w^2}{2}\\,
            \\frac{y}{H}\\Big(1 - \\frac{y}{H}\\Big),

  the balance :math:`c_\\mu U_w^2/H^2 + c_q T'' = 0` of viscous heating and
  conduction (nondimensional :math:`T = \\gamma p/\\rho`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from rans_warp.physics.gas import GAMMA
from rans_warp.physics.viscous import ViscousGas, viscous_flux_numpy
from rans_warp.verification.euler_mms import EulerManufacturedSolution

__all__ = [
    "CouetteFlow",
    "NavierStokesManufacturedSolution",
    "couette_convergence_study",
    "ns_convergence_study",
]


@dataclass(frozen=True)
class NavierStokesManufacturedSolution(EulerManufacturedSolution):
    """Manufactured solution of the laminar Navier-Stokes equations.

    Attributes
    ----------
    gas : ViscousGas
        Reynolds number (per unit length) and transport properties.
    """

    gas: ViscousGas = field(default_factory=lambda: ViscousGas(reynolds=10.0))

    def primitive_gradient(self, x: np.ndarray):
        """Analytic gradients of density, velocity, pressure and :math:`\\tilde\\nu` (real or complex).

        Returns
        -------
        tuple of numpy.ndarray
            :math:`\\nabla\\rho` ``(n, 3)``, :math:`\\partial_j u_i` as ``(n, 3, 3)`` indexed ``[j, i]``,
            :math:`\\nabla p` ``(n, 3)`` and :math:`\\nabla\\tilde\\nu` ``(n, 3)``.
        """
        a, g = self.amplitude, self.gamma
        X, Y, Z = x[:, 0], x[:, 1], x[:, 2]
        zero = 0.0 * X
        grho = np.stack([1.65 * a * np.cos(1.1 * X + 0.3) * np.cos(0.9 * Y),
                         -1.35 * a * np.sin(1.1 * X + 0.3) * np.sin(0.9 * Y),
                         0.7 * a * np.cos(0.7 * Z)], 1)
        s = np.sin(1.2 * Y + 0.1 * Z)
        gu = np.stack([zero, -1.2 * a * s, -0.1 * a * s], 1)
        gv = np.stack([1.2 * a * np.cos(0.8 * X), zero, -0.55 * a * np.sin(1.1 * Z)], 1)
        sw = np.sin(0.9 * X + 0.5 * Y)
        gw = np.stack([-0.9 * a * sw, -0.5 * a * sw, zero], 1)
        gp = np.stack([-1.3 * a * np.sin(1.3 * X) * np.sin(0.6 * Y + 0.2),
                       0.6 * a * np.cos(1.3 * X) * np.cos(0.6 * Y + 0.2),
                       0.5 * a * np.cos(Z)], 1) / g
        gn = np.repeat((2.0 * a * np.cos(X + Y + Z))[:, None], 3, axis=1)
        return grho, np.stack([gu, gv, gw], axis=2), gp, gn

    def state_gradient(self, x: np.ndarray) -> np.ndarray:
        """:math:`\\partial_j U_c` at points ``x``, shape ``(n, 3, 6)`` (real or complex)."""
        rho, vel, p, nut = self.primitive(x)
        grho, gvel, gp, gn = self.primitive_gradient(x)
        G = np.empty((len(x), 3, 6), dtype=np.result_type(x.dtype, np.float64))
        G[:, :, 0] = grho
        G[:, :, 1:4] = grho[:, :, None] * vel[:, None, :] + rho[:, None, None] * gvel
        G[:, :, 4] = (gp / (self.gamma - 1.0) + 0.5 * grho * np.sum(vel * vel, 1)[:, None]
                      + rho[:, None] * np.einsum("nji,ni->nj", gvel, vel))
        G[:, :, 5] = grho * nut[:, None] + rho[:, None] * gn
        return G

    def viscous_flux(self, x: np.ndarray) -> np.ndarray:
        """:math:`F^v_j(U(\\mathbf x), \\nabla U(\\mathbf x))`, shape ``(n, 3, 6)``."""
        return viscous_flux_numpy(self.state(x), self.state_gradient(x), self.gas, self.mach, gamma=self.gamma)

    def source(self, x: np.ndarray) -> np.ndarray:
        """Source :math:`\\partial_j (F_j - F^v_j)`, shape ``(n, 6)``."""
        S = super().source(x)
        x = np.asarray(x, dtype=np.float64)
        h = 1e-30
        for j in range(3):
            xc = x.astype(np.complex128)
            xc[:, j] += 1j * h
            S -= self.viscous_flux(xc)[:, j, :].imag / h
        return S


@dataclass(frozen=True)
class CouetteFlow:
    """Compressible Couette flow with constant viscosity (exact solution).

    Attributes
    ----------
    wall_velocity : float
        Speed :math:`U_w` of the upper wall (units of the free-stream speed of sound).
    t_lower, t_upper : float
        Temperatures of the lower and upper walls.
    pressure : float
        Constant pressure.
    height : float
        Channel height :math:`H`.
    prandtl : float
        Prandtl number.
    gamma : float
        Ratio of specific heats.
    """

    wall_velocity: float = 0.5
    t_lower: float = 1.0
    t_upper: float = 1.2
    pressure: float = 1.0 / GAMMA
    height: float = 1.0
    prandtl: float = 0.72
    gamma: float = GAMMA

    def temperature(self, y: np.ndarray) -> np.ndarray:
        """Exact temperature :math:`T(y)`."""
        eta = np.asarray(y) / self.height
        heat = 0.5 * (self.gamma - 1.0) * self.prandtl * self.wall_velocity**2
        return self.t_lower + (self.t_upper - self.t_lower) * eta + heat * eta * (1.0 - eta)

    def state(self, x: np.ndarray, normal_axis: int = 1) -> np.ndarray:
        """Conservative state ``(n, 6)`` at points ``x`` ``(n, 3)``, walls normal to ``normal_axis`` (real or complex)."""
        y = x[:, normal_axis]
        rho = self.gamma * self.pressure / self.temperature(y)
        u = self.wall_velocity * y / self.height
        U = np.zeros((len(x), 6), dtype=np.result_type(x.dtype, np.float64))
        U[:, 0] = rho
        U[:, 1] = rho * u
        U[:, 4] = self.pressure / (self.gamma - 1.0) + 0.5 * rho * u * u
        return U


def _l2(vol, err) -> float:
    return float(np.sqrt(np.sum(vol[:, None] * err**2) / vol.sum()))


def ns_convergence_study(kind: str, ns=(4, 8), ms: NavierStokesManufacturedSolution | None = None,
                         perturb: float = 0.15, boundary: str = "dirichlet", settings=None, device=None,
                         variables: str = "conservative"):
    """Grid-convergence study of the Navier-Stokes discretization with a manufactured solution.

    Perturbed :func:`~rans_warp.mesh.generators.box_mesh` meshes whose boundary
    state is the exact solution, solved with
    :func:`~rans_warp.solver.ptc.solve_ptc` from the uniform mean flow.

    Parameters
    ----------
    kind : str
        Mesh kind.
    ns : sequence of int, optional
        Divisions per direction, coarse to fine.
    ms : NavierStokesManufacturedSolution, optional
        Exact solution (default: Reynolds number 10 per unit length).
    perturb : float, optional
        Interior node perturbation.
    boundary : {"dirichlet", "farfield"}, optional
        Strong Dirichlet conditions (default), or far-field conditions, whose
        viscous flux uses the one-sided gradient of the boundary cell and is
        therefore only first-order accurate.
    settings : rans_warp.solver.ptc.PTCSettings, optional
        Nonlinear solver controls.
    device : warp.context.Device or str, optional
        Device.
    variables : {"conservative", "primitive"}, optional
        Nodal unknowns (:attr:`~rans_warp.discretization.euler.EulerSettings.variables`).

    Returns
    -------
    rans_warp.verification.mms.ConvergenceResult
        Mesh sizes, :math:`L_2` errors of the five mean-flow components and PTC steps.

    Raises
    ------
    RuntimeError
        If a solve does not converge.
    """
    from rans_warp.discretization.euler import EulerSettings
    from rans_warp.discretization.navier_stokes import NavierStokesDiscretization
    from rans_warp.mesh.generators import box_mesh
    from rans_warp.physics.gas import FreeStream
    from rans_warp.solver.ptc import PTCSettings, solve_ptc
    from rans_warp.verification.mms import ConvergenceResult

    ms = ms or NavierStokesManufacturedSolution()
    settings = settings or PTCSettings(linear_tol=1e-6)
    result = ConvergenceResult(kind)
    for n in ns:
        m = box_mesh(kind, n, perturb=perturb, seed=n)
        disc = NavierStokesDiscretization(m, FreeStream(mach=ms.mach, gamma=ms.gamma), ms.gas,
                                          {mk.name: boundary for mk in m.markers},
                                          EulerSettings(shock_capturing=False, variables=variables), device=device)
        Ue = ms.state(m.coords)
        disc.set_boundary_state(Ue)
        disc.set_source(ms.source)
        res = solve_ptc(disc, disc.freestream_state(), settings)
        if not res.converged:
            raise RuntimeError(f"Navier-Stokes MMS solve did not converge ({kind}, n={n})")
        vol = disc.volumes.numpy()
        result.n.append(int(n))
        result.h.append(float((vol.sum() / m.n_nodes) ** (1.0 / 3.0)))
        result.errors.append(_l2(vol, (disc.conservative(res.U) - Ue)[:, :5]))
        result.iterations.append(len(res.history))
    return result


def couette_convergence_study(kind: str, ns=(4, 8), flow: CouetteFlow | None = None, reynolds: float = 10.0,
                              mach: float = 0.5, normal_axis: int = 1, viscous_strong_residual: bool = True,
                              settings=None, device=None, variables: str = "conservative"):
    """Grid-convergence study on compressible Couette flow.

    The walls are normal to ``normal_axis`` (y or z), the channel is
    :math:`H/4 \\times H/4` wide in the other directions, with ``n`` divisions
    across and 2 along each other direction. The walls are isothermal no-slip
    markers (the upper one moving in x), the remaining side planes are
    symmetry planes and the planes :math:`x` = const carry Dirichlet
    conditions with the exact solution. With ``normal_axis=2``, prism meshes
    are extruded across the channel as in boundary-layer grids (their
    triangles lie in the planes parallel to the walls).

    Parameters
    ----------
    kind : str
        Mesh kind.
    ns : sequence of int, optional
        Divisions across the channel, coarse to fine.
    flow : CouetteFlow, optional
        Exact solution.
    reynolds, mach : float, optional
        Reynolds number per unit length and reference Mach number (they set
        :math:`c_\\mu = M/Re`).
    normal_axis : {1, 2}, optional
        Wall-normal coordinate.
    viscous_strong_residual : bool, optional
        Passed to the discretization.
    settings : rans_warp.solver.ptc.PTCSettings, optional
        Nonlinear solver controls.
    device : warp.context.Device or str, optional
        Device.
    variables : {"conservative", "primitive"}, optional
        Nodal unknowns (:attr:`~rans_warp.discretization.euler.EulerSettings.variables`).

    Returns
    -------
    rans_warp.verification.mms.ConvergenceResult
        Mesh sizes (spacing across the channel), :math:`L_2` errors of the five
        mean-flow components and PTC steps.

    Raises
    ------
    RuntimeError
        If a solve does not converge.
    """
    from rans_warp.discretization.euler import EulerSettings
    from rans_warp.discretization.navier_stokes import NavierStokesDiscretization
    from rans_warp.mesh.generators import box_mesh
    from rans_warp.physics.gas import FreeStream
    from rans_warp.solver.ptc import PTCSettings, solve_ptc
    from rans_warp.verification.mms import ConvergenceResult

    flow = flow or CouetteFlow()
    gas = ViscousGas(reynolds=reynolds, prandtl=flow.prandtl, viscosity_law="constant")
    settings = settings or PTCSettings(linear_tol=1e-8, rel_tol=1e-10)
    H = flow.height
    if normal_axis not in (1, 2):
        raise ValueError("normal_axis must be 1 or 2")
    if kind == "mixed":
        raise ValueError("mixed box meshes have a jagged top and cannot hold a Couette channel")
    lo, hi = ("ymin", "ymax") if normal_axis == 1 else ("zmin", "zmax")
    side = ("zmin", "zmax") if normal_axis == 1 else ("ymin", "ymax")
    bcs = {"xmin": "dirichlet", "xmax": "dirichlet", lo: "no_slip_isothermal", hi: "no_slip_isothermal",
           side[0]: "slip_wall", side[1]: "slip_wall"}
    result = ConvergenceResult(kind)
    for n in ns:
        div, lengths = [2, 2, 2], [0.25 * H, 0.25 * H, 0.25 * H]
        div[normal_axis], lengths[normal_axis] = n, H
        m = box_mesh(kind, tuple(div), lengths=tuple(lengths))
        disc = NavierStokesDiscretization(m, FreeStream(mach=mach, gamma=flow.gamma), gas, bcs,
                                          wall_temperature={lo: flow.t_lower, hi: flow.t_upper},
                                          wall_velocity={hi: (flow.wall_velocity, 0.0, 0.0)},
                                          settings=EulerSettings(variables=variables),
                                          viscous_strong_residual=viscous_strong_residual, device=device)
        Ue = flow.state(m.coords, normal_axis)
        disc.set_boundary_state(Ue)
        res = solve_ptc(disc, disc.freestream_state(), settings)
        if not res.converged:
            raise RuntimeError(f"Couette solve did not converge ({kind}, n={n})")
        vol = disc.volumes.numpy()
        result.n.append(int(n))
        result.h.append(H / n)
        result.errors.append(_l2(vol, (disc.conservative(res.U) - Ue)[:, :5]))
        result.iterations.append(len(res.history))
    return result
