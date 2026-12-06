"""Laminar flat plate: Blasius similarity solution and the validation case.

The Blasius solution of the incompressible boundary layer,
:math:`f''' + \\tfrac12 f f'' = 0` with :math:`f(0) = f'(0) = 0`,
:math:`f'(\\infty) = 1`, gives :math:`u/U_\\infty = f'(\\eta)` at
:math:`\\eta = y\\sqrt{U_\\infty/(\\nu x)}` and the skin friction

.. math::

   C_f = \\frac{\\tau_w}{\\tfrac12\\rho_\\infty U_\\infty^2} = \\frac{2 f''(0)}{\\sqrt{Re_x}}
       = \\frac{0.664}{\\sqrt{Re_x}} .

At low Mach numbers with an adiabatic wall the compressible solution differs
by well under one percent.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["BLASIUS_FPP0", "FlatPlateResult", "blasius_cf", "blasius_profile", "flat_plate_case"]

BLASIUS_FPP0 = 0.33205733621519630
"""Wall curvature :math:`f''(0)` of the Blasius solution."""


def blasius_cf(re_x) -> np.ndarray:
    """Blasius skin friction :math:`C_f = 2 f''(0)/\\sqrt{Re_x}`."""
    return 2.0 * BLASIUS_FPP0 / np.sqrt(np.asarray(re_x, dtype=float))


def blasius_profile(eta) -> np.ndarray:
    """Blasius velocity :math:`u/U_\\infty = f'(\\eta)` (1 beyond :math:`\\eta = 10`)."""
    from scipy.integrate import solve_ivp

    eta = np.asarray(eta, dtype=float)
    top = 10.0
    sol = solve_ivp(lambda t, f: [f[1], f[2], -0.5 * f[0] * f[2]], (0.0, top), [0.0, 0.0, BLASIUS_FPP0],
                    dense_output=True, rtol=1e-11, atol=1e-13)
    return np.where(eta < top, sol.sol(np.clip(eta, 0.0, top))[1], 1.0)


@dataclass
class FlatPlateResult:
    """Result of :func:`flat_plate_case`.

    Attributes
    ----------
    x : numpy.ndarray
        Plate stations (wall nodes, sorted, unique in x).
    cf : numpy.ndarray
        Computed skin friction at ``x``.
    re_x : numpy.ndarray
        Local Reynolds number :math:`Re\\, x`.
    eta, u : numpy.ndarray
        Similarity coordinate and :math:`u/U_\\infty` at the profile station.
    x_profile : float
        Station of the velocity profile.
    converged : bool
        Whether the nonlinear solve converged.
    steps : int
        PTC steps.
    n_nodes : int
        Mesh size.
    """

    x: np.ndarray
    cf: np.ndarray
    re_x: np.ndarray
    eta: np.ndarray
    u: np.ndarray
    x_profile: float
    converged: bool
    steps: int
    n_nodes: int


def flat_plate_case(kind: str = "hex", n=(16, 32, 32), reynolds: float = 1.0e4, mach: float = 0.2,
                    x_profile: float = 0.5, outflow: str = "pressure_outlet", top: str = "pressure_outlet",
                    settings=None, discretization=None, device=None, **mesh_args) -> FlatPlateResult:
    """Solve the laminar flow over an adiabatic flat plate.

    The plate has unit length; the mesh is :func:`~rans_warp.mesh.generators.flat_plate_mesh`
    with a far-field inflow, pressure outlets at the outflow and top
    boundaries, symmetry planes upstream of the plate and on the sides, and an
    adiabatic no-slip plate.

    Parameters
    ----------
    kind : str, optional
        Cell type.
    n : tuple of int, optional
        Mesh divisions (upstream, plate, normal).
    reynolds : float, optional
        Reynolds number based on the plate length.
    mach : float, optional
        Free-stream Mach number.
    x_profile : float, optional
        Station of the velocity profile.
    outflow, top : str, optional
        Conditions at the outflow plane and at the top boundary:
        ``"pressure_outlet"`` (default) or ``"farfield"``. The characteristic
        far-field flux imposes the free-stream value of the incoming acoustic
        invariant, :math:`p - \\rho c u_n`: inside the boundary layer at the
        outflow this lowers the pressure, and at the top, where the
        displacement of the layer gives :math:`u_n > 0`, it raises the pressure
        near the leading edge; both create a favorable pressure gradient that
        raises the skin friction (by up to 46 % and 8 % on the default mesh).
    settings : rans_warp.solver.ptc.PTCSettings, optional
        Nonlinear solver controls.
    discretization : rans_warp.discretization.euler.EulerSettings, optional
        Numerical settings (default: no shock capturing, as the flow has no
        shocks).
    device : warp.context.Device or str, optional
        Device.
    **mesh_args
        Further arguments of :func:`~rans_warp.mesh.generators.flat_plate_mesh`.

    Returns
    -------
    FlatPlateResult
        Skin friction along the plate and a velocity profile.
    """
    from rans_warp.discretization.euler import EulerSettings
    from rans_warp.discretization.navier_stokes import NavierStokesDiscretization
    from rans_warp.mesh.generators import flat_plate_mesh
    from rans_warp.physics.gas import FreeStream
    from rans_warp.physics.viscous import ViscousGas
    from rans_warp.solver.ptc import PTCSettings, solve_ptc

    m = flat_plate_mesh(kind, n, **mesh_args)
    disc = NavierStokesDiscretization(m, FreeStream(mach=mach), ViscousGas(reynolds=reynolds),
                                      {"outflow": outflow, "top": top},
                                      settings=discretization or EulerSettings(shock_capturing=False), device=device)
    res = solve_ptc(disc, disc.freestream_state(), settings or PTCSettings(rel_tol=1e-7, max_iterations=100, preconditioner="line_gs"))
    _, force, area = disc.wall_forces(res.U)
    xw = m.coords[disc.wall_nodes, 0]
    # average the nodes of one x station (the mesh is one cell thick in z)
    xs, inv = np.unique(np.round(xw, 12), return_inverse=True)
    num = np.bincount(inv, weights=force[:, 0])
    den = np.bincount(inv, weights=area)
    cf = num / den / (0.5 * mach**2)
    # velocity profile at the station closest to x_profile, on the z = 0 plane
    U = disc.conservative(res.U)
    x = m.coords
    xp = xs[np.argmin(np.abs(xs - x_profile))]
    sel = (np.abs(x[:, 0] - xp) < 1e-9) & (np.abs(x[:, 2]) < 1e-12)
    order = np.argsort(x[sel, 1])
    y = x[sel, 1][order]
    u = (U[sel, 1] / U[sel, 0])[order] / mach
    nu = 1.0 / reynolds  # kinematic viscosity in units of U_inf * L at free-stream conditions
    eta = y * np.sqrt(1.0 / (nu * xp))
    return FlatPlateResult(xs, cf, reynolds * xs, eta, u, float(xp), bool(res.converged), len(res.history), m.n_nodes)
