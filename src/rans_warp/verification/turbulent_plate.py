"""Turbulent flat plate (NASA Turbulence Modeling Resource, 2D zero-pressure-gradient case).

Conditions of the TMR case :cite:p:`tmr`: :math:`M_\\infty = 0.2`,
:math:`Re = 5\\times 10^6` per unit length, :math:`T_\\infty = 300` K, a plate of
length 2 starting at :math:`x = 0` behind a symmetry plane, and the free-stream
:math:`\\chi_\\infty = 3`. The TMR reference skin friction of SA at
:math:`x = 0.97` (CFL3D and FUN3D on the finest grid) is about
:data:`TMR_SA_CF_097`.

The grid is :func:`~rans_warp.mesh.generators.flat_plate_mesh` (one cell thick)
with geometric wall-normal spacing, renumbered in reverse Cuthill-McKee order; the inflow is a characteristic far field,
the outflow and top boundaries are pressure outlets (see
:func:`rans_warp.verification.blasius.flat_plate_case` for why).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["TMR_SA_CF_097", "TurbulentPlateResult", "cf_correlation", "turbulent_plate_case"]

TMR_SA_CF_097: float = 0.00271
"""SA skin friction at :math:`x = 0.97` on the finest TMR grids (rounded)."""


def cf_correlation(re_x):
    """Turbulent skin-friction correlation :math:`C_f = 0.455/\\ln^2(0.06\\,Re_x)` (White).

    Parameters
    ----------
    re_x : array_like
        Local Reynolds number.

    Returns
    -------
    numpy.ndarray
        :math:`C_f`.
    """
    return 0.455 / np.log(0.06 * np.asarray(re_x)) ** 2


@dataclass
class TurbulentPlateResult:
    """Outcome of :func:`turbulent_plate_case`.

    Attributes
    ----------
    x, cf : numpy.ndarray
        Wall stations and skin friction along the plate.
    cf_097 : float
        Skin friction interpolated at :math:`x = 0.97`.
    cd : float
        Friction drag coefficient of the plate (see :func:`turbulent_plate_case`).
    y_plus : float
        :math:`y^+` of the first node above the wall at :math:`x = 0.97`.
    converged : bool
        Whether the solver converged.
    steps : int
        PTC steps.
    nodes : int
        Mesh nodes.
    solution : rans_warp.solver.ptc.PTCResult
        The solver result.
    discretization : rans_warp.discretization.rans.RANSDiscretization
        The discretization.
    """

    x: np.ndarray
    cf: np.ndarray
    cf_097: float
    cd: float
    y_plus: float
    converged: bool
    steps: int
    nodes: int
    solution: object
    discretization: object


def turbulent_plate_case(n=(12, 48, 48), first_spacing: float = 2.0e-6, kind: str = "hex", mach: float = 0.2,
                         reynolds: float = 5.0e6, settings=None, discretization=None, turbulence=None,
                         device=None, wall: str = "no_slip_adiabatic") -> TurbulentPlateResult:
    """Solve the TMR turbulent flat plate with SA-neg.

    Parameters
    ----------
    n : tuple of int, optional
        Divisions upstream of the plate, along it and across.
    first_spacing : float, optional
        Wall-normal spacing at the plate (:math:`2\\times10^{-6}` gives
        :math:`y^+ \\approx 0.4`).
    kind : str, optional
        Cell type.
    mach, reynolds : float, optional
        Free-stream Mach number and Reynolds number per unit length.
    settings : rans_warp.solver.ptc.PTCSettings, optional
        Nonlinear solver controls (default: ILU(0) on the reverse Cuthill-McKee
        node order with GMRES(80), CFL ramp of 1.2 per step through the
        start-up transient, 300 steps; assembled Jacobian only, because the JFNK
        solves of this case do not converge and every step was repeated with it).
    discretization : rans_warp.discretization.euler.EulerSettings, optional
        Numerical settings (default: no shock capturing).
    turbulence : rans_warp.physics.sa_neg.SAModel, optional
        Model options.
    device : warp.context.Device or str, optional
        Device.
    wall : str, optional
        Boundary condition of the plate; ``"wall_function"`` for grids without the viscous sublayer.

    Returns
    -------
    TurbulentPlateResult
        Skin friction, drag and convergence data. ``cd`` is the friction force
        on the plate divided by :math:`q_\\infty` times the plate area (length 2).
    """
    from rans_warp.discretization.euler import EulerSettings
    from rans_warp.discretization.rans import RANSDiscretization
    from rans_warp.mesh.generators import flat_plate_mesh
    from rans_warp.mesh.ordering import rcm_order, renumber_nodes
    from rans_warp.physics.gas import FreeStream
    from rans_warp.physics.viscous import ViscousGas
    from rans_warp.solver.ptc import PTCSettings, solve_ptc

    m = flat_plate_mesh(kind, n, length=2.0, upstream=0.33, height=1.0, beta_x=2.0, first_spacing=first_spacing)
    m = renumber_nodes(m, rcm_order(m))  # ILU(0) needs a bandwidth-reducing order on this grid
    gas = ViscousGas(reynolds=reynolds, reference_temperature=300.0)
    disc = RANSDiscretization(m, FreeStream(mach=mach), gas, turbulence,
                              {"plate": wall, "outflow": "pressure_outlet", "top": "pressure_outlet"},
                              discretization or EulerSettings(shock_capturing=False), device=device)
    # the residual rises while the turbulent boundary layer develops: keep ramping the CFL number through it
    st = settings or PTCSettings(rel_tol=1e-9, max_iterations=300, preconditioner="ilu0", cfl_initial=10.0,
                                 cfl_growth_min=1.2, cfl_floor_above=1e-7, linear_tol=1e-3, linear_restart=80,
                                 linear_maxiter=400, jfnk=False, verbose=False)
    res = solve_ptc(disc, disc.freestream_state(), st)
    _, force, area = disc.wall_forces(res.U)
    q = 0.5 * mach**2
    xw = m.coords[disc.wall_nodes, 0]
    xs = np.unique(np.round(xw, 12))
    cf = np.array([force[np.isclose(xw, x), 0].sum() / area[np.isclose(xw, x)].sum() for x in xs]) / q
    width = float(np.ptp(m.coords[:, 2]))
    cd = float(force[:, 0].sum() / (q * 2.0 * width))
    cf097 = float(np.interp(0.97, xs, cf))
    # y+ of the first node at x = 0.97: u_tau = a_inf M sqrt(cf/2), nu = 1/Re (nondimensional, rho = mu = 1)
    y1 = float(np.min(m.coords[m.coords[:, 1] > 0, 1]))
    y_plus = y1 * reynolds * np.sqrt(abs(cf097) / 2.0)
    return TurbulentPlateResult(xs, cf, cf097, cd, y_plus, res.converged, len(res.history), m.n_nodes, res, disc)
