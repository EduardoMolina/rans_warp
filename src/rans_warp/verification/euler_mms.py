"""Manufactured solution for the Euler equations.

The primitive fields are smooth trigonometric functions (subsonic, with a
passive :math:`\\tilde\\nu`); the source :math:`S = \\partial_j F_j(U(\\mathbf x))`
is computed with complex-step differentiation, which is exact to round-off
(:math:`\\partial_j f \\approx \\operatorname{Im} f(\\mathbf x + i h\\mathbf e_j)/h`
with :math:`h = 10^{-30}`), so no hand-derived source is needed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rans_warp.physics.gas import GAMMA

__all__ = ["EulerManufacturedSolution", "euler_convergence_study", "euler_flux_numpy", "euler_mms"]


def euler_flux_numpy(U: np.ndarray, n, gamma: float = GAMMA) -> np.ndarray:
    """Projected inviscid flux :math:`F_n(U)` (works with complex arrays).

    Parameters
    ----------
    U : numpy.ndarray
        States ``(..., 6)``.
    n : array_like
        Direction ``(3,)`` or ``(..., 3)``.
    gamma : float, optional
        Ratio of specific heats.

    Returns
    -------
    numpy.ndarray
        Flux ``(..., 6)``.
    """
    n = np.asarray(n)
    rho = U[..., 0]
    vel = U[..., 1:4] / rho[..., None]
    p = (gamma - 1.0) * (U[..., 4] - 0.5 * rho * np.sum(vel * vel, axis=-1))
    th = np.sum(vel * n, axis=-1)
    F = np.empty_like(U)
    F[..., 0] = rho * th
    F[..., 1:4] = U[..., 1:4] * th[..., None] + p[..., None] * n
    F[..., 4] = (U[..., 4] + p) * th
    F[..., 5] = U[..., 5] * th
    return F


@dataclass(frozen=True)
class EulerManufacturedSolution:
    """An analytic Euler state field and its source term.

    Attributes
    ----------
    amplitude : float
        Scale of the perturbations about the mean flow.
    mach : float
        Mean-flow Mach number (flow along x).
    gamma : float
        Ratio of specific heats.
    """

    amplitude: float = 0.1
    mach: float = 0.5
    gamma: float = GAMMA

    def primitive(self, x: np.ndarray):
        """Density, velocity, pressure and :math:`\\tilde\\nu` at points ``x`` (real or complex)."""
        a = self.amplitude
        X, Y, Z = x[:, 0], x[:, 1], x[:, 2]
        rho = 1.0 + a * (1.5 * np.sin(1.1 * X + 0.3) * np.cos(0.9 * Y) + np.sin(0.7 * Z))
        u = self.mach + a * np.cos(1.2 * Y + 0.1 * Z)
        v = a * (1.5 * np.sin(0.8 * X) + 0.5 * np.cos(1.1 * Z))
        w = a * np.cos(0.9 * X + 0.5 * Y)
        p = (1.0 + a * (np.cos(1.3 * X) * np.sin(0.6 * Y + 0.2) + 0.5 * np.sin(Z))) / self.gamma
        nut = 0.5 + 2.0 * a * np.sin(X + Y + Z)
        return rho, np.stack([u, v, w], axis=1), p, nut

    def state(self, x: np.ndarray) -> np.ndarray:
        """Conservative state ``(n, 6)`` at points ``x`` ``(n, 3)`` (real or complex)."""
        rho, vel, p, nut = self.primitive(x)
        U = np.empty((len(x), 6), dtype=np.result_type(x.dtype, np.float64))
        U[:, 0] = rho
        U[:, 1:4] = rho[:, None] * vel
        U[:, 4] = p / (self.gamma - 1.0) + 0.5 * rho * np.sum(vel * vel, axis=1)
        U[:, 5] = rho * nut
        return U

    def source(self, x: np.ndarray) -> np.ndarray:
        """Source :math:`S = \\partial_j F_j(U(\\mathbf x))`, shape ``(n, 6)``."""
        x = np.asarray(x, dtype=np.float64)
        h = 1e-30
        S = np.zeros((len(x), 6))
        for j in range(3):
            xc = x.astype(np.complex128)
            xc[:, j] += 1j * h
            e = np.zeros(3)
            e[j] = 1.0
            S += euler_flux_numpy(self.state(xc), e, self.gamma).imag / h
        return S


def euler_mms(amplitude: float = 0.1, mach: float = 0.5) -> EulerManufacturedSolution:
    """The default Euler manufactured solution.

    Parameters
    ----------
    amplitude : float, optional
        Perturbation amplitude.
    mach : float, optional
        Mean-flow Mach number.

    Returns
    -------
    EulerManufacturedSolution
        The solution object.
    """
    return EulerManufacturedSolution(amplitude, mach)


def euler_convergence_study(
    kind: str,
    ns=(4, 8, 16),
    shock_capturing: bool = False,
    ms: EulerManufacturedSolution | None = None,
    perturb: float = 0.15,
    settings=None,
    device=None,
    variables: str = "conservative",
):
    """Run an MMS grid-convergence study of the Euler discretization.

    Each mesh is a randomly perturbed :func:`~rans_warp.mesh.generators.box_mesh`
    with far-field conditions whose boundary state is the exact solution; the
    steady problem is solved with :func:`~rans_warp.solver.ptc.solve_ptc` from
    the uniform mean flow.

    Parameters
    ----------
    kind : str
        Mesh kind for :func:`~rans_warp.mesh.generators.box_mesh`.
    ns : sequence of int, optional
        Divisions per direction, coarse to fine.
    shock_capturing : bool, optional
        Include the YZ\\ :math:`\\beta` term (it must not spoil the order).
    ms : EulerManufacturedSolution, optional
        Exact solution (default: :func:`euler_mms`).
    perturb : float, optional
        Interior node perturbation (fraction of the spacing).
    settings : rans_warp.solver.ptc.PTCSettings, optional
        Nonlinear solver controls (default: ``PTCSettings(linear_tol=1e-6)``).
    device : warp.context.Device or str, optional
        Device.
    variables : {"conservative", "primitive"}, optional
        Nodal unknowns (:attr:`~rans_warp.discretization.euler.EulerSettings.variables`).

    Returns
    -------
    rans_warp.verification.mms.ConvergenceResult
        Mesh sizes, discrete :math:`L_2` errors of the five mean-flow
        components (combined) and PTC steps per solve.

    Raises
    ------
    RuntimeError
        If a solve does not converge.
    """
    from rans_warp.discretization.euler import EulerDiscretization, EulerSettings
    from rans_warp.mesh.generators import box_mesh
    from rans_warp.physics.gas import FreeStream
    from rans_warp.solver.ptc import PTCSettings, solve_ptc
    from rans_warp.verification.mms import ConvergenceResult

    ms = ms or euler_mms()
    settings = settings or PTCSettings(linear_tol=1e-6)
    result = ConvergenceResult(kind)
    for n in ns:
        m = box_mesh(kind, n, perturb=perturb, seed=n)
        disc = EulerDiscretization(m, FreeStream(mach=ms.mach, gamma=ms.gamma), {mk.name: "farfield" for mk in m.markers},
                                   EulerSettings(shock_capturing=shock_capturing, variables=variables), device=device)
        Ue = ms.state(m.coords)
        disc.set_boundary_state(Ue)
        disc.set_source(ms.source)
        res = solve_ptc(disc, disc.freestream_state(), settings)
        if not res.converged:
            raise RuntimeError(f"Euler MMS solve did not converge ({kind}, n={n})")
        vol = disc.volumes.numpy()
        err = (disc.conservative(res.U) - Ue)[:, :5]
        result.n.append(int(n))
        result.h.append(float((vol.sum() / m.n_nodes) ** (1.0 / 3.0)))
        result.errors.append(float(np.sqrt(np.sum(vol[:, None] * err**2) / vol.sum())))
        result.iterations.append(len(res.history))
    return result
