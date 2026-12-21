"""Manufactured solution of the RANS equations with the SA-neg model.

:class:`RANSManufacturedSolution` extends the Navier-Stokes manufactured
solution of :mod:`rans_warp.verification.ns_mms` with a turbulence field

.. math::

   \\tilde\\nu = \\bar\\nu + \\hat\\nu\\sin(x + y + z)

(in units of :math:`\\nu_\\infty`), an analytic wall distance
:math:`d = y + d_0`, and the source

.. math::

   S = \\partial_j\\big(F_j(U) - F^v_j(U, \\nabla U)\\big) - S_{SA}(U, \\nabla U, d) \\mathbf e_6,

where :math:`F^v` includes the eddy viscosity and the SA diffusion flux (and the
QCR2000 stress, if selected) and :math:`S_{SA}` the RC rotation function with
the exact :math:`\\partial_k S_{ij}`, if selected. As
in the laminar case the divergences are complex-step derivatives of fluxes
evaluated with the analytic gradient, so the source is exact to round-off.
Choosing :math:`\\hat\\nu > \\bar\\nu` makes :math:`\\tilde\\nu` change sign and
exercises the negative branch of SA-neg (in the spirit of the SA
manufactured solutions of :cite:t:`eca2007` and :cite:t:`oliver2012`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from rans_warp.physics.gas import GAMMA
from rans_warp.physics.sa_neg import SAModel, sa_source_numpy
from rans_warp.physics.viscous import viscous_flux_numpy
from rans_warp.verification.ns_mms import NavierStokesManufacturedSolution, _l2

__all__ = ["RANSManufacturedSolution", "rans_convergence_study"]


@dataclass(frozen=True)
class RANSManufacturedSolution(NavierStokesManufacturedSolution):
    """Manufactured solution of the SA-neg RANS equations.

    Attributes
    ----------
    turbulence : SAModel
        Model options.
    nut_mean, nut_amplitude : float
        :math:`\\bar\\nu` and :math:`\\hat\\nu` of the turbulence field.
    wall_offset : float
        :math:`d_0` in the wall distance :math:`d = y + d_0` (positive on the unit box).
    """

    turbulence: SAModel = field(default_factory=SAModel)
    nut_mean: float = 6.0
    nut_amplitude: float = 4.0
    nut_frequency: float = 1.0
    wall_offset: float = 0.25

    def primitive(self, x: np.ndarray):
        """Density, velocity, pressure and :math:`\\tilde\\nu` (real or complex)."""
        rho, vel, p, _ = super().primitive(x)
        return rho, vel, p, self.nut_mean + self.nut_amplitude * np.sin(self.nut_frequency * (x[:, 0] + x[:, 1] + x[:, 2]))

    def primitive_gradient(self, x: np.ndarray):
        """Analytic gradients (see :meth:`NavierStokesManufacturedSolution.primitive_gradient`)."""
        grho, gvel, gp, _ = super().primitive_gradient(x)
        k = self.nut_frequency
        gn = np.repeat((k * self.nut_amplitude * np.cos(k * (x[:, 0] + x[:, 1] + x[:, 2])))[:, None], 3, axis=1)
        return grho, gvel, gp, gn

    def wall_distance(self, x: np.ndarray) -> np.ndarray:
        """Wall distance :math:`d = y + d_0`."""
        return x[:, 1] + self.wall_offset

    def viscous_flux(self, x: np.ndarray) -> np.ndarray:
        """Turbulent viscous flux :math:`F^v_j`, shape ``(n, 3, 6)``."""
        return viscous_flux_numpy(self.state(x), self.state_gradient(x), self.gas, self.mach, self.turbulence)

    def sa_source(self, x: np.ndarray) -> np.ndarray:
        """SA-neg source :math:`S_{SA}` of the exact solution, shape ``(n,)``."""
        U = self.state(x)
        T = GAMMA * (GAMMA - 1.0) * (U[:, 4] - 0.5 * np.sum(U[:, 1:4] ** 2, 1) / U[:, 0]) / U[:, 0]
        c_mu, _ = self.gas.coefficients(self.mach)
        return sa_source_numpy(U, self.state_gradient(x), self.wall_distance(x), self.gas.viscosity(T), c_mu,
                               self.turbulence.ft2, self.strain_gradient(x) if self.turbulence.rc else None)

    def strain_gradient(self, x: np.ndarray) -> np.ndarray:
        """:math:`\\partial_k S_{ij}` of the exact velocity (complex step), shape ``(n, 3, 3, 3)`` indexed ``[k, i, j]``."""
        x = np.asarray(x, dtype=np.float64)
        h = 1e-30
        out = np.empty((len(x), 3, 3, 3))
        for k in range(3):
            xc = x.astype(np.complex128)
            xc[:, k] += 1j * h
            gvel = self.primitive_gradient(xc)[1]  # [j, i] = d_j u_i
            out[:, k] = 0.5 * (gvel + np.swapaxes(gvel, -1, -2)).imag / h
        return out

    def source(self, x: np.ndarray) -> np.ndarray:
        """Source :math:`\\partial_j (F_j - F^v_j) - S_{SA}\\mathbf e_6`, shape ``(n, 6)``."""
        S = super().source(x)
        S[:, 5] -= self.sa_source(np.asarray(x, dtype=np.float64))
        return S


def rans_convergence_study(kind: str, ns=(4, 8), ms: RANSManufacturedSolution | None = None, perturb: float = 0.15,
                           settings=None, viscous_strong_residual: bool = True, device=None,
                           variables: str = "conservative"):
    """Grid-convergence study of the RANS discretization with a manufactured solution.

    Perturbed box meshes with strong Dirichlet conditions (the exact state),
    the analytic wall distance, solved with PTC from the uniform free stream.

    Parameters
    ----------
    kind : str
        Mesh kind.
    ns : sequence of int, optional
        Divisions per direction, coarse to fine.
    ms : RANSManufacturedSolution, optional
        Exact solution (default: Reynolds number 10 per unit length).
    perturb : float, optional
        Interior node perturbation.
    settings : rans_warp.solver.ptc.PTCSettings, optional
        Nonlinear solver controls.
    viscous_strong_residual : bool, optional
        Passed to the discretization.
    device : warp.context.Device or str, optional
        Device.
    variables : {"conservative", "primitive"}, optional
        Nodal unknowns (:attr:`~rans_warp.discretization.euler.EulerSettings.variables`).

    Returns
    -------
    rans_warp.verification.mms.ConvergenceResult
        Mesh sizes, :math:`L_2` errors of all six components (the last scaled
        by :math:`1/\\bar\\nu`) and PTC steps.

    Raises
    ------
    RuntimeError
        If a solve does not converge.
    """
    from rans_warp.discretization.euler import EulerSettings
    from rans_warp.discretization.rans import RANSDiscretization
    from rans_warp.mesh.generators import box_mesh
    from rans_warp.physics.gas import FreeStream
    from rans_warp.solver.ptc import PTCSettings, solve_ptc
    from rans_warp.verification.mms import ConvergenceResult

    ms = ms or RANSManufacturedSolution()
    settings = settings or PTCSettings(linear_tol=1e-6)
    result = ConvergenceResult(kind)
    scale = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0 / max(abs(ms.nut_mean), 1.0)])
    for n in ns:
        m = box_mesh(kind, n, perturb=perturb, seed=n)
        disc = RANSDiscretization(m, FreeStream(mach=ms.mach), ms.gas, ms.turbulence,
                                  {mk.name: "dirichlet" for mk in m.markers},
                                  EulerSettings(shock_capturing=False, variables=variables),
                                  viscous_strong_residual=viscous_strong_residual,
                                  wall_distance=ms.wall_distance(m.coords), device=device)
        Ue = ms.state(m.coords)
        disc.set_boundary_state(Ue)
        disc.set_source(ms.source)
        res = solve_ptc(disc, disc.freestream_state(), settings)
        if not res.converged:
            raise RuntimeError(f"RANS MMS solve did not converge ({kind}, n={n})")
        vol = disc.volumes.numpy()
        result.n.append(int(n))
        result.h.append(float((vol.sum() / m.n_nodes) ** (1.0 / 3.0)))
        result.errors.append(_l2(vol, (disc.conservative(res.U) - Ue) * scale))
        result.iterations.append(len(res.history))
    return result
