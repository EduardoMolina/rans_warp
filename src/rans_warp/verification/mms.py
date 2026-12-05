"""Method of manufactured solutions (MMS) for order-of-accuracy verification.

A smooth analytic field is chosen as the exact solution, the source term
that makes it satisfy the equations is derived analytically, and the
discretization error is measured on a sequence of refined meshes. The
observed order between meshes ``k-1`` and ``k`` is

.. math::

   p_k = \\frac{\\log(e_{k-1}/e_k)}{\\log(h_{k-1}/h_k)},

with the mesh size :math:`h = (V / N_{nodes})^{1/3}` and the discrete
:math:`L_2` error weighted by the lumped nodal volumes,

.. math::

   e = \\left(\\frac{\\sum_i V_i\\,(u_i - u(\\mathbf x_i))^2}{\\sum_i V_i}\\right)^{1/2}.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from rans_warp.discretization.scalar_supg import AdvectionDiffusion, ScalarSUPG
from rans_warp.mesh.generators import box_mesh
from rans_warp.mesh.geometry import nodal_volumes

__all__ = [
    "ConvergenceResult",
    "ManufacturedSolution",
    "advection_diffusion_source",
    "discrete_l2_error",
    "observed_orders",
    "scalar_convergence_study",
    "smooth_solution",
]


@dataclass(frozen=True)
class ManufacturedSolution:
    """An analytic scalar field with its derivatives.

    Attributes
    ----------
    u : callable
        ``u(x)`` for points ``x`` of shape ``(n, 3)``.
    grad : callable
        ``grad(x)`` of shape ``(n, 3)``.
    laplacian : callable
        ``laplacian(x)`` of shape ``(n,)``.
    """

    u: Callable[[np.ndarray], np.ndarray]
    grad: Callable[[np.ndarray], np.ndarray]
    laplacian: Callable[[np.ndarray], np.ndarray]


def smooth_solution(a: float = 1.3, b: float = 1.1, c: float = 0.6) -> ManufacturedSolution:
    """The field :math:`u = \\sin(a x + 0.7)\\cos(b y - 0.4)\\,e^{c z}`.

    Parameters
    ----------
    a, b, c : float, optional
        Wave numbers / growth rate.

    Returns
    -------
    ManufacturedSolution
        Field, gradient and Laplacian (:math:`\\Delta u = (c^2 - a^2 - b^2) u`).
    """

    def u(x):
        return np.sin(a * x[:, 0] + 0.7) * np.cos(b * x[:, 1] - 0.4) * np.exp(c * x[:, 2])

    def grad(x):
        sx, cx = np.sin(a * x[:, 0] + 0.7), np.cos(a * x[:, 0] + 0.7)
        sy, cy = np.sin(b * x[:, 1] - 0.4), np.cos(b * x[:, 1] - 0.4)
        ez = np.exp(c * x[:, 2])
        return np.stack([a * cx * cy * ez, -b * sx * sy * ez, c * sx * cy * ez], axis=1)

    def laplacian(x):
        return (c * c - a * a - b * b) * u(x)

    return ManufacturedSolution(u, grad, laplacian)


def advection_diffusion_source(ms: ManufacturedSolution, velocity, diffusivity: float):
    """Source :math:`f = \\mathbf a\\cdot\\nabla u - \\kappa\\Delta u` for a manufactured solution.

    Parameters
    ----------
    ms : ManufacturedSolution
        Exact solution.
    velocity : array_like
        Advection velocity :math:`\\mathbf a`.
    diffusivity : float
        Diffusivity :math:`\\kappa`.

    Returns
    -------
    callable
        ``f(x)`` for points of shape ``(n, 3)``.
    """
    a = np.asarray(velocity, dtype=np.float64)

    def f(x):
        return ms.grad(x) @ a - diffusivity * ms.laplacian(x)

    return f


def discrete_l2_error(u_h: np.ndarray, u_exact: np.ndarray, volumes: np.ndarray) -> float:
    """Volume-weighted discrete :math:`L_2` norm of the nodal error.

    Parameters
    ----------
    u_h, u_exact : numpy.ndarray
        Computed and exact nodal values.
    volumes : numpy.ndarray
        Lumped nodal volumes (weights).

    Returns
    -------
    float
        The error norm.
    """
    return float(np.sqrt(np.sum(volumes * (u_h - u_exact) ** 2) / np.sum(volumes)))


def observed_orders(h, errors) -> np.ndarray:
    """Observed orders of accuracy between consecutive meshes.

    Parameters
    ----------
    h, errors : array_like
        Mesh sizes and errors, coarse to fine.

    Returns
    -------
    numpy.ndarray
        ``len(h) - 1`` orders.
    """
    h, e = np.asarray(h, float), np.asarray(errors, float)
    return np.log(e[:-1] / e[1:]) / np.log(h[:-1] / h[1:])


@dataclass
class ConvergenceResult:
    """Result of a grid-convergence study.

    Attributes
    ----------
    kind : str
        Mesh kind.
    n : list of int
        Divisions per direction of each mesh.
    h : list of float
        Mesh sizes.
    errors : list of float
        Discrete :math:`L_2` errors.
    iterations : list of int
        Solver iterations per solve: GMRES iterations for linear problems,
        nonlinear (PTC) steps for nonlinear ones.
    """

    kind: str
    n: list[int] = field(default_factory=list)
    h: list[float] = field(default_factory=list)
    errors: list[float] = field(default_factory=list)
    iterations: list[int] = field(default_factory=list)

    @property
    def orders(self) -> np.ndarray:
        """numpy.ndarray: Observed orders between consecutive meshes."""
        return observed_orders(self.h, self.errors)


def scalar_convergence_study(
    kind: str,
    ns=(4, 8, 16),
    problem: AdvectionDiffusion | None = None,
    ms: ManufacturedSolution | None = None,
    perturb: float = 0.0,
    device=None,
) -> ConvergenceResult:
    """Run an MMS grid-convergence study for scalar advection-diffusion.

    Parameters
    ----------
    kind : str
        Mesh kind for :func:`~rans_warp.mesh.generators.box_mesh`.
    ns : sequence of int, optional
        Divisions per direction, coarse to fine.
    problem : AdvectionDiffusion, optional
        Problem (default: velocity (1, 0.6, 0.3), diffusivity 1e-3, SUPG,
        i.e. the advection-dominated regime).
    ms : ManufacturedSolution, optional
        Exact solution (default: :func:`smooth_solution`).
    perturb : float, optional
        Interior node perturbation (fraction of the spacing).
    device : warp.context.Device or str, optional
        Device.

    Returns
    -------
    ConvergenceResult
        Mesh sizes, errors and iteration counts.
    """
    problem = problem or AdvectionDiffusion(velocity=(1.0, 0.6, 0.3), diffusivity=1e-3)
    ms = ms or smooth_solution()
    f = advection_diffusion_source(ms, problem.velocity, problem.diffusivity)
    result = ConvergenceResult(kind)
    for n in ns:
        mesh = box_mesh(kind, n, perturb=perturb, seed=n)
        solver = ScalarSUPG(mesh, problem, device)
        u_h, info = solver.solve(ms.u, f)
        vol = nodal_volumes(solver.dmesh).numpy()
        result.n.append(int(n))
        result.h.append(float((vol.sum() / mesh.n_nodes) ** (1.0 / 3.0)))
        result.errors.append(discrete_l2_error(u_h, ms.u(mesh.coords), vol))
        result.iterations.append(info.iterations)
    return result
