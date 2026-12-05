"""SUPG finite elements for scalar advection-diffusion (milestone M2 prototype).

Problem: find :math:`u` such that

.. math::

   \\mathbf a \\cdot \\nabla u - \\kappa \\Delta u = f \\ \\text{in } \\Omega, \\qquad
   u = g \\ \\text{on the Dirichlet boundary},

with constant velocity :math:`\\mathbf a` and diffusivity :math:`\\kappa`.

Discretization (node-centered continuous P1 on mixed meshes):

.. math::

   R_i = \\sum_e \\int_{\\Omega_e} \\Big[ \\phi_i\\, \\mathbf a\\cdot\\nabla u_h
         + \\kappa\\, \\nabla\\phi_i\\cdot\\nabla u_h - \\phi_i f
         + \\tau_e\\, (\\mathbf a\\cdot\\nabla\\phi_i)\\,(\\mathbf a\\cdot\\nabla u_h - f) \\Big]\\, d\\Omega = 0.

The SUPG term uses the strong residual without the second-derivative term
:math:`\\kappa\\Delta u_h` (zero on tetrahedra, neglected on the other cells, as
is customary for linear elements). The stabilization parameter of each cell
is evaluated at the cell centroid,

.. math::

   \\tau_e^{-1} = \\sum_{k \\in e} \\left( |\\mathbf a\\cdot\\nabla\\phi_k| + \\kappa\\, \\nabla\\phi_k\\cdot\\nabla\\phi_k \\right),

the scalar form of the FUN3D-SFE definition. In one dimension and the
advective limit this gives :math:`\\tau = h / (2|a|)`.

This prototype exercises the full assembly path used later for the flow
equations: table-driven element kernels, the fixed sparsity pattern and its
element-to-block map, strong boundary conditions by row replacement and
Warp's GMRES.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import warp as wp
import warp.sparse as wps

from rans_warp.linalg.bsr_tools import apply_dirichlet_rows
from rans_warp.linalg.krylov import KrylovResult, solve_gmres
from rans_warp.mesh.connectivity import SparsityPattern, build_sparsity
from rans_warp.mesh.elements import CellType
from rans_warp.mesh.geometry import cell_jacobian, device_reference, quadrature_points
from rans_warp.mesh.mesh import UnstructuredMesh

__all__ = ["AdvectionDiffusion", "ScalarSUPG"]


@dataclass(frozen=True)
class AdvectionDiffusion:
    """Parameters of the scalar advection-diffusion problem.

    Attributes
    ----------
    velocity : tuple of float
        Constant advection velocity :math:`\\mathbf a`.
    diffusivity : float
        Constant diffusivity :math:`\\kappa \\ge 0`.
    stabilization : {"supg", "galerkin"}
        ``"galerkin"`` drops the SUPG term (for comparison).
    degree : int
        Quadrature exactness degree.
    """

    velocity: tuple[float, float, float] = (1.0, 0.0, 0.0)
    diffusivity: float = 0.0
    stabilization: str = "supg"
    degree: int = 2

    def __post_init__(self):
        if self.stabilization not in ("supg", "galerkin"):
            raise ValueError(f"stabilization must be 'supg' or 'galerkin', got {self.stabilization!r}")
        if self.diffusivity < 0:
            raise ValueError("diffusivity must be non-negative")


# ----------------------------------------------------------------------------
# Kernels
# ----------------------------------------------------------------------------
@wp.func
def _ref_grad(dN: wp.array3d(dtype=wp.float64), q: int, a: int) -> wp.vec3d:
    return wp.vec3d(dN[q, a, 0], dN[q, a, 1], dN[q, a, 2])


@wp.kernel
def _tau_kernel(
    coords: wp.array(dtype=wp.vec3d),
    conn: wp.array2d(dtype=wp.int32),
    dN_center: wp.array3d(dtype=wp.float64),
    adv: wp.vec3d,
    kappa: wp.float64,
    tau: wp.array(dtype=wp.float64),
):
    e = wp.tid()
    jinv_t = wp.transpose(wp.inverse(cell_jacobian(coords, conn, e, dN_center, 0)))
    s = wp.float64(0.0)
    for k in range(conn.shape[1]):
        g = jinv_t * _ref_grad(dN_center, 0, k)
        s += wp.abs(wp.dot(adv, g)) + kappa * wp.dot(g, g)
    if s > wp.float64(0.0):
        tau[e] = wp.float64(1.0) / s
    else:
        tau[e] = wp.float64(0.0)


@wp.kernel
def _matrix_kernel(
    coords: wp.array(dtype=wp.vec3d),
    conn: wp.array2d(dtype=wp.int32),
    weights: wp.array(dtype=wp.float64),
    N: wp.array2d(dtype=wp.float64),
    dN: wp.array3d(dtype=wp.float64),
    tau: wp.array(dtype=wp.float64),
    adv: wp.vec3d,
    kappa: wp.float64,
    blocks: wp.array2d(dtype=wp.int32),
    values: wp.array(dtype=wp.float64),
):
    e, a, b = wp.tid()
    acc = wp.float64(0.0)
    for q in range(weights.shape[0]):
        J = cell_jacobian(coords, conn, e, dN, q)
        jinv_t = wp.transpose(wp.inverse(J))
        ga = jinv_t * _ref_grad(dN, q, a)
        gb = jinv_t * _ref_grad(dN, q, b)
        adv_b = wp.dot(adv, gb)
        val = N[q, a] * adv_b + kappa * wp.dot(ga, gb) + tau[e] * wp.dot(adv, ga) * adv_b
        acc += weights[q] * wp.determinant(J) * val
    wp.atomic_add(values, blocks[e, a * conn.shape[1] + b], acc)


@wp.kernel
def _rhs_kernel(
    coords: wp.array(dtype=wp.vec3d),
    conn: wp.array2d(dtype=wp.int32),
    weights: wp.array(dtype=wp.float64),
    N: wp.array2d(dtype=wp.float64),
    dN: wp.array3d(dtype=wp.float64),
    tau: wp.array(dtype=wp.float64),
    adv: wp.vec3d,
    f: wp.array2d(dtype=wp.float64),
    rhs: wp.array(dtype=wp.float64),
):
    e, a = wp.tid()
    acc = wp.float64(0.0)
    for q in range(weights.shape[0]):
        J = cell_jacobian(coords, conn, e, dN, q)
        ga = wp.transpose(wp.inverse(J)) * _ref_grad(dN, q, a)
        acc += weights[q] * wp.determinant(J) * (N[q, a] + tau[e] * wp.dot(adv, ga)) * f[e, q]
    wp.atomic_add(rhs, conn[e, a], acc)


# ----------------------------------------------------------------------------
# Solver class
# ----------------------------------------------------------------------------
class ScalarSUPG:
    """Assembler and solver for scalar advection-diffusion on a mixed mesh.

    Parameters
    ----------
    mesh : UnstructuredMesh
        The mesh.
    problem : AdvectionDiffusion
        Problem parameters.
    device : warp.context.Device or str, optional
        Device for all arrays and kernels.

    Attributes
    ----------
    mesh : UnstructuredMesh
        Host mesh.
    dmesh : DeviceMesh
        Device mesh.
    pattern : SparsityPattern
        Matrix sparsity and element-to-block maps.
    problem : AdvectionDiffusion
        Problem parameters.
    """

    def __init__(self, mesh: UnstructuredMesh, problem: AdvectionDiffusion, device=None):
        self.mesh = mesh
        self.problem = problem
        self.dmesh = mesh.to_device(device)
        self.device = self.dmesh.device
        self.pattern: SparsityPattern = build_sparsity(self.dmesh)
        self._adv = wp.vec3d(*(float(v) for v in problem.velocity))
        self._kappa = wp.float64(problem.diffusivity)

    def tau(self) -> dict[CellType, wp.array]:
        """SUPG parameter of every cell (zeros for Galerkin).

        Returns
        -------
        dict of CellType to warp.array
            float64 array of shape ``(n_cells,)`` per cell type.
        """
        out = {}
        for ct, conn in self.dmesh.cells.items():
            t = wp.zeros(conn.shape[0], dtype=wp.float64, device=self.device)
            if self.problem.stabilization == "supg":
                ref = device_reference(ct, self.problem.degree, self.device)
                wp.launch(_tau_kernel, dim=conn.shape[0],
                          inputs=[self.dmesh.coords, conn, ref.dN_center, self._adv, self._kappa], outputs=[t],
                          device=self.device)
            out[ct] = t
        return out

    def assemble_matrix(self, tau: dict[CellType, wp.array] | None = None) -> wps.BsrMatrix:
        """Assemble the system matrix (without boundary conditions).

        Parameters
        ----------
        tau : dict of CellType to warp.array, optional
            Stabilization parameters (default: :meth:`tau`).

        Returns
        -------
        warp.sparse.BsrMatrix
            Scalar float64 matrix on :attr:`pattern`.
        """
        tau = self.tau() if tau is None else tau
        A = self.pattern.make_matrix(wp.float64)
        for ct, conn in self.dmesh.cells.items():
            ref = device_reference(ct, self.problem.degree, self.device)
            nv = conn.shape[1]
            wp.launch(
                _matrix_kernel, dim=(conn.shape[0], nv, nv),
                inputs=[self.dmesh.coords, conn, ref.weights, ref.N, ref.dN, tau[ct], self._adv, self._kappa,
                        self.pattern.element_blocks[ct]],
                outputs=[A.values], device=self.device,
            )
        return A

    def source_at_quadrature(self, f: Callable[[np.ndarray], np.ndarray]) -> dict[CellType, wp.array]:
        """Evaluate a source function at the quadrature points.

        Parameters
        ----------
        f : callable
            ``f(x) -> values`` for points ``x`` of shape ``(n, 3)``.

        Returns
        -------
        dict of CellType to warp.array
            float64 arrays of shape ``(n_cells, n_q)``.
        """
        out = {}
        for ct in self.dmesh.cells:
            xq = quadrature_points(self.dmesh, ct, self.problem.degree).numpy()
            vals = np.asarray(f(xq.reshape(-1, 3)), dtype=np.float64).reshape(xq.shape[:2])
            out[ct] = wp.array(vals, dtype=wp.float64, device=self.device)
        return out

    def assemble_rhs(self, source: dict[CellType, wp.array] | None, tau: dict[CellType, wp.array] | None = None) -> wp.array:
        """Assemble the right-hand side :math:`\\int (\\phi_i + \\tau\\,\\mathbf a\\cdot\\nabla\\phi_i)\\, f`.

        Parameters
        ----------
        source : dict of CellType to warp.array or None
            Source values at quadrature points (:meth:`source_at_quadrature`);
            ``None`` for :math:`f = 0`.
        tau : dict of CellType to warp.array, optional
            Stabilization parameters (default: :meth:`tau`).

        Returns
        -------
        warp.array
            float64 array of shape ``(n_nodes,)``.
        """
        rhs = wp.zeros(self.mesh.n_nodes, dtype=wp.float64, device=self.device)
        if source is None:
            return rhs
        tau = self.tau() if tau is None else tau
        for ct, conn in self.dmesh.cells.items():
            ref = device_reference(ct, self.problem.degree, self.device)
            wp.launch(
                _rhs_kernel, dim=(conn.shape[0], conn.shape[1]),
                inputs=[self.dmesh.coords, conn, ref.weights, ref.N, ref.dN, tau[ct], self._adv, source[ct]],
                outputs=[rhs], device=self.device,
            )
        return rhs

    def solve(
        self,
        dirichlet: Callable[[np.ndarray], np.ndarray],
        source: Callable[[np.ndarray], np.ndarray] | None = None,
        markers: list[str] | None = None,
        tol: float = 1e-12,
        restart: int = 30,
        maxiter: int = 5000,
    ) -> tuple[np.ndarray, KrylovResult]:
        """Assemble and solve the problem with Dirichlet conditions.

        Parameters
        ----------
        dirichlet : callable
            ``g(x)`` giving the prescribed value at boundary nodes ``x`` (n, 3).
        source : callable, optional
            ``f(x)`` evaluated at quadrature points; ``None`` for no source.
        markers : list of str, optional
            Markers carrying the Dirichlet condition (default: all).
        tol : float, optional
            Relative GMRES tolerance.
        restart : int, optional
            GMRES restart length.
        maxiter : int, optional
            Maximum GMRES iterations.

        Returns
        -------
        u : numpy.ndarray
            Nodal solution, shape ``(n_nodes,)``.
        result : KrylovResult
            Linear-solver convergence information.
        """
        tau = self.tau()
        A = self.assemble_matrix(tau)
        rhs = self.assemble_rhs(None if source is None else self.source_at_quadrature(source), tau)
        nodes = self.mesh.boundary_nodes(markers)
        apply_dirichlet_rows(A, rhs, nodes, dirichlet(self.mesh.coords[nodes]))
        x0 = np.zeros(self.mesh.n_nodes)
        x0[nodes] = dirichlet(self.mesh.coords[nodes])
        x = wp.array(x0, dtype=wp.float64, device=self.device)
        x, result = solve_gmres(A, rhs, x, tol=tol, restart=restart, maxiter=maxiter, precond="diag")
        return x.numpy(), result
