"""Implicit residual smoothing (IRS) of the pseudo-transient system.

After :cite:t:`ahrabi2020` (their Section 4.1, following
:cite:t:`kamenetskiy2014`). The pseudo-transient equations get an artificial
transient diffusion term

.. math::

   \\text{IRS}_i = c \\sum_e \\frac{h_e^2}{\\Delta t_e}
       \\int_{\\Omega_e} \\nabla N_i \\cdot \\nabla \\big(U_h^{n+1} - U_h^{n}\\big)\\, d\\Omega,

with :math:`F_{RS} = \\nabla U` (conservative variables, so that with
primitive unknowns :math:`\\delta U_j = M(Q_j)\\,\\delta Q_j`), the tuning
constant :math:`c` = 1 to 10, the local time step
:math:`\\Delta t_e = \\sigma \\times` the cell time scale, and the mesh length

.. math::

   h_e = \\Big(\\sum_j \\partial_i N_j\\, \\partial_i N_j\\Big)^{-1/2}

of their eq. 32, evaluated at the cell centroid. The term enters only the
Jacobian and the pseudo-transient residual of the line search; the steady
residual is untouched, so the converged solution does not change. It
vanishes as :math:`\\sigma \\to \\infty`. Rows replaced by strong boundary
conditions get no smoothing.

The element matrices :math:`h_e^2 K_e`, :math:`(K_e)_{ab} = \\int_e \\nabla N_a\\cdot\\nabla N_b`,
depend only on the geometry and are computed once.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import warp as wp
import warp.sparse as wps

from rans_warp.linalg.precond.staged import (
    StagedMatrix,
    add_to_block,
    block_index,
    block_overloads,
)
from rans_warp.mesh.reference import REFERENCE_CENTROID, quadrature, shape_gradients
from rans_warp.types import mat66d, vec6d

__all__ = ["ResidualSmoothing", "element_length", "element_stiffness"]


def element_stiffness(coords: np.ndarray, conn: np.ndarray, cell_type, degree: int = 2) -> np.ndarray:
    """Element stiffness matrices :math:`\\int_e \\nabla N_a \\cdot \\nabla N_b\\, d\\Omega`.

    Parameters
    ----------
    coords : numpy.ndarray
        Node coordinates ``(n_nodes, 3)``.
    conn : numpy.ndarray
        Connectivity ``(n_cells, n)`` of one cell type.
    cell_type : CellType
        The cell type.
    degree : int, optional
        Quadrature exactness degree.

    Returns
    -------
    numpy.ndarray
        ``(n_cells, n, n)``.
    """
    pts, w = quadrature(cell_type, degree)
    dN = shape_gradients(cell_type, pts)  # (nq, n, 3)
    X = coords[conn]  # (m, n, 3)
    J = np.einsum("mai,qaj->mqij", X, dN)
    G = np.einsum("mqji,qaj->mqai", np.linalg.inv(J), dN)  # physical gradients
    return np.einsum("q,mq,mqai,mqbi->mab", w, np.abs(np.linalg.det(J)), G, G)


def element_length(coords: np.ndarray, conn: np.ndarray, cell_type) -> np.ndarray:
    """Mesh length :math:`h_e = (\\sum_j |\\nabla N_j|^2)^{-1/2}` at the cell centroid (eq. 32 of :cite:t:`ahrabi2020`).

    Parameters
    ----------
    coords : numpy.ndarray
        Node coordinates ``(n_nodes, 3)``.
    conn : numpy.ndarray
        Connectivity ``(n_cells, n)`` of one cell type.
    cell_type : CellType
        The cell type.

    Returns
    -------
    numpy.ndarray
        ``(n_cells,)``.
    """
    dN = shape_gradients(cell_type, REFERENCE_CENTROID[cell_type])[0]  # (n, 3)
    X = coords[conn]
    J = np.einsum("mai,aj->mij", X, dN)
    G = np.einsum("mji,aj->mai", np.linalg.inv(J), dN)
    return 1.0 / np.sqrt(np.einsum("mai,mai->m", G, G))


@wp.kernel
def _irs_matrix_kernel(conn: wp.array2d(dtype=wp.int32), K: wp.array3d(dtype=wp.float64),
                       dt: wp.array(dtype=wp.float64), scale: wp.float64, mask: wp.array(dtype=vec6d),
                       Tm: wp.array(dtype=mat66d), use_tm: int, blocks: wp.array2d(dtype=wp.int32),
                       target: wp.array(dtype=wp.int32), values: wp.array(dtype=Any)):
    e, a, b = wp.tid()
    i = conn[e, a]
    s = scale * K[e, a, b] / dt[e]
    T = wp.identity(n=6, dtype=wp.float64)
    if use_tm != 0:
        T = Tm[conn[e, b]]
    blk = mat66d()
    for r in range(6):
        for c in range(6):
            blk[r, c] = s * mask[i][r] * T[r, c]
    add_to_block(values, block_index(target, blocks[e, a * conn.shape[1] + b]), blk)


block_overloads(_irs_matrix_kernel, "values")


@wp.kernel
def _irs_mv_kernel(conn: wp.array2d(dtype=wp.int32), K: wp.array3d(dtype=wp.float64), dt: wp.array(dtype=wp.float64),
                   scale: wp.float64, mask: wp.array(dtype=vec6d), Tm: wp.array(dtype=mat66d), use_tm: int,
                   x: wp.array(dtype=vec6d), out: wp.array(dtype=vec6d)):
    e, a = wp.tid()
    i = conn[e, a]
    acc = vec6d()
    for b in range(conn.shape[1]):
        j = conn[e, b]
        y = x[j]
        if use_tm != 0:
            y = Tm[j] * x[j]
        acc = acc + K[e, a, b] * y
    wp.atomic_add(out, i, (scale / dt[e]) * wp.cw_mul(mask[i], acc))


class ResidualSmoothing:
    """The IRS term of a discretization: matrix assembly and matrix-free product.

    Parameters
    ----------
    disc : EulerDiscretization
        Discretization (``mesh``, ``dmesh``, ``pattern``, ``device`` and the
        quadrature degree in ``settings.degree`` are used).
    coefficient : float
        Tuning constant :math:`c`.

    Raises
    ------
    ValueError
        For a negative coefficient.
    """

    def __init__(self, disc, coefficient: float):
        if coefficient < 0.0:
            raise ValueError("coefficient must be non-negative")
        self.coefficient = float(coefficient)
        self.device = disc.device
        self.pattern = disc.pattern
        degree = getattr(getattr(disc, "settings", None), "degree", 2)
        self.conn = dict(disc.dmesh.cells)
        self.K = {}
        for ct, conn in disc.mesh.cells.items():
            h = element_length(disc.mesh.coords, conn, ct)
            Ke = element_stiffness(disc.mesh.coords, conn, ct, degree) * (h**2)[:, None, None]
            self.K[ct] = wp.array(Ke, dtype=wp.float64, device=self.device)
        n = disc.mesh.n_nodes
        self._ones = wp.array(np.ones((n, 6)), dtype=vec6d, device=self.device)
        self._no_tm = wp.zeros(1, dtype=mat66d, device=self.device)

    def _args(self, mask, Tm):
        return (self._ones if mask is None else mask), (self._no_tm if Tm is None else Tm), int(Tm is not None)

    def add_matrix(self, A: wps.BsrMatrix | StagedMatrix, dt: dict, cfl: float, mask=None, Tm=None) -> None:
        """Add the IRS term to a Jacobian.

        Parameters
        ----------
        A : warp.sparse.BsrMatrix or StagedMatrix
            ``mat66d`` matrix on :attr:`pattern`, or a copy of one from
            :meth:`rans_warp.linalg.precond.Preconditioner.stage`.
        dt : dict of CellType to warp.array
            Cell time scales (``CellCoefficients.dt``).
        cfl : float
            CFL number :math:`\\sigma` (:math:`\\Delta t_e = \\sigma\\,dt_e`).
        mask : warp.array, optional
            ``vec6d`` row mask (0 in rows of strong boundary conditions).
        Tm : warp.array, optional
            :math:`M = \\partial U/\\partial Q` per node (primitive unknowns).
        """
        m, T, use = self._args(mask, Tm)
        target = A.target if isinstance(A, StagedMatrix) else None
        for ct, conn in self.conn.items():
            nv = conn.shape[1]
            wp.launch(_irs_matrix_kernel, dim=(conn.shape[0], nv, nv),
                      inputs=[conn, self.K[ct], dt[ct], wp.float64(self.coefficient / cfl), m, T, use,
                              self.pattern.element_blocks[ct], target], outputs=[A.values], device=self.device)

    def apply(self, x: wp.array, dt: dict, cfl: float, out: wp.array, mask=None, Tm=None) -> None:
        """Add the IRS term applied to ``x`` to ``out`` (same arguments as :meth:`add_matrix`).

        Parameters
        ----------
        x : warp.array
            ``vec6d`` vector (an update of the unknowns).
        dt : dict of CellType to warp.array
            Cell time scales.
        cfl : float
            CFL number.
        out : warp.array
            ``vec6d`` vector, incremented.
        mask, Tm : warp.array, optional
            As in :meth:`add_matrix`.
        """
        m, T, use = self._args(mask, Tm)
        for ct, conn in self.conn.items():
            wp.launch(_irs_mv_kernel, dim=conn.shape,
                      inputs=[conn, self.K[ct], dt[ct], wp.float64(self.coefficient / cfl), m, T, use, x],
                      outputs=[out], device=self.device)
