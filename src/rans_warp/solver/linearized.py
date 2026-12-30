"""Linear solves with the Jacobian and its transpose, without the time term.

The steady adjoint, the tangent sensitivities and the linearized frequency
domain need

.. math::

   J x = b, \\qquad J^T y = c, \\qquad J = \\partial R / \\partial U,

at a converged state, with the *exact* Jacobian: an approximate one would give
wrong sensitivities, not just a slower iteration. There is no pseudo-time term to help
the linear solver ("infinite CFL"), where ILU(0) is slow or stalls on RANS grids;
the default preconditioner is ILU(k) with one level of fill
(:mod:`rans_warp.linalg.precond.iluk`).

:class:`LinearizedSolver` holds the matrix and its transpose. The transposed
system is solved with the transposed matrix and its own factorization, so it
runs the kernels of the forward one. On partitioned meshes the transposed
matrix needs no communication if the partitions have two or more cell layers:
the rows of the first halo level are then complete, and they hold the blocks
:math:`J_{ji}^T` of the owned rows :math:`i` of the transpose.

If the exact Jacobian does not fit on the pattern (reconstructed viscous flux, SA
rotation correction), transposed products come from reverse mode
(:class:`~rans_warp.discretization.linearization.ResidualTape`, one device) and the
frozen-coefficient Jacobian is the preconditioner; :math:`J x = b` is then not
available.
"""

from __future__ import annotations

from dataclasses import dataclass

import warp as wp

from rans_warp.discretization.linearization import ResidualTape, exact_jacobian
from rans_warp.discretization.unsteady import mass_matrix
from rans_warp.linalg.bsr_tools import BlockTranspose
from rans_warp.linalg.distributed import DistributedMatrix, DistributedVector
from rans_warp.linalg.krylov import KrylovResult
from rans_warp.linalg.precond import KINDS, ORDERINGS, check_ilu_precision
from rans_warp.solver.backend import make_backend
from rans_warp.solver.ptc import _cw_scale_kernel, _Scaling
from rans_warp.types import mat66d, vec6d

__all__ = ["LinearizedSettings", "LinearizedSolver", "add_scaled_matrix"]


@wp.kernel
def _scaled_axpby_kernel(x: wp.array(dtype=vec6d), s: vec6d, y: wp.array(dtype=vec6d), alpha: wp.float64,
                         beta: wp.float64, out: wp.array(dtype=vec6d)):
    i = wp.tid()
    out[i] = alpha * wp.cw_mul(s, x[i]) + (beta * y[i] if beta != wp.float64(0.0) else vec6d())


@wp.kernel
def _add_scaled_kernel(a: wp.array(dtype=mat66d), s: wp.float64, b: wp.array(dtype=mat66d)):
    p = wp.tid()
    b[p] = b[p] + s * a[p]


def add_scaled_matrix(backend, A, B, scale: float) -> None:
    """:math:`A \\leftarrow A + s B` for two matrices on the pattern of the Jacobian.

    Parameters
    ----------
    backend : SerialBackend or DistributedBackend
        Backend of the discretization (:func:`rans_warp.solver.backend.make_backend`).
    A, B : warp.sparse.BsrMatrix or DistributedMatrix
        The matrices.
    scale : float
        The factor :math:`s`.
    """
    backend.launch(_add_scaled_kernel, [backend.values(B), wp.float64(scale)], [backend.values(A)], dim=backend.n_blocks(A))


@dataclass(frozen=True)
class LinearizedSettings:
    """Controls of :class:`LinearizedSolver`.

    Attributes
    ----------
    linear_tol : float
        Relative tolerance on the residual (in the norm of ``turbulence_scale``).
    linear_restart, linear_maxiter : int
        Krylov subspace size and maximum iterations. Each vector of the subspace takes
        a nodal array (two with ``"ilub"``); restarts can slow the convergence a lot.
    preconditioner : str
        One of :data:`rans_warp.linalg.precond.KINDS`.
    ilu_fill : int
        Level of fill of ``"iluk"``.
    ilu_ordering : str
        Order of elimination of ``"iluk"``, as in :class:`rans_warp.solver.ptc.PTCSettings`.
    ilu_precision : {"double", "single"}
        Precision of the stored factors, as :attr:`rans_warp.solver.ptc.PTCSettings.ilu_precision`.
    turbulence_scale : float
        Scale :math:`C` of the turbulence unknown, as
        :attr:`rans_warp.solver.ptc.PTCSettings.turbulence_scale`: the solver works on
        :math:`D^{-1} J D` with :math:`D = \\operatorname{diag}(1, 1, 1, 1, 1, C)`, or on its
        transpose. Right-hand sides and solutions are unscaled.
    schwarz_overlap : int
        Partitioned meshes: node levels of overlap of the additive-Schwarz preconditioner.
    ilu_sweeps, ilu_trisolve_sweeps, line_aspect, line_sweeps, ilub_sweeps, ilub_relaxation
        Options of the other preconditioners, as in :class:`rans_warp.solver.ptc.PTCSettings`.
    """

    linear_tol: float = 1e-8
    linear_restart: int = 200
    linear_maxiter: int = 1000
    preconditioner: str = "iluk"
    ilu_fill: int = 1
    ilu_precision: str = "double"
    turbulence_scale: float = 1.0
    schwarz_overlap: int = 1
    ilu_sweeps: int = 3
    ilu_trisolve_sweeps: int = 3
    line_aspect: float = 4.0
    line_sweeps: int = 1
    ilub_sweeps: int = 20
    ilub_relaxation: float = 0.4
    ilu_ordering: str = "mesh"

    def __post_init__(self):
        if self.preconditioner not in KINDS:
            raise ValueError(f"Unknown preconditioner {self.preconditioner!r}; choose from {sorted(KINDS)}")
        check_ilu_precision(self.preconditioner, self.ilu_precision)
        if not self.turbulence_scale > 0:
            raise ValueError("turbulence_scale must be positive")
        if self.ilu_fill < 0 or self.schwarz_overlap < 0:
            raise ValueError("ilu_fill and schwarz_overlap must be non-negative")
        if self.ilu_ordering not in ORDERINGS:
            raise ValueError(f"ilu_ordering must be one of {ORDERINGS}, got {self.ilu_ordering!r}")


class LinearizedSolver:
    """Solves :math:`J x = b` and :math:`J^T y = c` at one state.

    Parameters
    ----------
    disc : EulerDiscretization or DistributedDiscretization
        The flow discretization.
    U : warp.array or DistributedVector
        State the residual is linearized about (normally converged).
    settings : LinearizedSettings, optional
        Solver controls.
    shift : float, optional
        Solve with :math:`J + \\sigma M` instead, :math:`M` the unsteady mass matrix
        (:func:`rans_warp.discretization.unsteady.mass_matrix`): implicit time steps. Needs the exact matrix.

    Attributes
    ----------
    exact_matrix : bool
        Whether the Jacobian is assembled exactly; otherwise only transposed solves are
        available, with reverse-mode products.

    Notes
    -----
    The transposed matrix and each factorization are made on first use and kept, so further
    right-hand sides cost only Krylov iterations. Solving both systems keeps two matrices and
    two factorizations.
    """

    def __init__(self, disc, U, settings: LinearizedSettings | None = None, shift: float = 0.0):
        self.disc = disc
        self.settings = st = settings or LinearizedSettings()
        self._bk = make_backend(disc, U)
        self._scaling = _Scaling(st.turbulence_scale, self._bk, U)
        self._tape: ResidualTape | None = None
        try:
            self._A = exact_jacobian(disc, U)
            self.exact_matrix = True
        except ValueError:  # wider stencil than the pattern
            if self._bk.distributed or shift != 0.0:
                raise
            self.exact_matrix = False
            self._tape = ResidualTape(disc, U)
            self._A = disc.jacobian(U)
        if shift != 0.0:
            add_scaled_matrix(self._bk, self._A, mass_matrix(disc, U), shift)
        self._scaling.matrix(self._A)
        self._At = None
        self._M: dict[bool, object] = {}

    def release_forward(self) -> None:
        """Free the matrix and the factorization of :math:`J x = b`, for adjoint solves only.

        The transposed matrix is built first if needed. :meth:`solve` raises afterwards.
        """
        self._matrix(True)
        self._A = None
        self._M.pop(False, None)

    def _matrix(self, transposed: bool):
        if not transposed:
            if self._A is None:
                raise ValueError("the forward matrix was released")
            return self._A
        if self._At is None:
            if self._bk.distributed:
                pm = self.disc.layout.pmesh
                if len(pm.parts) > 1 and pm.overlap < 2:
                    raise ValueError("transposed solves need partitions with two or more cell layers (overlap >= 2)")
                self._At = DistributedMatrix([BlockTranspose(p)(A) for p, A in zip(self.disc.patterns, self._A.mats)],
                                             self.disc.layout)
            else:
                self._At = BlockTranspose(self.disc.pattern)(self._A)
        return self._At

    def _tape_operator(self):
        # D J^T D^{-1}, the transpose of the scaled matrix
        d, w = self._scaling.d, self._scaling.w
        t = self._bk.empty_like(self._tape.residual)

        def matvec(x, y, z, alpha, beta):
            wp.launch(_cw_scale_kernel, dim=len(t), inputs=[x, w], outputs=[t], device=t.device)
            self._tape.vjp(t, t)
            wp.launch(_scaled_axpby_kernel, dim=len(t),
                      inputs=[t, d, t if beta == 0.0 else y, wp.float64(alpha), wp.float64(beta)], outputs=[z],
                      device=t.device)

        return self._bk.operator(matvec)

    def prepare(self, transposed: bool = False) -> None:
        """Build the matrix and the preconditioner of one system now instead of at its first solve.

        Parameters
        ----------
        transposed : bool, optional
            The transposed system instead of the forward one.
        """
        A = self._matrix(transposed)
        if transposed not in self._M:
            self._M[transposed] = self._bk.preconditioner(self.settings).update(A)

    def _solve(self, b, x, transposed: bool):
        bk, sc = self._bk, self._scaling
        self.prepare(transposed)
        A = self._matrix(transposed)
        # forward: (D^-1 J D)(D^-1 x) = D^-1 b; transposed: (D J^T D^-1)(D y) = D c
        to_rhs, to_x = (sc.d, sc.w) if transposed else (sc.w, sc.d)
        rhs = bk.empty_like(b)
        sc.apply(b, to_rhs, rhs)
        if x is None:
            x = bk.zeros_like(b)
        else:
            sc.apply(x, to_rhs, x)
        op = self._tape_operator() if transposed and self._tape is not None else A
        res = bk.gmres(op, rhs, x, self._M[transposed], self.settings)
        sc.apply(x, to_x, x)
        return x, res

    def solve(self, b: wp.array | DistributedVector,
              x: wp.array | DistributedVector | None = None) -> tuple[wp.array | DistributedVector, KrylovResult]:
        """Solve :math:`J x = b`.

        Parameters
        ----------
        b : warp.array or DistributedVector
            Right-hand side, one ``vec6d`` per node (consistent on partitioned meshes).
        x : warp.array or DistributedVector, optional
            Initial guess, overwritten with the solution (zero if omitted).

        Returns
        -------
        x : warp.array or DistributedVector
            The solution.
        result : KrylovResult
            Iterations and residual, in the scaled norm; check
            :attr:`~rans_warp.linalg.krylov.KrylovResult.converged`.

        Raises
        ------
        ValueError
            If the exact Jacobian does not fit on the pattern (see :attr:`exact_matrix`).
        """
        if not self.exact_matrix:
            raise ValueError("J x = b needs the assembled exact Jacobian: set viscous_strong_residual = false and use "
                             "a turbulence model without RC")
        return self._solve(b, x, False)

    def solve_transpose(self, c: wp.array | DistributedVector, y: wp.array | DistributedVector | None = None
                        ) -> tuple[wp.array | DistributedVector, KrylovResult]:
        """Solve :math:`J^T y = c`.

        Parameters
        ----------
        c : warp.array or DistributedVector
            Right-hand side, one ``vec6d`` per node (consistent on partitioned meshes).
        y : warp.array or DistributedVector, optional
            Initial guess, overwritten with the solution (zero if omitted).

        Returns
        -------
        y : warp.array or DistributedVector
            The solution.
        result : KrylovResult
            Iterations and residual, in the scaled norm.

        Raises
        ------
        ValueError
            On partitions with a single cell layer.
        """
        return self._solve(c, y, True)
