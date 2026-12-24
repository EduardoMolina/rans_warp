"""Linear solves of the linearized frequency domain, :math:`(J + sM)\\,\\hat X = \\hat b` with complex :math:`s`.

:math:`J` is the exact Jacobian of the steady residual and :math:`M` the mass matrix of the stabilized scheme
(:func:`rans_warp.discretization.unsteady.mass_matrix`). For an oscillation at the angular frequency :math:`\\omega`,
:math:`s = i\\omega`; other values describe growing and decaying motions, or the frequency that a time integration scheme
sees (:func:`rans_warp.solver.bdf2.bdf2_symbol`).

GMRES runs in complex arithmetic with real arrays. The preconditioner is a factorization of the *real* matrix
:math:`J + \\theta|s|M`, applied to the real and imaginary parts: one real factorization per frequency. The system written as a
real one of twice the size has the conjugate eigenvalues as well and needs more iterations.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from rans_warp.discretization.linearization import exact_jacobian
from rans_warp.discretization.unsteady import mass_matrix
from rans_warp.linalg.distributed import DistributedMatrix
from rans_warp.linalg.krylov import LOCAL_SPACE, ComplexSpace, ComplexVector, KrylovResult, fgmres_core
from rans_warp.solver.backend import make_backend
from rans_warp.solver.linearized import LinearizedSettings, add_scaled_matrix
from rans_warp.solver.newton import nodal_vector
from rans_warp.solver.ptc import _Scaling
from rans_warp.types import mat66d, vec6d

__all__ = ["FrequencySolver"]


@wp.kernel
def _complex_mv_kernel(
    offsets: wp.array(dtype=wp.int32),
    columns: wp.array(dtype=wp.int32),
    J: wp.array(dtype=mat66d),
    M: wp.array(dtype=mat66d),
    sr: wp.float64,
    si: wp.float64,
    xr: wp.array(dtype=vec6d),
    xi: wp.array(dtype=vec6d),
    yr: wp.array(dtype=vec6d),
    yi: wp.array(dtype=vec6d),
    alpha: wp.float64,
    beta: wp.float64,
    zr: wp.array(dtype=vec6d),
    zi: wp.array(dtype=vec6d),
):
    """``z = alpha (J + s M) x + beta y`` in one pass over the blocks."""
    i = wp.tid()
    tr = vec6d()
    ti = vec6d()
    for p in range(offsets[i], offsets[i + 1]):
        a = xr[columns[p]]
        b = xi[columns[p]]
        tr += J[p] * a + M[p] * (sr * a - si * b)
        ti += J[p] * b + M[p] * (sr * b + si * a)
    if beta == wp.float64(0.0):
        zr[i] = alpha * tr
        zi[i] = alpha * ti
    else:
        zr[i] = alpha * tr + beta * yr[i]
        zi[i] = alpha * ti + beta * yi[i]


class _Operator:
    """:math:`J + sM` on :class:`~rans_warp.linalg.krylov.ComplexVector` objects."""

    def __init__(self, J, M, s: complex):
        self.J, self.M, self.s = J, M, complex(s)

    def matvec(self, x, y, z, alpha: float, beta: float) -> None:
        J, M = self.J, self.M
        if isinstance(J, DistributedMatrix):
            lay = J.layout
            pieces = [(A, B, n, dev, *(v.parts[k] for v in (x.re, x.im, y.re, y.im, z.re, z.im)))
                      for k, (A, B, n, dev) in enumerate(zip(J.mats, M.mats, lay.n_owned, lay.devices))]
        else:
            pieces = [(J, M, J.nrow, J.device, x.re, x.im, y.re, y.im, z.re, z.im)]
        for A, B, n, dev, xr, xi, yr, yi, zr, zi in pieces:
            wp.launch(_complex_mv_kernel, dim=n,
                      inputs=[A.offsets, A.columns, A.values, B.values, wp.float64(self.s.real), wp.float64(self.s.imag),
                              xr, xi, yr, yi, wp.float64(alpha), wp.float64(beta)],
                      outputs=[zr, zi], device=dev)
        if isinstance(J, DistributedMatrix):
            z.re.exchange()
            z.im.exchange()


class _PartwisePreconditioner:
    """A real preconditioner on the real and imaginary parts."""

    def __init__(self, op):
        self.op = op

    def matvec(self, x, y, z, alpha: float, beta: float) -> None:
        self.op.matvec(x.re, y.re, z.re, alpha, beta)
        self.op.matvec(x.im, y.im, z.im, alpha, beta)


class FrequencySolver:
    """Solves :math:`(J + sM)\\,\\hat X = \\hat b` about one steady state.

    Parameters
    ----------
    disc : EulerDiscretization or DistributedDiscretization
        The flow discretization.
    U : warp.array or DistributedVector
        Converged steady state.
    settings : LinearizedSettings, optional
        Solver controls. A complex Krylov vector takes four nodal arrays with its preconditioned one.
    shift : float, optional
        :math:`\\theta` in the preconditioned matrix :math:`J + \\theta|s|M`.

    Raises
    ------
    ValueError
        If the exact Jacobian does not fit on the sparsity pattern (reconstructed viscous flux, SA rotation correction).
    """

    def __init__(self, disc, U, settings: LinearizedSettings | None = None, shift: float = 1.0):
        if shift < 0.0:
            raise ValueError("shift must be non-negative")
        self.disc, self.shift = disc, float(shift)
        self.settings = st = settings or LinearizedSettings()
        self._bk = make_backend(disc, U)
        self._scaling = _Scaling(st.turbulence_scale, self._bk, U)
        self._J, self._M = exact_jacobian(disc, U), mass_matrix(disc, U)
        self._scaling.matrix(self._J)
        self._scaling.matrix(self._M)
        self._pre, self._factored, self._op = None, None, None
        self._space = ComplexSpace(disc.layout if self._bk.distributed else LOCAL_SPACE)

    def _preconditioner(self, s: complex) -> _PartwisePreconditioner | None:
        size = self.shift * abs(s)
        if self._factored is None or self._factored != size:
            bk = self._bk
            P = self._J
            if size > 0.0:
                P = bk.make_matrix()
                bk.copy_values(P, self._J)
                add_scaled_matrix(bk, P, self._M, size)
            if self._pre is None:
                self._pre = bk.preconditioner(self.settings)
            self._op = self._pre.update(P)
            self._factored = size
        return None if self._op is None else _PartwisePreconditioner(self._op)

    def _vector(self, b: np.ndarray, scale) -> ComplexVector:
        parts = (nodal_vector(self.disc, np.ascontiguousarray(p)) for p in (b.real, b.imag))
        return ComplexVector(*(self._scaling.apply(p, scale, p) for p in parts))

    def solve(self, s: complex, b: np.ndarray, x: np.ndarray | None = None) -> tuple[np.ndarray, KrylovResult]:
        """Solve for one right-hand side.

        Parameters
        ----------
        s : complex
            Factor of the mass matrix, :math:`i\\omega` for harmonic motion.
        b : numpy.ndarray
            Real or complex right-hand side ``(n_nodes, 6)`` in global numbering.
        x : numpy.ndarray, optional
            First guess, for example the solution at a nearby frequency.

        Returns
        -------
        x : numpy.ndarray
            Complex solution ``(n_nodes, 6)``, in the unknowns of the discretization.
        result : KrylovResult
            Iterations and residual, in the scaled norm. The factorization of the last frequency is kept.
        """
        st, sc = self.settings, self._scaling
        b = np.asarray(b, dtype=complex)
        x = np.zeros_like(b) if x is None else np.asarray(x, dtype=complex)
        rhs = self._vector(b, sc.w)
        if s == 0 and not np.any(b.imag):  # a real system at half the cost
            real = sc.apply(nodal_vector(self.disc, np.ascontiguousarray(x.real)), sc.w, self._bk.empty_like(rhs.re))
            self._preconditioner(s)
            res = self._bk.gmres(self._J, rhs.re, real, self._op, st)
            return sc.apply(real, sc.d, real).numpy().astype(complex), res
        sol = self._vector(x, sc.w)
        res = fgmres_core(_Operator(self._J, self._M, s), rhs, sol, self._preconditioner(s), st.linear_tol, 0.0,
                          st.linear_restart, st.linear_maxiter, self._space)
        return sc.apply(sol.re, sc.d, sol.re).numpy() + 1j * sc.apply(sol.im, sc.d, sol.im).numpy(), res
