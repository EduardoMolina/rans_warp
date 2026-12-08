"""Pseudo-transient continuation (PTC) Newton-Krylov solver for steady problems.

Each nonlinear step solves

.. math::

   \\Big(\\frac{V_i}{\\sigma\\,\\Delta t_i} I + \\frac{\\partial R}{\\partial U}\\Big)\\Delta U = -R(U),

with the lumped nodal volume :math:`V_i`, the local time-step scale
:math:`\\Delta t_i` of the discretization and the CFL number :math:`\\sigma`.
The CFL number follows switched evolution relaxation (SER,
:cite:t:`mulder1985`),

.. math::

   \\sigma_{n+1} = \\sigma_n \\min\\Big(\\big(\\|R_n\\| / \\|R_{n+1}\\|\\big)^{p},\\ g_{max}\\Big),

clipped to :math:`[\\sigma_{min}, \\sigma_{max}]`. While the residual is above
:attr:`PTCSettings.cfl_floor_above` times the initial one, the factor after a
clean step (full update, converged linear solve) is at least
:attr:`PTCSettings.cfl_growth_min`, so a residual that rises during a start-up
transient does not shrink the CFL number (which would only slow the transient
down); there the CFL number is cut only by the failures below. Closer to
convergence a rising residual means a poor Newton direction, and plain SER
applies. The update is under-relaxed
so that density and pressure change by at most a fraction of their value
(:attr:`PTCSettings.max_change`); a backtracking line search halves steps
that increase the residual too much: by default the steady residual
:math:`R(U + \\omega\\Delta U)`, or, with
:attr:`PTCSettings.line_search_residual` ``"unsteady"``, the residual of the
pseudo-transient system the Newton step solves,
:math:`V/(\\sigma\\Delta t)\\,M\\,\\omega\\Delta U + R(U + \\omega\\Delta U)`
(:cite:t:`ahrabi2020`), which may let the steady residual rise during a
transient. A step applied with relaxation :math:`\\omega < 1` multiplies the
CFL number by :math:`\\omega`, unless :math:`\\omega` is at least
:attr:`PTCSettings.cfl_omega_keep`: then the CFL number is held (as in
:cite:t:`ahrabi2020`, so that a limiter acting at a few nodes does not pin the
CFL number of the whole domain); a step whose
linear solve did not converge multiplies it by at most
:attr:`PTCSettings.cfl_linear_cut` (the preconditioner is too weak for that
CFL number); a rejected step cuts it by :attr:`PTCSettings.cfl_cut`.

The linear system is solved inexactly with GMRES. Far from convergence the
Jacobian is the assembled one, with the stabilization and shock-capturing
coefficients frozen. Once the residual has dropped by ``jfnk_below``, the
Krylov solver uses finite-difference Jacobian-vector products of the full
residual (coefficients re-evaluated, :cite:t:`knoll2004`) with the assembled
matrix as preconditioner, which restores Newton convergence when the
coefficients depend strongly on the state (shock capturing). If that linear
solve fails, or its step is rejected by the line search (the full residual
can be non-smooth, e.g. the shock-capturing viscosity, so a finite-difference
Newton direction is not always a descent direction), the step is retried
with the assembled Jacobian before the CFL number is cut.

The discretization must provide ``coefficients(U)``, ``residual(U, coeffs,
out)``, ``jacobian(U, coeffs, out)``, ``nodal_time_scale(coeffs)``,
``volumes``, ``pattern`` and ``device`` (see
:class:`rans_warp.discretization.euler.EulerDiscretization`), and optionally
``pseudo_time_mask``: a ``vec6d`` array with 0 for equations replaced by
strong boundary conditions (they get no pseudo-time term) and 1 elsewhere.

With primitive unknowns :math:`Q` (``disc.variables == "primitive"``), the
pseudo-time term is :math:`V_i/(\\sigma\\Delta t_i)\\, M(Q_i)\\,\\delta Q_i`
with :math:`M = \\partial U/\\partial Q` (``disc.time_matrix``), so that the
step sizes mean the same as with conservative unknowns; the update limiter and
the admissibility test act on :math:`p` and :math:`T` directly.

With :attr:`PTCSettings.turbulence_scale` :math:`C \\ne 1` the turbulence
unknown is replaced by :math:`\\eta = \\tilde\\nu/C` (:math:`\\rho\\tilde\\nu/C`
with conservative unknowns) and its residual is divided by :math:`C`, as in
FUN3D's stabilized finite elements :cite:p:`anderson2018`: the Newton system
becomes :math:`D^{-1} J D\\,\\delta\\hat X = -D^{-1}R` with
:math:`D = \\operatorname{diag}(1, 1, 1, 1, 1, C)`. With an exact linear solve
the Newton direction is unchanged (and block ILU(0) is invariant under this
scaling), but every residual norm (CFL control, line search, convergence
test, GMRES tolerance) weights the turbulence equation by :math:`1/C`, and
the reported residuals are these scaled norms.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import warp as wp
from warp.optim.linear import LinearOperator
from warp.utils import array_inner

from rans_warp.linalg.krylov import KrylovResult, solve_gmres
from rans_warp.linalg.precond import KINDS as PRECONDITIONERS
from rans_warp.linalg.precond import Preconditioner
from rans_warp.physics.inviscid import GAMMA1
from rans_warp.types import mat66d, vec6d

__all__ = ["PTCResult", "PTCSettings", "PTCStep", "next_cfl", "solve_ptc"]


@dataclass(frozen=True)
class PTCSettings:
    """Controls of the PTC Newton-Krylov solver.

    Attributes
    ----------
    cfl_initial, cfl_min, cfl_max : float
        Initial CFL number and its bounds.
    ser_exponent : float
        Exponent :math:`p` of the SER law.
    cfl_growth_max : float
        Largest CFL increase factor per step :math:`g_{max}`.
    cfl_growth_min : float
        Smallest CFL factor after a clean step (relaxation 1, converged linear
        solve) while the residual is above ``cfl_floor_above`` times the
        initial one. ``1`` holds the CFL number while the residual rises during
        a transient, a value above 1 ramps it; ``0`` is plain SER.
    cfl_floor_above : float
        Relative residual below which ``cfl_growth_min`` no longer applies.
    cfl_cut : float
        CFL reduction factor after a rejected step.
    cfl_linear_cut : float
        Largest CFL factor after a step whose linear solve did not converge
        (the preconditioner is too weak for that CFL number).
    cfl_omega_keep : float
        Relaxation from which a limited or backtracked step (:math:`\\omega < 1`)
        holds the CFL number (or lowers it by the SER factor if that is below 1)
        instead of multiplying it by :math:`\\omega` (:math:`\\omega_{min}` of
        :cite:t:`ahrabi2020`, e.g. 0.1 to 0.25); the default 1 always multiplies.
    max_iterations : int
        Maximum number of nonlinear steps.
    rel_tol, abs_tol : float
        Converged when :math:`\\|R\\| \\le \\max(\\text{rel\\_tol}\\,\\|R_0\\|, \\text{abs\\_tol})`.
    max_change : float
        Largest relative change of density and pressure in one step.
    ls_growth : float
        A step is accepted if the line-search residual norm grows by at most this factor.
    line_search_residual : {"steady", "unsteady"}
        Residual tested by the line search: the steady residual
        :math:`R(U + \\omega\\Delta U)`, or the pseudo-transient one
        :math:`V/(\\sigma\\Delta t)\\,M\\,\\omega\\Delta U + R(U + \\omega\\Delta U)`
        (equal to the steady one at :math:`\\omega = 0`). The CFL law always
        uses the steady residual.
    max_backtracks : int
        Halvings of the step before it is rejected.
    linear_tol : float
        Relative tolerance of GMRES.
    linear_restart, linear_maxiter : int
        GMRES restart length and iteration limit.
    preconditioner : str
        Preconditioner built from the assembled matrix, one of
        :data:`rans_warp.linalg.precond.KINDS` (``"ilu0"``: block ILU(0);
        ``"ilu0_iterative"``: its GPU-oriented variant; ``"line"``,
        ``"line_gs"``: line Jacobi and line Gauss-Seidel;
        ``"block_jacobi_direct"``: inverse diagonal blocks).
    ilu_sweeps, ilu_trisolve_sweeps : int
        Factorization sweeps and Jacobi sweeps per triangular solve of
        ``"ilu0_iterative"``.
    line_aspect : float
        Anisotropy threshold of the line construction (``"line"``, ``"line_gs"``).
    line_sweeps : int
        Symmetric sweeps per application of ``"line_gs"``.
    jfnk : bool
        Use matrix-free Jacobian-vector products of the full residual once the
        residual has dropped below ``jfnk_below`` times the initial one.
    jfnk_below : float
        Relative residual at which JFNK takes over from the assembled Jacobian.
    turbulence_scale : float
        Scale :math:`C` of the turbulence unknown, :math:`\\tilde\\nu = C\\eta`;
        the turbulence residual counts :math:`1/C` times in every norm
        (FUN3D uses 100 to 1000 for RANS). ``1`` leaves the system unscaled.
    verbose : bool
        Print one line per step.
    """

    cfl_initial: float = 10.0
    cfl_min: float = 0.1
    cfl_max: float = 1.0e8
    ser_exponent: float = 1.0
    cfl_growth_max: float = 10.0
    cfl_growth_min: float = 1.0
    cfl_floor_above: float = 1.0e-2
    cfl_cut: float = 0.1
    cfl_linear_cut: float = 0.5
    cfl_omega_keep: float = 1.0
    max_iterations: int = 200
    rel_tol: float = 1.0e-10
    abs_tol: float = 1.0e-13
    max_change: float = 0.2
    ls_growth: float = 1.2
    line_search_residual: str = "steady"
    max_backtracks: int = 3
    linear_tol: float = 1.0e-3
    linear_restart: int = 30
    linear_maxiter: int = 300
    preconditioner: str = "ilu0"
    ilu_sweeps: int = 3
    ilu_trisolve_sweeps: int = 3
    line_aspect: float = 4.0
    line_sweeps: int = 1
    jfnk: bool = True
    jfnk_below: float = 1.0e-3
    turbulence_scale: float = 1.0
    verbose: bool = False

    def __post_init__(self):
        if self.preconditioner not in PRECONDITIONERS:
            raise ValueError(f"Unknown preconditioner {self.preconditioner!r}; choose from {sorted(PRECONDITIONERS)}")
        if not self.turbulence_scale > 0:
            raise ValueError("turbulence_scale must be positive")
        if self.line_search_residual not in ("steady", "unsteady"):
            raise ValueError(f"line_search_residual must be 'steady' or 'unsteady', got {self.line_search_residual!r}")
        if not 0.0 <= self.cfl_omega_keep <= 1.0:
            raise ValueError("cfl_omega_keep must be in [0, 1]")


@dataclass
class PTCStep:
    """Record of one nonlinear step.

    Attributes
    ----------
    iteration : int
        Step number (1-based).
    residual : float
        Residual norm after the step (or of the current state if rejected).
    cfl : float
        CFL number used.
    relaxation : float
        Fraction of the Newton update applied (0 if rejected).
    linear : KrylovResult
        Linear-solver outcome.
    seconds : float
        Wall time of the step.
    operator : str
        Krylov operator of the last attempt: ``"jfnk"`` or ``"assembled"``
        (a JFNK step that failed is retried with the assembled Jacobian).
    extra : dict of str to float
        Values recorded by the ``callback`` of :func:`solve_ptc` (e.g. force coefficients).
    """

    iteration: int
    residual: float
    cfl: float
    relaxation: float
    linear: KrylovResult
    seconds: float
    operator: str = "assembled"
    extra: dict = field(default_factory=dict)


@dataclass
class PTCResult:
    """Outcome of :func:`solve_ptc`.

    Attributes
    ----------
    U : warp.array
        Final state.
    converged : bool
        Whether the tolerance was met.
    initial_residual : float
        :math:`\\|R(U_0)\\|`.
    history : list of PTCStep
        One record per step.
    """

    U: wp.array
    converged: bool
    initial_residual: float
    history: list[PTCStep] = field(default_factory=list)

    @property
    def residual(self) -> float:
        """float: Final residual norm."""
        return self.history[-1].residual if self.history else self.initial_residual


# ----------------------------------------------------------------------------
# Kernels
# ----------------------------------------------------------------------------
@wp.kernel
def _add_pseudo_time_kernel(diag: wp.array(dtype=wp.int32), vol: wp.array(dtype=wp.float64),
                            dts: wp.array(dtype=wp.float64), inv_cfl: wp.float64, values: wp.array(dtype=mat66d)):
    i = wp.tid()
    values[diag[i]] = values[diag[i]] + (vol[i] * inv_cfl / dts[i]) * wp.identity(n=6, dtype=wp.float64)


@wp.kernel
def _pseudo_time_mv_kernel(vol: wp.array(dtype=wp.float64), dts: wp.array(dtype=wp.float64), inv_cfl: wp.float64,
                           x: wp.array(dtype=vec6d), out: wp.array(dtype=vec6d)):
    i = wp.tid()
    out[i] = out[i] + (vol[i] * inv_cfl / dts[i]) * x[i]


@wp.kernel
def _add_pseudo_time_masked_kernel(diag: wp.array(dtype=wp.int32), vol: wp.array(dtype=wp.float64),
                                   dts: wp.array(dtype=wp.float64), inv_cfl: wp.float64,
                                   mask: wp.array(dtype=vec6d), values: wp.array(dtype=mat66d)):
    i = wp.tid()
    s = vol[i] * inv_cfl / dts[i]
    b = values[diag[i]]
    for c in range(6):
        b[c, c] = b[c, c] + s * mask[i][c]
    values[diag[i]] = b


@wp.kernel
def _pseudo_time_mv_masked_kernel(vol: wp.array(dtype=wp.float64), dts: wp.array(dtype=wp.float64),
                                  inv_cfl: wp.float64, mask: wp.array(dtype=vec6d), x: wp.array(dtype=vec6d),
                                  out: wp.array(dtype=vec6d)):
    i = wp.tid()
    out[i] = out[i] + (vol[i] * inv_cfl / dts[i]) * wp.cw_mul(mask[i], x[i])


@wp.kernel
def _add_pseudo_time_matrix_kernel(diag: wp.array(dtype=wp.int32), vol: wp.array(dtype=wp.float64),
                                   dts: wp.array(dtype=wp.float64), inv_cfl: wp.float64,
                                   mask: wp.array(dtype=vec6d), Tm: wp.array(dtype=mat66d),
                                   values: wp.array(dtype=mat66d)):
    i = wp.tid()
    s = vol[i] * inv_cfl / dts[i]
    b = values[diag[i]]
    T = Tm[i]
    for r in range(6):
        for c in range(6):
            b[r, c] = b[r, c] + s * mask[i][r] * T[r, c]
    values[diag[i]] = b


@wp.kernel
def _pseudo_time_mv_matrix_kernel(vol: wp.array(dtype=wp.float64), dts: wp.array(dtype=wp.float64),
                                  inv_cfl: wp.float64, mask: wp.array(dtype=vec6d), Tm: wp.array(dtype=mat66d),
                                  x: wp.array(dtype=vec6d), out: wp.array(dtype=vec6d)):
    i = wp.tid()
    out[i] = out[i] + (vol[i] * inv_cfl / dts[i]) * wp.cw_mul(mask[i], Tm[i] * x[i])


@wp.func
def _pressure(U: vec6d) -> wp.float64:
    m = wp.vec3d(U[1], U[2], U[3])
    return GAMMA1 * (U[4] - wp.float64(0.5) * wp.dot(m, m) / U[0])


@wp.kernel
def _limit_kernel(U: wp.array(dtype=vec6d), dU: wp.array(dtype=vec6d), frac: wp.float64, vs: int,
                  omega: wp.array(dtype=wp.float64)):
    i = wp.tid()
    u = U[i]
    d = dU[i]
    w = wp.float64(1.0)
    if vs != 0:  # primitive unknowns: limit the relative decrease of p and T
        if d[0] < wp.float64(0.0):
            w = wp.min(w, -frac * u[0] / d[0])
        if d[4] < wp.float64(0.0):
            w = wp.min(w, -frac * u[4] / d[4])
        wp.atomic_min(omega, 0, w)
        return
    if d[0] < wp.float64(0.0):
        w = wp.min(w, -frac * u[0] / d[0])
    # linearized pressure change: dp = (gamma-1)(dE - u.dm + |u|^2/2 drho)
    vel = wp.vec3d(u[1], u[2], u[3]) / u[0]
    dp = GAMMA1 * (d[4] - wp.dot(vel, wp.vec3d(d[1], d[2], d[3])) + wp.float64(0.5) * wp.dot(vel, vel) * d[0])
    if dp < wp.float64(0.0):
        w = wp.min(w, -frac * _pressure(u) / dp)
    wp.atomic_min(omega, 0, w)


@wp.kernel
def _axpy_state_kernel(U: wp.array(dtype=vec6d), dU: wp.array(dtype=vec6d), omega: wp.float64, vs: int,
                       out: wp.array(dtype=vec6d), bad: wp.array(dtype=wp.int32)):
    i = wp.tid()
    v = U[i] + omega * dU[i]
    out[i] = v
    if vs != 0:  # primitive unknowns: positive pressure and temperature
        if not (v[0] > wp.float64(0.0)) or not (v[4] > wp.float64(0.0)):
            wp.atomic_add(bad, 0, 1)
    elif not (v[0] > wp.float64(0.0)) or not (_pressure(v) > wp.float64(0.0)):
        wp.atomic_add(bad, 0, 1)


@wp.kernel
def _scaled_sum_kernel(a: wp.array(dtype=vec6d), b: wp.array(dtype=vec6d), alpha: wp.float64, beta: wp.float64,
                       out: wp.array(dtype=vec6d)):
    i = wp.tid()
    out[i] = alpha * a[i] + beta * b[i]


@wp.kernel
def _cw_scale_kernel(x: wp.array(dtype=vec6d), s: vec6d, out: wp.array(dtype=vec6d)):
    i = wp.tid()
    out[i] = wp.cw_mul(s, x[i])


@wp.kernel
def _similarity_scale_kernel(values: wp.array(dtype=mat66d), d: vec6d):
    """B <- D^{-1} B D for every block."""
    k = wp.tid()
    B = values[k]
    for r in range(6):
        for c in range(6):
            B[r, c] = B[r, c] * d[c] / d[r]
    values[k] = B


def _add_pseudo_time(disc, dts: wp.array, cfl: float, mask, Tm, x: wp.array, out: wp.array, n: int, dev) -> None:
    """:math:`out \\mathrel{+}= V/(\\sigma\\Delta t)\\,M x` (masked; :math:`M = I` with conservative unknowns)."""
    if Tm is not None:
        wp.launch(_pseudo_time_mv_matrix_kernel, dim=n,
                  inputs=[disc.volumes, dts, wp.float64(1.0 / cfl), mask, Tm, x], outputs=[out], device=dev)
    elif mask is None:
        wp.launch(_pseudo_time_mv_kernel, dim=n, inputs=[disc.volumes, dts, wp.float64(1.0 / cfl), x],
                  outputs=[out], device=dev)
    else:
        wp.launch(_pseudo_time_mv_masked_kernel, dim=n, inputs=[disc.volumes, dts, wp.float64(1.0 / cfl), mask, x],
                  outputs=[out], device=dev)


def _norm(R: wp.array) -> float:
    return math.sqrt(float(array_inner(R, R)))


class _Scaling:
    """Diagonal scaling :math:`D = \\operatorname{diag}(1, 1, 1, 1, 1, C)` of the turbulence unknown."""

    def __init__(self, scale: float, n: int, dev):
        self.active = scale != 1.0
        self.d = vec6d(1.0, 1.0, 1.0, 1.0, 1.0, scale)
        self.w = vec6d(1.0, 1.0, 1.0, 1.0, 1.0, 1.0 / scale)
        self.n = n
        self.dev = dev
        self._tmp = wp.empty(n, dtype=vec6d, device=dev) if self.active else None

    def apply(self, x: wp.array, s: vec6d, out: wp.array) -> wp.array:
        wp.launch(_cw_scale_kernel, dim=self.n, inputs=[x, s], outputs=[out], device=self.dev)
        return out

    def norm(self, R: wp.array) -> float:
        """Norm of :math:`D^{-1}R`."""
        if not self.active:
            return _norm(R)
        return _norm(self.apply(R, self.w, self._tmp))

    def matrix(self, A) -> None:
        """:math:`A \\leftarrow D^{-1} A D` in place."""
        if self.active:
            wp.launch(_similarity_scale_kernel, dim=A.values.shape[0], inputs=[A.values, self.d], device=self.dev)


# ----------------------------------------------------------------------------
# Solver
# ----------------------------------------------------------------------------
def next_cfl(settings: PTCSettings, cfl: float, r_old: float, r_new: float | None, omega: float,
             linear_converged: bool, r_initial: float) -> float:
    """CFL number for the next step.

    Parameters
    ----------
    settings : PTCSettings
        Solver controls (SER exponent, growth bounds, cut factors, CFL bounds).
    cfl : float
        CFL number of the step just taken.
    r_old, r_new : float
        Residual norms before and after the step; ``r_new = None`` for a rejected step.
    omega : float
        Relaxation applied to the Newton update.
    linear_converged : bool
        Whether the linear solve met its tolerance.
    r_initial : float
        Initial residual norm (selects the transient phase, see
        :attr:`PTCSettings.cfl_floor_above`).

    Returns
    -------
    float
        The new CFL number, clipped to ``[cfl_min, cfl_max]``.
    """
    st = settings
    if r_new is None:  # rejected step
        return max(cfl * st.cfl_cut, st.cfl_min)
    factor = min((r_old / r_new) ** st.ser_exponent if r_new > 0 else st.cfl_growth_max, st.cfl_growth_max)
    if r_old > st.cfl_floor_above * r_initial:
        factor = max(factor, st.cfl_growth_min)
    if omega < 1.0:  # the update had to be limited or backtracked
        # a large enough relaxation holds the CFL number; a small one means it was too large
        factor = min(factor, 1.0) if omega >= st.cfl_omega_keep else omega
    if not linear_converged:
        factor = min(factor, st.cfl_linear_cut)
    return min(max(cfl * factor, st.cfl_min), st.cfl_max)


def solve_ptc(disc, U0: wp.array, settings: PTCSettings | None = None, callback=None) -> PTCResult:
    """Drive the steady residual of a discretization to zero with PTC Newton-Krylov.

    Parameters
    ----------
    disc : EulerDiscretization
        The discretization (see the module description for the interface).
    U0 : warp.array
        Initial state (``vec6d`` per node); not modified.
    settings : PTCSettings, optional
        Solver controls.
    callback : callable, optional
        ``callback(iteration, U) -> dict or None`` after every step; a returned
        dict is stored in :attr:`PTCStep.extra` (and printed when verbose).

    Returns
    -------
    PTCResult
        Final state, convergence flag and history.
    """
    st = settings or PTCSettings()
    dev = disc.device
    n = U0.shape[0]
    U = wp.clone(U0)
    Ut = wp.empty_like(U)
    R = wp.empty_like(U)
    Rt = wp.empty_like(U)
    rhs = wp.empty_like(U)
    dU = wp.zeros_like(U)
    omega_arr = wp.empty(1, dtype=wp.float64, device=dev)
    bad = wp.empty(1, dtype=wp.int32, device=dev)
    unsteady = st.line_search_residual == "unsteady"
    Pt = wp.empty_like(U) if unsteady else None  # pseudo-time term of the update, V/(sigma dt) M dU
    Rs = wp.empty_like(U) if unsteady else None  # pseudo-transient residual of a trial step
    diag = disc.pattern.diagonal_blocks()
    A = disc.pattern.make_matrix(mat66d)
    mask = getattr(disc, "pseudo_time_mask", None)
    vs = _variable_set(disc)
    if vs and mask is None:
        mask = wp.array(np.ones((n, 6)), dtype=vec6d, device=dev)
    precond = Preconditioner(st.preconditioner, disc.pattern, st.ilu_sweeps, st.ilu_trisolve_sweeps,
                             coords=disc.mesh.coords if st.preconditioner.startswith("line") else None,
                             line_aspect=st.line_aspect, line_sweeps=st.line_sweeps)

    scaling = _Scaling(st.turbulence_scale, n, dev)
    coeffs = disc.coefficients(U)
    disc.residual(U, coeffs, out=R)
    r = scaling.norm(R)
    result = PTCResult(U, False, r)
    target = max(st.rel_tol * r, st.abs_tol)
    cfl = st.cfl_initial
    if st.verbose:
        print(f"{'iter':>5} {'residual':>12} {'cfl':>10} {'omega':>6} {'lin its':>7} {'lin res':>9}")
        print(f"{0:5d} {r:12.4e}")

    for it in range(1, st.max_iterations + 1):
        if r <= target:
            result.converged = True
            break
        t0 = time.perf_counter()
        dts = disc.nodal_time_scale(coeffs)
        Tm = disc.time_matrix(U) if vs else None
        disc.jacobian(U, coeffs, out=A)
        if Tm is not None:
            wp.launch(_add_pseudo_time_matrix_kernel, dim=n,
                      inputs=[diag, disc.volumes, dts, wp.float64(1.0 / cfl), mask, Tm], outputs=[A.values],
                      device=dev)
        elif mask is None:
            wp.launch(_add_pseudo_time_kernel, dim=n, inputs=[diag, disc.volumes, dts, wp.float64(1.0 / cfl)],
                      outputs=[A.values], device=dev)
        else:  # no pseudo-time term in equations replaced by strong boundary conditions
            wp.launch(_add_pseudo_time_masked_kernel, dim=n,
                      inputs=[diag, disc.volumes, dts, wp.float64(1.0 / cfl), mask], outputs=[A.values], device=dev)
        scaling.matrix(A)
        wp.launch(_scaled_sum_kernel, dim=n, inputs=[R, R, wp.float64(-1.0), wp.float64(0.0)], outputs=[rhs],
                  device=dev)
        if scaling.active:
            scaling.apply(rhs, scaling.w, rhs)
        dU.zero_()
        M = precond.update(A)
        use_jfnk = st.jfnk and r <= st.jfnk_below * result.initial_residual
        accepted = False
        for attempt in ("jfnk", "assembled"):
            if attempt == "jfnk":
                if not use_jfnk:
                    continue
                op = _jfnk_operator(disc, U, R, dts, cfl, n, dev, mask, Tm, scaling)
                dU.zero_()
                _, lin = solve_gmres(op, rhs, dU, tol=st.linear_tol, restart=st.linear_restart,
                                     maxiter=st.linear_maxiter, precond=M)
                if not lin.converged:  # e.g. non-smooth coefficients: fall back to the assembled Jacobian
                    continue
            else:
                dU.zero_()
                _, lin = solve_gmres(A, rhs, dU, tol=st.linear_tol, restart=st.linear_restart,
                                     maxiter=st.linear_maxiter, precond=M)
            if scaling.active:  # back to the unscaled unknowns: dU = D dU_hat
                scaling.apply(dU, scaling.d, dU)
            if unsteady:
                Pt.zero_()
                _add_pseudo_time(disc, dts, cfl, mask, Tm, dU, Pt, n, dev)
            accepted, omega, rt, coeffs_t = _line_search(disc, st, U, dU, r, Ut, Rt, omega_arr, bad, n, dev, vs,
                                                         scaling.norm, Pt, Rs)
            if accepted:
                break
            # a rejected JFNK step is retried with the assembled Jacobian before the CFL number is cut

        if accepted:
            new_cfl = next_cfl(st, cfl, r, rt, omega, lin.converged, result.initial_residual)
            U, Ut = Ut, U
            R, Rt = Rt, R
            coeffs, r = coeffs_t, rt
        else:
            omega = 0.0
            new_cfl = next_cfl(st, cfl, r, None, 0.0, lin.converged, result.initial_residual)
        step = PTCStep(it, r, cfl, omega, lin, time.perf_counter() - t0, attempt)
        if callback is not None:
            step.extra = dict(callback(it, U) or {})
        result.history.append(step)
        if st.verbose:
            extra = "".join(f"  {k} {v:.6g}" for k, v in step.extra.items())
            print(f"{it:5d} {r:12.4e} {cfl:10.3e} {omega:6.3f} {lin.iterations:7d} {lin.residual:9.2e}"
                  f"{'  jfnk' if attempt == 'jfnk' else ''}{extra}", flush=True)
        if not accepted and cfl <= st.cfl_min:
            break
        cfl = new_cfl
    else:
        result.converged = r <= target

    result.U = U
    return result


def _variable_set(disc) -> int:
    """1 for primitive unknowns, 0 for conservative ones."""
    return int(getattr(disc, "variables", "conservative") == "primitive")


def _line_search(disc, st: PTCSettings, U, dU, r: float, Ut, Rt, omega_arr, bad, n: int, dev, vs: int = 0,
                 norm=_norm, Pt=None, Rs=None):
    """Limit and backtrack the update; return (accepted, omega, new steady residual norm, new coefficients).

    With ``Pt`` (the pseudo-time term :math:`V/(\\sigma\\Delta t)\\,M\\Delta U`) the acceptance test uses the
    pseudo-transient residual :math:`R(U + \\omega\\Delta U) + \\omega P_t` (work array ``Rs``).
    """
    omega_arr.fill_(1.0)
    wp.launch(_limit_kernel, dim=n, inputs=[U, dU, wp.float64(st.max_change), vs], outputs=[omega_arr], device=dev)
    omega = float(omega_arr.numpy()[0])
    for _ in range(st.max_backtracks + 1):
        bad.zero_()
        wp.launch(_axpy_state_kernel, dim=n, inputs=[U, dU, wp.float64(omega), vs], outputs=[Ut, bad], device=dev)
        if int(bad.numpy()[0]) == 0:
            coeffs_t = disc.coefficients(Ut)
            disc.residual(Ut, coeffs_t, out=Rt)
            rt = norm(Rt)
            if Pt is None:
                rs = rt
            else:
                wp.launch(_scaled_sum_kernel, dim=n, inputs=[Rt, Pt, wp.float64(1.0), wp.float64(omega)],
                          outputs=[Rs], device=dev)
                rs = norm(Rs)
            if math.isfinite(rt) and math.isfinite(rs) and rs <= st.ls_growth * r:
                return True, omega, rt, coeffs_t
        omega *= 0.5
    return False, 0.0, None, None


def _jfnk_operator(disc, U: wp.array, R: wp.array, dts: wp.array, cfl: float, n: int, dev, mask=None,
                   Tm=None, scaling: _Scaling | None = None) -> LinearOperator:
    """Matrix-free operator :math:`v \\mapsto V/(\\sigma\\Delta t)\\,M v + (R(U + \\epsilon v) - R(U))/\\epsilon`,
    or :math:`D^{-1}(\\ldots)(Dv)` with a turbulence scaling."""
    Up = wp.empty_like(U)
    Rp = wp.empty_like(U)
    Jv = wp.empty_like(U)
    xs = wp.empty_like(U) if scaling is not None and scaling.active else None
    unorm = _norm(U)

    def matvec(x, y, z, alpha, beta):
        if xs is not None:
            x = scaling.apply(x, scaling.d, xs)
        xn = _norm(x)
        if xn == 0.0:
            Jv.zero_()
        else:
            eps = math.sqrt(np.finfo(np.float64).eps) * (1.0 + unorm) / xn
            wp.launch(_scaled_sum_kernel, dim=n, inputs=[U, x, wp.float64(1.0), wp.float64(eps)], outputs=[Up],
                      device=dev)
            disc.residual(Up, None, out=Rp)
            wp.launch(_scaled_sum_kernel, dim=n, inputs=[Rp, R, wp.float64(1.0 / eps), wp.float64(-1.0 / eps)],
                      outputs=[Jv], device=dev)
        _add_pseudo_time(disc, dts, cfl, mask, Tm, x, Jv, n, dev)
        if xs is not None:
            scaling.apply(Jv, scaling.w, Jv)
        # beta = 0: y is not read (Krylov solvers pass uninitialized buffers, and 0 * nan = nan)
        wp.launch(_scaled_sum_kernel, dim=n,
                  inputs=[Jv, Jv if beta == 0.0 else y, wp.float64(alpha), wp.float64(0.0 if beta == 0.0 else beta)],
                  outputs=[z], device=dev)

    return LinearOperator(shape=(6 * n, 6 * n), dtype=wp.float64, device=dev, matvec=matvec)
