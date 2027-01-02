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

**Controller** ``"ahrabi"`` (:attr:`PTCSettings.controller`) replaces the
rules above by the PTC controller of :cite:t:`ahrabi2020`: the relative
changes of density and temperature are bounded by ``max_change``, which gives
:math:`\\omega_{\\rho T}`; the pseudo-transient residual is evaluated at
:math:`\\omega = 0, \\tfrac14, \\tfrac12, 1` times :math:`\\omega_{\\rho T}`, and
the minimum of the cubic through the four norms gives :math:`\\omega_{opt}`;
the CFL number is multiplied by :math:`\\beta` when :math:`\\omega_{opt} = 1`,
held when :math:`\\omega_{min} \\le \\omega_{opt} < 1`, and divided by
:math:`\\beta^3` (with the step rejected) when :math:`\\omega_{opt} < \\omega_{min}`
or the linear residual is above ``linear_accept_tol`` times the right-hand side
(:func:`next_cfl_ahrabi`).

**Dual CFL** (:attr:`PTCSettings.cfl_cap`): the preconditioner is built from
the Jacobian with the pseudo-time term at :math:`\\min(\\sigma, \\sigma_{cap})`
instead of :math:`\\sigma`; the Krylov solver still solves the system at
:math:`\\sigma`. With ``preconditioner = "ilub"`` the preconditioner is a fixed
number of damped Richardson iterations on that factorization
(:mod:`rans_warp.linalg.precond.ilub`).

The discretization must provide ``coefficients(U)``, ``residual(U, coeffs,
out)``, ``jacobian(U, coeffs, out)``, ``nodal_time_scale(coeffs)``,
``volumes``, ``pattern`` and ``device`` (see
:class:`rans_warp.discretization.euler.EulerDiscretization`), and optionally
``pseudo_time_mask``: a ``vec6d`` array with 0 for equations replaced by
strong boundary conditions (they get no pseudo-time term) and 1 elsewhere.

**Partitioned meshes**: with a
:class:`~rans_warp.discretization.distributed.DistributedDiscretization` the
same algorithm runs on distributed vectors (:mod:`rans_warp.solver.backend`):
element-wise kernels run on every partition, norms and the limiter bound are
global, the linear solver is the distributed FGMRES and the preconditioner is
additive Schwarz around the selected one (overlap
:attr:`PTCSettings.schwarz_overlap`). With one partition the steps are those of
the serial solver; with several, only the preconditioner differs.
Implicit residual smoothing is not available there.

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
from typing import Any

import numpy as np
import warp as wp

from rans_warp.discretization.smoothing import ResidualSmoothing
from rans_warp.linalg.krylov import KrylovResult
from rans_warp.linalg.precond import KINDS as PRECONDITIONERS
from rans_warp.linalg.precond import check_ilu_precision
from rans_warp.linalg.precond.coloring import CLUSTER_SIZE
from rans_warp.linalg.precond.staged import block_overloads, get_block, set_block
from rans_warp.physics.inviscid import GAMMA1
from rans_warp.solver.backend import make_backend
from rans_warp.solver.timing import StepTiming, timing_requested
from rans_warp.types import mat66d, vec6d

__all__ = ["CONTROLLERS", "REJECTION_REASONS", "PTCAttempt", "PTCRestart", "PTCResult", "PTCSettings", "PTCStep",
           "cubic_minimum", "next_cfl", "next_cfl_ahrabi", "solve_ptc"]

#: Accepted values of :attr:`PTCSettings.controller`.
CONTROLLERS = ("ser", "ahrabi")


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
        GMRES restart length and iteration limit. ``linear_restart + 1`` nodal arrays
        are stored, about twice as many with ``"ilub"``.
    preconditioner : str
        Preconditioner built from the assembled matrix, one of
        :data:`rans_warp.linalg.precond.KINDS` (``"ilu0"``: block ILU(0);
        ``"ilu0_iterative"``: its GPU-oriented variant; ``"iluk"``: block
        ILU(k) with ``ilu_fill`` levels of fill; ``"line"``,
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
    jfnk_epsilon : float
        Relative finite-difference step :math:`\\varepsilon` of the JFNK products,
        :math:`\\epsilon = \\varepsilon\\,(1 + \\|U\\|)/\\|v\\|` (default: the square root
        of the machine precision). Too small a step loses the product in round-off.
    jfnk_norm : {"state", "scaled"}
        Variables of the norms in :math:`\\epsilon`: ``"state"``, the solver's unknowns;
        ``"scaled"``, the unknowns with the turbulence one divided by
        ``turbulence_scale``, so that it does not set the step of the mean flow
        (the same as ``"state"`` when ``turbulence_scale`` is 1). Experimental.
    turbulence_scale : float
        Scale :math:`C` of the turbulence unknown, :math:`\\tilde\\nu = C\\eta`;
        the turbulence residual counts :math:`1/C` times in every norm
        (FUN3D uses 100 to 1000 for RANS). ``1`` leaves the system unscaled.
    controller : {"ser", "ahrabi"}
        CFL and line-search rules: SER with the options above, or the controller
        of :cite:t:`ahrabi2020` (cubic line search on the pseudo-transient
        residual, :func:`next_cfl_ahrabi`). With ``"ahrabi"``, ``max_change``
        bounds the relative change of density and temperature (in both
        directions), and ``ls_growth``, ``max_backtracks``, ``line_search_residual``,
        the SER options and ``cfl_cut``/``cfl_linear_cut`` are not used.
    cfl_beta : float
        CFL factor :math:`\\beta` of the ``"ahrabi"`` controller (the paper gives no value).
    omega_min : float
        Smallest :math:`\\omega_{opt}` accepted by the ``"ahrabi"`` controller.
    linear_accept_tol : float
        ``"ahrabi"``: a linear solve whose relative residual is above this value
        (``tol_a``) rejects the step; between ``linear_tol`` and this value the
        step is taken.
    cfl_cap : float
        Dual CFL: the preconditioner is built with the pseudo-time term at
        :math:`\\min(\\sigma, \\sigma_{cap})` (``inf``: at :math:`\\sigma`).
    ilub_sweeps : int
        Richardson iterations per application of ``"ilub"``.
    ilub_relaxation : float
        Richardson damping :math:`\\omega_L` of ``"ilub"``.
    ilu_fill : int
        Level of fill :math:`k` of ``"iluk"``.
    ilu_precision : {"double", "single"}
        Precision in which the factors of ``"ilu0"``, ``"iluk"``, ``"ilub"`` and
        ``"ilu0_iterative"`` are stored. ``"single"`` halves their memory; the
        matrix, the vectors and all arithmetic stay double, so the converged
        solution is the same (:ref:`sec-single-factors`).
    ilu_cluster_size : int
        Nodes per cluster of ``"ilu0_colored"`` (:mod:`rans_warp.linalg.precond.coloring`).
        Smaller clusters give fewer levels, so faster triangular solves on GPUs, and more
        Krylov vectors.
    schwarz_overlap : int
        Partitioned runs: node levels of overlap of the additive-Schwarz
        preconditioner (:class:`rans_warp.linalg.distributed.AdditiveSchwarz`;
        0 is block Jacobi over the partitions). Not used on one partition.
    irs_coefficient : float
        Implicit residual smoothing :math:`c` (:mod:`rans_warp.discretization.smoothing`;
        :cite:t:`ahrabi2020` use 1 to 10); 0 disables it. It enters the Jacobian, the
        preconditioner matrix, the pseudo-transient residual of the line search and
        the JFNK products, never the steady residual.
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
    jfnk_epsilon: float = 2.0 ** -26  # sqrt of the machine precision
    jfnk_norm: str = "state"
    turbulence_scale: float = 1.0
    controller: str = "ser"
    cfl_beta: float = 1.5
    omega_min: float = 0.1
    linear_accept_tol: float = 0.5
    cfl_cap: float = math.inf
    ilub_sweeps: int = 20
    ilub_relaxation: float = 0.4
    ilu_fill: int = 1
    ilu_precision: str = "double"
    ilu_cluster_size: int = CLUSTER_SIZE
    schwarz_overlap: int = 1
    irs_coefficient: float = 0.0
    verbose: bool = False

    def __post_init__(self):
        if self.preconditioner not in PRECONDITIONERS:
            raise ValueError(f"Unknown preconditioner {self.preconditioner!r}; choose from {sorted(PRECONDITIONERS)}")
        check_ilu_precision(self.preconditioner, self.ilu_precision)
        if self.ilu_cluster_size < 1:
            raise ValueError(f"ilu_cluster_size must be at least 1, got {self.ilu_cluster_size}")
        if not self.turbulence_scale > 0:
            raise ValueError("turbulence_scale must be positive")
        if not 0.0 < self.jfnk_epsilon < 1.0:
            raise ValueError("jfnk_epsilon must be in (0, 1)")
        if self.jfnk_norm not in ("state", "scaled"):
            raise ValueError(f"jfnk_norm must be 'state' or 'scaled', got {self.jfnk_norm!r}")
        if self.line_search_residual not in ("steady", "unsteady"):
            raise ValueError(f"line_search_residual must be 'steady' or 'unsteady', got {self.line_search_residual!r}")
        if not 0.0 <= self.cfl_omega_keep <= 1.0:
            raise ValueError("cfl_omega_keep must be in [0, 1]")
        if self.controller not in CONTROLLERS:
            raise ValueError(f"controller must be one of {CONTROLLERS}, got {self.controller!r}")
        if not self.cfl_beta > 1.0:
            raise ValueError("cfl_beta must be above 1")
        if not 0.0 < self.omega_min <= 1.0:
            raise ValueError("omega_min must be in (0, 1]")
        if not self.linear_accept_tol > 0.0:
            raise ValueError("linear_accept_tol must be positive")
        if not self.cfl_cap > 0.0:
            raise ValueError("cfl_cap must be positive")
        if not self.irs_coefficient >= 0.0:
            raise ValueError("irs_coefficient must be non-negative")
        if self.ilu_fill < 0:
            raise ValueError("ilu_fill must be non-negative")
        if self.schwarz_overlap < 0:
            raise ValueError("schwarz_overlap must be non-negative")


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
        Wall time of the step, without the ``callback`` and the ``checkpoint``.
    operator : str
        Krylov operator of the last attempt: ``"jfnk"`` or ``"assembled"``
        (a JFNK step that failed is retried with the assembled Jacobian).
    limit : float
        Relaxation bound of the update limiter (:math:`\\omega_{\\rho T}` with the
        ``"ahrabi"`` controller); 0 if the linear solve was rejected.
    limit_node : int
        ``"ahrabi"``: node that sets :math:`\\omega_{\\rho T}` when it is below 1 (-1 otherwise).
    limit_variable : str
        ``"rho"`` or ``"T"``: the variable whose change sets the bound at ``limit_node``.
    extra : dict of str to float
        Values recorded by the ``callback`` of :func:`solve_ptc` (e.g. force coefficients).
    attempts : list of PTCAttempt
        Every linear solve of the step and its line search, in order (JFNK, then
        the assembled retry); the last one is the step taken, if any.
    phases : dict of str to float
        Wall time of the parts of the step: ``"matrix"`` (Jacobian and factorization), ``"solve"`` (linear solves),
        ``"update"`` (line search) and ``"callback"``.
    """

    iteration: int
    residual: float
    cfl: float
    relaxation: float
    linear: KrylovResult
    seconds: float
    operator: str = "assembled"
    limit: float = 1.0
    limit_node: int = -1
    limit_variable: str = ""
    extra: dict = field(default_factory=dict)
    attempts: list = field(default_factory=list)
    phases: dict = field(default_factory=dict)

    @property
    def rejections(self) -> str:
        """str: One-line summary of the attempts that were not taken (empty if none)."""
        return "; ".join(a.summary() for a in self.attempts if not a.accepted)


#: Values of :attr:`PTCAttempt.reason`.
REJECTION_REASONS = ("linear", "limiter", "line search", "inadmissible")


@dataclass
class PTCAttempt:
    """Diagnostics of one linear solve of a step and of its line search.

    Attributes
    ----------
    operator : str
        Krylov operator: ``"jfnk"`` or ``"assembled"``.
    linear : KrylovResult
        Outcome of the linear solve.
    linear_relative : float
        Linear residual over the norm of the right-hand side.
    accepted : bool
        Whether the step was taken with this attempt.
    reason : str
        Why it was not taken, one of :data:`REJECTION_REASONS` (empty when accepted):
        ``"linear"``, the linear solve was not accepted (``linear_accept_tol`` with
        ``"ahrabi"``, not converged for a JFNK attempt with ``"ser"``), so there was
        no line search; ``"limiter"``, the update limiter bounds the relaxation below
        :math:`\\omega_{min}`; ``"line search"``, the residual along the update gives
        no acceptable relaxation; ``"inadmissible"``, no trial state was admissible
        (negative pressure or temperature, or a non-finite residual).
    limit : float
        Relaxation bound of the update limiter (0 when there was no line search).
    limit_node : int
        Node that sets ``limit`` when it is below 1 (-1 otherwise).
    limit_variable : str
        ``"rho"``, ``"T"`` (``"ahrabi"``) or empty: the variable limited at ``limit_node``.
    samples : list of tuple of float
        ``(omega, norm)`` of every residual evaluation of the line search, in
        order, starting with :math:`\\omega = 0`; the norm is the one the line search
        tests (pseudo-transient or steady), ``inf`` for an inadmissible trial state.
    omega : float
        Relaxation chosen by the line search (:math:`\\omega_{opt}` with ``"ahrabi"``;
        0 if none).
    """

    operator: str
    linear: KrylovResult
    linear_relative: float
    accepted: bool = False
    reason: str = ""
    limit: float = 0.0
    limit_node: int = -1
    limit_variable: str = ""
    samples: list = field(default_factory=list)
    omega: float = 0.0

    def summary(self) -> str:
        """str: Compact description, e.g. ``jfnk: line search (lin 1.2e-01/100, limit 0.43, omega 0.05)``."""
        s = f"{self.operator}: {self.reason or 'accepted'} (lin {self.linear_relative:.1e}/{self.linear.iterations}"
        if self.reason != "linear":
            s += f", limit {self.limit:.3g}"
            if self.limit_node >= 0:
                s += f" {self.limit_variable}@{self.limit_node}"
            s += f", omega {self.omega:.3g}"
        return s + ")"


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
        :math:`\\|R(U_0)\\|`, or for a restarted run that of the first run
        (:attr:`PTCRestart.initial_residual`): ``rel_tol`` refers to it.
    history : list of PTCStep
        One record per step of this run.
    start_residual : float or None
        :math:`\\|R(U_0)\\|` of this run (``None``: :attr:`initial_residual`).
    first_iteration : int
        Steps taken before this run (0 unless restarted); the steps of this run
        are numbered from ``first_iteration + 1``.
    cfl : float
        CFL number of the next step (what a restart continues with).
    """

    U: wp.array
    converged: bool
    initial_residual: float
    history: list[PTCStep] = field(default_factory=list)
    start_residual: float | None = None
    first_iteration: int = 0
    cfl: float = math.nan

    @property
    def residual(self) -> float:
        """float: Final residual norm."""
        if self.history:
            return self.history[-1].residual
        return self.initial_residual if self.start_residual is None else self.start_residual

    @property
    def iteration(self) -> int:
        """int: Steps taken in total, including those before a restart."""
        return self.history[-1].iteration if self.history else self.first_iteration

    def restart_state(self) -> PTCRestart:
        """The controller state to continue from (with :attr:`U`).

        Returns
        -------
        PTCRestart
            Steps taken, next CFL number and the reference residual.
        """
        return PTCRestart(self.iteration, self.cfl, self.initial_residual)


@dataclass(frozen=True)
class PTCRestart:
    """Where :func:`solve_ptc` continues a previous run.

    Attributes
    ----------
    iteration : int
        Steps taken before; the next one is numbered ``iteration + 1``.
    cfl : float or None
        CFL number of the first step (``None``: :attr:`PTCSettings.cfl_initial`).
    initial_residual : float
        Residual norm of the initial state of the first run: the reference of
        ``rel_tol``, ``jfnk_below`` and ``cfl_floor_above``.
    """

    iteration: int
    cfl: float | None
    initial_residual: float

    def __post_init__(self):
        if self.iteration < 0:
            raise ValueError("iteration must be non-negative")
        if self.cfl is not None and not self.cfl > 0.0:
            raise ValueError("cfl must be positive")
        if not self.initial_residual > 0.0:
            raise ValueError("initial_residual must be positive")


# ----------------------------------------------------------------------------
# Kernels
# ----------------------------------------------------------------------------
@wp.kernel
def _add_pseudo_time_kernel(diag: wp.array(dtype=wp.int32), vol: wp.array(dtype=wp.float64),
                            dts: wp.array(dtype=wp.float64), inv_cfl: wp.float64, values: wp.array(dtype=Any)):
    i = wp.tid()
    k = diag[i]
    set_block(values, k, get_block(values, k) + (vol[i] * inv_cfl / dts[i]) * wp.identity(n=6, dtype=wp.float64))


@wp.kernel
def _pseudo_time_mv_kernel(vol: wp.array(dtype=wp.float64), dts: wp.array(dtype=wp.float64), inv_cfl: wp.float64,
                           x: wp.array(dtype=vec6d), out: wp.array(dtype=vec6d)):
    i = wp.tid()
    out[i] = out[i] + (vol[i] * inv_cfl / dts[i]) * x[i]


@wp.kernel
def _add_pseudo_time_masked_kernel(diag: wp.array(dtype=wp.int32), vol: wp.array(dtype=wp.float64),
                                   dts: wp.array(dtype=wp.float64), inv_cfl: wp.float64,
                                   mask: wp.array(dtype=vec6d), values: wp.array(dtype=Any)):
    i = wp.tid()
    s = vol[i] * inv_cfl / dts[i]
    b = get_block(values, diag[i])
    for c in range(6):
        b[c, c] = b[c, c] + s * mask[i][c]
    set_block(values, diag[i], b)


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
                                   values: wp.array(dtype=Any)):
    i = wp.tid()
    s = vol[i] * inv_cfl / dts[i]
    b = get_block(values, diag[i])
    T = Tm[i]
    for r in range(6):
        for c in range(6):
            b[r, c] = b[r, c] + s * mask[i][r] * T[r, c]
    set_block(values, diag[i], b)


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


@wp.func
def _cap(w: wp.float64, frac: wp.float64, rel: wp.float64) -> wp.float64:
    """Largest relaxation (at most ``w``) with ``|omega rel| <= frac``."""
    if wp.abs(rel) * w > frac:
        return frac / wp.abs(rel)
    return w


@wp.kernel
def _limit_rho_t_kernel(U: wp.array(dtype=vec6d), dU: wp.array(dtype=vec6d), frac: wp.float64, vs: int,
                        omega: wp.array(dtype=wp.float64), which: wp.array(dtype=wp.int32)):
    """Per-node bound of the relative change of density and temperature (both signs), as in Ahrabi and Mavriplis.

    ``which`` is 1 where the temperature sets the bound, 0 otherwise."""
    i = wp.tid()
    u = U[i]
    d = dU[i]
    rho_rel = wp.float64(0.0)
    t_rel = wp.float64(0.0)
    if vs != 0:  # (p, u, T): rho = p / (R T), so drho/rho = dp/p - dT/T
        t_rel = d[4] / u[4]
        rho_rel = d[0] / u[0] - t_rel
    else:  # conservative: T ~ p / rho, linearized pressure change
        rho_rel = d[0] / u[0]
        vel = wp.vec3d(u[1], u[2], u[3]) / u[0]
        dp = GAMMA1 * (d[4] - wp.dot(vel, wp.vec3d(d[1], d[2], d[3])) + wp.float64(0.5) * wp.dot(vel, vel) * d[0])
        t_rel = dp / _pressure(u) - rho_rel
    w = _cap(wp.float64(1.0), frac, rho_rel)
    wt = _cap(w, frac, t_rel)
    omega[i] = wt
    which[i] = wp.where(wt < w, 1, 0)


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
def _similarity_scale_kernel(values: wp.array(dtype=Any), d: vec6d):
    """B <- D^{-1} B D for every block."""
    k = wp.tid()
    B = get_block(values, k)
    for r in range(6):
        for c in range(6):
            B[r, c] = B[r, c] * d[c] / d[r]
    set_block(values, k, B)


for _kernel in (_add_pseudo_time_kernel, _add_pseudo_time_masked_kernel, _add_pseudo_time_matrix_kernel,
                _similarity_scale_kernel):
    block_overloads(_kernel, "values")


def _add_pseudo_time(bk, dts, cfl: float, mask, Tm, x, out, irs=None) -> None:
    """:math:`out \\mathrel{+}= V/(\\sigma\\Delta t)\\,M x` (masked; :math:`M = I` with conservative unknowns).

    ``irs = (ResidualSmoothing, cell time scales)`` adds the smoothing term as well.
    """
    if irs is not None:
        irs[0].apply(x, irs[1], cfl, out, mask, Tm)
    if Tm is not None:
        bk.launch(_pseudo_time_mv_matrix_kernel, [bk.volumes, dts, wp.float64(1.0 / cfl), mask, Tm, x], [out])
    elif mask is None:
        bk.launch(_pseudo_time_mv_kernel, [bk.volumes, dts, wp.float64(1.0 / cfl), x], [out])
    else:
        bk.launch(_pseudo_time_mv_masked_kernel, [bk.volumes, dts, wp.float64(1.0 / cfl), mask, x], [out])


def _add_pseudo_time_matrix(bk, diag, dts, cfl: float, mask, Tm, A, n=None) -> None:
    """:math:`A \\mathrel{+}= V/(\\sigma\\Delta t)\\,M` on the diagonal blocks (masked) of the first ``n`` rows (all)."""
    vals, vol, ic = bk.values(A), bk.volumes, wp.float64(1.0 / cfl)
    if Tm is not None:
        bk.launch(_add_pseudo_time_matrix_kernel, [diag, vol, dts, ic, mask, Tm], [vals], dim=n)
    elif mask is None:
        bk.launch(_add_pseudo_time_kernel, [diag, vol, dts, ic], [vals], dim=n)
    else:  # no pseudo-time term in equations replaced by strong boundary conditions
        bk.launch(_add_pseudo_time_masked_kernel, [diag, vol, dts, ic, mask], [vals], dim=n)


class _Scaling:
    """Diagonal scaling :math:`D = \\operatorname{diag}(1, 1, 1, 1, 1, C)` of the turbulence unknown."""

    def __init__(self, scale: float, bk, like):
        self.active = scale != 1.0
        self.d = vec6d(1.0, 1.0, 1.0, 1.0, 1.0, scale)
        self.w = vec6d(1.0, 1.0, 1.0, 1.0, 1.0, 1.0 / scale)
        self.bk = bk
        self._tmp = bk.empty_like(like) if self.active else None

    def apply(self, x, s: vec6d, out):
        self.bk.launch(_cw_scale_kernel, [x, s], [out])
        return out

    def norm(self, R) -> float:
        """Norm of :math:`D^{-1}R`."""
        if not self.active:
            return self.bk.norm(R)
        return self.bk.norm(self.apply(R, self.w, self._tmp))

    def matrix(self, A) -> None:
        """:math:`A \\leftarrow D^{-1} A D` in place."""
        if self.active:
            self.bk.launch(_similarity_scale_kernel, [self.bk.values(A), self.d], [], dim=self.bk.n_blocks(A))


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


def next_cfl_ahrabi(settings: PTCSettings, cfl: float, omega: float | None) -> float:
    """CFL number for the next step with the controller of :cite:t:`ahrabi2020` (their eq. 45).

    .. math::

       \\sigma_{n+1} = \\begin{cases}
         \\beta\\,\\sigma_n & \\omega_{opt} = 1 \\\\
         \\sigma_n & \\omega_{min} \\le \\omega_{opt} < 1 \\\\
         \\sigma_n / \\beta^3 & \\omega_{opt} < \\omega_{min} \\text{ or rejected linear solve}
       \\end{cases}

    Parameters
    ----------
    settings : PTCSettings
        Solver controls (``cfl_beta``, ``omega_min``, CFL bounds).
    cfl : float
        CFL number of the step just taken.
    omega : float or None
        :math:`\\omega_{opt}` of the step; ``None`` when the linear solve was rejected.

    Returns
    -------
    float
        The new CFL number, clipped to ``[cfl_min, cfl_max]``.
    """
    st = settings
    if omega is None or omega < st.omega_min:
        factor = st.cfl_beta ** -3
    elif omega >= 1.0 - 1.0e-12:
        factor = st.cfl_beta
    else:
        factor = 1.0
    return min(max(cfl * factor, st.cfl_min), st.cfl_max)


def cubic_minimum(omegas, values) -> float:
    """Minimizer on :math:`[\\omega_0, \\omega_3]` of the cubic through four points.

    Non-finite values (inadmissible or diverged trial states) disable the fit:
    the best finite sample is returned instead. When the last sample is the
    smallest, it is returned as well: the cubic through monotonically
    decreasing norms can dip below the last one just inside the interval
    (e.g. 4, 3, 2, 1 at 0, 0.25, 0.5, 1 has its minimum at 0.97), which would
    hold the CFL number after what is in effect a full step.

    Parameters
    ----------
    omegas : sequence of float
        Four increasing relaxations (here :math:`0, \\tfrac14, \\tfrac12, 1` times
        :math:`\\omega_{\\rho T}`).
    values : sequence of float
        Residual norms at these relaxations.

    Returns
    -------
    float
        :math:`\\omega_{opt}`.
    """
    w = np.asarray(omegas, dtype=float)
    f = np.asarray(values, dtype=float)
    finite = np.isfinite(f)
    if not finite.all():
        return float(w[finite][np.argmin(f[finite])]) if finite.any() else 0.0
    if np.argmin(f) == len(f) - 1:
        return float(w[-1])
    c = np.polyfit(w, f, 3)
    cand = [w[0], w[-1]]
    for root in np.roots(np.polyder(c)):
        if abs(root.imag) < 1e-12 and w[0] < root.real < w[-1]:
            cand.append(root.real)
    cand = np.asarray(cand)
    return float(cand[np.argmin(np.polyval(c, cand))])


def solve_ptc(disc, U0: wp.array, settings: PTCSettings | None = None, callback=None,
              restart: PTCRestart | None = None, checkpoint=None) -> PTCResult:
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
    restart : PTCRestart, optional
        Continue a previous run from ``U0``: the steps are numbered after
        ``restart.iteration``, the first CFL number is ``restart.cfl`` (unless
        ``None``) and ``rel_tol`` (with ``jfnk_below`` and ``cfl_floor_above``)
        refers to ``restart.initial_residual``. ``max_iterations`` counts the
        steps of this run.
    checkpoint : callable, optional
        ``checkpoint(result)`` after every step, with :attr:`PTCResult.U` the
        current state and :attr:`PTCResult.cfl` the CFL number of the next step
        (e.g. to write a restart file; :meth:`PTCResult.restart_state`).

    Returns
    -------
    PTCResult
        Final state, convergence flag and history.
    """
    st = settings or PTCSettings()
    begin = time.perf_counter()
    bk = make_backend(disc, U0)
    U = bk.clone(U0)
    Ut = bk.empty_like(U)
    R = bk.empty_like(U)
    Rt = bk.empty_like(U)
    rhs = bk.empty_like(U)
    dU = bk.zeros_like(U)
    omega_arr = bk.scalar(wp.float64)
    bad = bk.scalar(wp.int32)
    ahrabi = st.controller == "ahrabi"
    unsteady = ahrabi or st.line_search_residual == "unsteady"
    Pt = bk.empty_like(U) if unsteady else None  # pseudo-time term of the update, V/(sigma dt) M dU
    Rs = bk.empty_like(U) if unsteady else None  # pseudo-transient residual of a trial step
    diag = bk.diagonal_blocks()
    A = bk.make_matrix()
    mask = getattr(disc, "pseudo_time_mask", None)
    vs = _variable_set(disc)
    if vs and mask is None:
        mask = bk.ones_mask()
    if st.irs_coefficient > 0.0 and bk.distributed:
        raise ValueError("Implicit residual smoothing (irs_coefficient > 0) is not available on partitioned meshes")
    smoothing = ResidualSmoothing(disc, st.irs_coefficient) if st.irs_coefficient > 0.0 else None
    precond = bk.preconditioner(st)

    scaling = _Scaling(st.turbulence_scale, bk, U)
    coeffs = disc.coefficients(U)
    disc.residual(U, coeffs, out=R)
    r = scaling.norm(R)
    first = 0 if restart is None else restart.iteration
    cfl = st.cfl_initial if restart is None or restart.cfl is None else restart.cfl
    result = PTCResult(U, False, r if restart is None else restart.initial_residual, start_residual=r,
                       first_iteration=first, cfl=cfl)
    target = max(st.rel_tol * result.initial_residual, st.abs_tol)
    if st.verbose:
        print(f"set-up: matrices and preconditioner, {time.perf_counter() - begin:.1f} s", flush=True)
        print(f"{'iter':>5} {'residual':>12} {'cfl':>10} {'omega':>6} {'lin its':>7} {'lin rel':>9} {'sec':>7}")
        print(f"{first:5d} {r:12.4e}" + (f"  restart, next CFL {cfl:.4g}" if restart is not None else ""), flush=True)

    printed = time.perf_counter()
    for it in range(first + 1, first + st.max_iterations + 1):
        if r <= target:
            result.converged = True
            break
        t0 = time.perf_counter()
        # the third step: kernels loaded, graphs captured
        timing = StepTiming(disc) if it == first + 3 and bk.distributed and timing_requested() else None
        if timing is not None:
            timing.assembly(U, coeffs, A)
        dts = disc.nodal_time_scale(coeffs)
        Tm = disc.time_matrix(U) if vs else None
        disc.jacobian(U, coeffs, out=A)
        # dual-CFL matrix: the Jacobian with a capped pseudo-time term, built in the storage of the factors
        P = precond.stage(A) if cfl > st.cfl_cap else None
        if P is not None:
            _add_pseudo_time_matrix(bk, P.diag, dts, st.cfl_cap, mask, Tm, P, P.n_rows)
            if smoothing is not None:
                smoothing.add_matrix(P, coeffs.dt, st.cfl_cap, mask, Tm)
            scaling.matrix(P)
        _add_pseudo_time_matrix(bk, diag, dts, cfl, mask, Tm, A)
        irs = None
        if smoothing is not None:
            smoothing.add_matrix(A, coeffs.dt, cfl, mask, Tm)
            irs = (smoothing, coeffs.dt)
        # not needed during the linear solves, where the JFNK products evaluate coefficients of their own: a second set
        # at the peak of the memory (3.4 GB per GPU for 2 million nodes)
        coeffs = None
        scaling.matrix(A)
        bk.launch(_scaled_sum_kernel, [R, R, wp.float64(-1.0), wp.float64(0.0)], [rhs])
        if scaling.active:
            scaling.apply(rhs, scaling.w, rhs)
        bk.fill(dU, 0.0)
        if timing is None:
            M = precond.update(A, P)
        else:
            M = timing.factorization(lambda P=P: precond.update(A, P))
            timing.solve(A, M, rhs, st.linear_restart)
        bnorm = bk.norm(rhs)
        phases = {"matrix": time.perf_counter() - t0, "solve": 0.0}  # a norm waits for the devices
        use_jfnk = st.jfnk and r <= st.jfnk_below * result.initial_residual
        accepted = False
        lin_ok = False
        limit = 0.0
        limit_info = (-1, "")
        attempts = []
        for attempt in ("jfnk", "assembled"):
            t1 = time.perf_counter()
            if attempt == "jfnk":
                if not use_jfnk:
                    continue
                op = _jfnk_operator(disc, bk, U, R, dts, cfl, mask, Tm, scaling, irs, st.jfnk_epsilon,
                                    st.jfnk_norm)
                bk.fill(dU, 0.0)
                lin = bk.gmres(op, rhs, dU, M, st)
            else:
                bk.fill(dU, 0.0)
                lin = bk.gmres(A, rhs, dU, M, st)
            phases["solve"] += time.perf_counter() - t1
            lin_ok = lin.converged or (ahrabi and lin.residual <= st.linear_accept_tol * bnorm)
            info = PTCAttempt(attempt, lin, lin.residual / bnorm if bnorm > 0 else 0.0)
            attempts.append(info)
            if not lin_ok and (attempt == "jfnk" or ahrabi):
                # JFNK: e.g. non-smooth coefficients, fall back to the assembled Jacobian;
                # ahrabi: a linear residual above tol_a rejects the step
                info.reason = "linear"
                continue
            if scaling.active:  # back to the unscaled unknowns: dU = D dU_hat
                scaling.apply(dU, scaling.d, dU)
            if unsteady:
                bk.fill(Pt, 0.0)
                _add_pseudo_time(bk, dts, cfl, mask, Tm, dU, Pt, irs)
            if ahrabi:
                accepted, omega, rt, coeffs_t, ls = _cubic_line_search(
                    disc, bk, st, U, dU, r, Ut, Rt, omega_arr, bad, vs, scaling.norm, Pt, Rs)
                limit, limit_info = ls["limit"], (ls["node"], ls["variable"])
            else:
                accepted, omega, rt, coeffs_t, ls = _line_search(disc, bk, st, U, dU, r, Ut, Rt, omega_arr, bad,
                                                                 vs, scaling.norm, Pt, Rs)
            info.accepted = accepted
            info.reason = "" if accepted else ls["reason"]
            info.limit, info.limit_node, info.limit_variable = ls["limit"], ls["node"], ls["variable"]
            info.samples, info.omega = ls["samples"], omega
            if accepted:
                break
            # a rejected JFNK step is retried with the assembled Jacobian before the CFL number is cut

        if accepted:
            if ahrabi:
                new_cfl = next_cfl_ahrabi(st, cfl, omega)
            else:
                new_cfl = next_cfl(st, cfl, r, rt, omega, lin.converged, result.initial_residual)
            U, Ut = Ut, U
            R, Rt = Rt, R
            coeffs, r = coeffs_t, rt
        else:
            coeffs = disc.coefficients(U)
            omega = 0.0
            if ahrabi:
                new_cfl = next_cfl_ahrabi(st, cfl, None)
            else:
                new_cfl = next_cfl(st, cfl, r, None, 0.0, lin.converged, result.initial_residual)
        seconds = time.perf_counter() - t0
        phases["update"] = seconds - phases["matrix"] - phases["solve"]
        step = PTCStep(it, r, cfl, omega, lin, seconds, attempt,
                       limit if ahrabi else (1.0 if accepted else 0.0), *limit_info, attempts=attempts, phases=phases)
        if callback is not None:
            step.extra = dict(callback(it, U) or {})
        phases["callback"] = time.perf_counter() - t0 - seconds
        result.history.append(step)
        if st.verbose:
            extra = "".join(f"  {k} {v:.6g}" for k, v in step.extra.items())
            lim = f" ({limit:.3f})" if ahrabi and limit < 1.0 else ""
            if ahrabi and limit_info[0] >= 0:
                x = disc.mesh.coords[limit_info[0]]
                extra += f"  [{limit_info[1]} @ {limit_info[0]} ({x[0]:.4g}, {x[1]:.4g}, {x[2]:.4g})]"
            rel = lin.residual / bnorm if bnorm > 0 else 0.0
            now, last = time.perf_counter(), printed  # since the line before, so with the restart file
            printed = now
            print(f"{it:5d} {r:12.4e} {cfl:10.3e} {omega:6.3f}{lim} {lin.iterations:7d} {rel:9.2e} {now - last:7.2f}"
                  f"{'  jfnk' if attempt == 'jfnk' else ''}{'  dual' if P is not None else ''}{extra}", flush=True)
            if any(not a.accepted for a in attempts):
                for a in attempts:
                    print(_attempt_line(a, disc.mesh.coords), flush=True)
        if timing is not None:
            print(timing.table(phases), flush=True)
        stop = not accepted and cfl <= st.cfl_min
        cfl = new_cfl
        result.U, result.cfl = U, cfl
        if checkpoint is not None:
            checkpoint(result)
        if stop:
            break
    else:
        result.converged = r <= target

    result.U, result.cfl = U, cfl
    return result


def _attempt_line(a: PTCAttempt, coords) -> str:
    """Verbose line of one attempt: linear solve, limiter bound and line-search samples."""
    s = f"      {a.operator:>9}: {a.reason or 'accepted':<12} lin {a.linear.iterations:4d} its {a.linear_relative:8.2e}"
    if a.reason == "linear":
        return s
    s += f" | limit {a.limit:.3g}"
    if a.limit_node >= 0:
        x = coords[a.limit_node]
        s += f" {a.limit_variable or ''}@{a.limit_node} ({x[0]:.4g}, {x[1]:.4g}, {x[2]:.4g})"
    s += " | R(w) " + " ".join(f"{w:.3g}:{v:.4e}" for w, v in a.samples)
    return s + f" | omega {a.omega:.3g}"


def _variable_set(disc) -> int:
    """1 for primitive unknowns, 0 for conservative ones."""
    return int(getattr(disc, "variables", "conservative") == "primitive")


def _line_search(disc, bk, st: PTCSettings, U, dU, r: float, Ut, Rt, omega_arr, bad, vs: int = 0,
                 norm=None, Pt=None, Rs=None):
    """Limit and backtrack the update; return (accepted, omega, new steady residual norm, new coefficients,
    diagnostics).

    With ``Pt`` (the pseudo-time term :math:`V/(\\sigma\\Delta t)\\,M\\Delta U`) the acceptance test uses the
    pseudo-transient residual :math:`R(U + \\omega\\Delta U) + \\omega P_t` (work array ``Rs``).
    The diagnostics are a dict with the limiter bound ``limit`` (``node`` -1 and ``variable`` empty: the
    limiter kernel does not locate it), the ``samples`` ``(omega, norm)`` and the rejection ``reason``.
    """
    norm = norm or bk.norm
    bk.fill(omega_arr, 1.0)
    bk.launch(_limit_kernel, [U, dU, wp.float64(st.max_change), vs], [omega_arr])
    omega = bk.read_min(omega_arr)
    diag = {"limit": omega, "node": -1, "variable": "", "samples": [(0.0, r)], "reason": "line search"}
    admissible = False
    for _ in range(st.max_backtracks + 1):
        bk.fill(bad, 0)
        bk.launch(_axpy_state_kernel, [U, dU, wp.float64(omega), vs], [Ut, bad])
        rs = math.inf
        if bk.read_max(bad) == 0:
            coeffs_t = disc.coefficients(Ut)
            disc.residual(Ut, coeffs_t, out=Rt)
            rt = norm(Rt)
            if Pt is None:
                rs = rt
            else:
                bk.launch(_scaled_sum_kernel, [Rt, Pt, wp.float64(1.0), wp.float64(omega)], [Rs])
                rs = norm(Rs)
            if not (math.isfinite(rt) and math.isfinite(rs)):
                rs = math.inf
        diag["samples"].append((omega, rs))
        if math.isfinite(rs):
            admissible = True
            if rs <= st.ls_growth * r:
                return True, omega, rt, coeffs_t, diag
        omega *= 0.5
    if not admissible:
        diag["reason"] = "inadmissible"
    return False, 0.0, None, None, diag


def _cubic_line_search(disc, bk, st: PTCSettings, U, dU, r: float, Ut, Rt, omega_arr, bad, vs: int,
                       norm, Pt, Rs):
    """Line search of :cite:t:`ahrabi2020`; return (accepted, omega_opt, steady residual norm, coefficients,
    diagnostics): a dict with the limiter bound ``limit``, the limiting ``node`` and ``variable``, the
    ``samples`` ``(omega, norm)`` in evaluation order and the rejection ``reason``.

    The pseudo-transient residual :math:`R(U + \\omega\\Delta U) + \\omega P_t` is evaluated at
    :math:`\\omega = \\tfrac14, \\tfrac12, 1` times the limiter bound :math:`\\omega_{\\rho T}` (at
    :math:`\\omega = 0` it is the steady residual ``r``); :func:`cubic_minimum` gives
    :math:`\\omega_{opt}`. If it is not a sampled point it is evaluated, and the best sampled
    point replaces it when its residual is larger. The step is accepted if
    :math:`\\omega_{opt} \\ge \\omega_{min}`; ``Ut``, ``Rt`` then hold the new state and residual.
    """
    wnode = bk.nodal(wp.float64)
    which = bk.nodal(wp.int32)
    bk.launch(_limit_rho_t_kernel, [U, dU, wp.float64(st.max_change), vs], [wnode, which])
    wmin, k, wk = bk.argmin(wnode, which)
    limit = min(wmin, 1.0)
    node, variable = (k, "T" if wk else "rho") if limit < 1.0 else (-1, "")
    diag = {"limit": limit, "node": node, "variable": variable, "samples": [(0.0, r)], "reason": ""}

    def reject(w_opt, reason):
        diag["reason"] = reason
        return False, w_opt, None, None, diag

    if not limit > 0.0:
        return reject(0.0, "limiter")

    def evaluate(w):
        bk.fill(bad, 0)
        bk.launch(_axpy_state_kernel, [U, dU, wp.float64(w), vs], [Ut, bad])
        out = (math.inf, None, None)
        if bk.read_max(bad) == 0:
            coeffs_t = disc.coefficients(Ut)
            disc.residual(Ut, coeffs_t, out=Rt)
            rt = norm(Rt)
            bk.launch(_scaled_sum_kernel, [Rt, Pt, wp.float64(1.0), wp.float64(w)], [Rs])
            rs = norm(Rs)
            if math.isfinite(rt) and math.isfinite(rs):
                out = (rs, rt, coeffs_t)
        diag["samples"].append((w, out[0]))
        return out

    omegas = [0.0, 0.25 * limit, 0.5 * limit, limit]
    values = [r]
    last = None
    for w in omegas[1:]:
        last = evaluate(w)
        values.append(last[0])
    if not any(math.isfinite(v) for v in values[1:]):
        return reject(0.0, "inadmissible")
    # below omega_min: the limiter bound itself is too small, or the residual along the update is
    why = "limiter" if limit < st.omega_min else "line search"
    w_opt = cubic_minimum(omegas, values)
    if w_opt < st.omega_min:
        return reject(w_opt, why)
    if w_opt == omegas[3]:
        rs, rt, coeffs_t = last
    else:
        rs, rt, coeffs_t = evaluate(w_opt)
        best = int(np.argmin(values[1:])) + 1
        if not rs <= values[best]:  # the cubic was a poor model: take the best sample
            w_opt = omegas[best]
            if w_opt < st.omega_min:
                return reject(w_opt, why)
            rs, rt, coeffs_t = evaluate(w_opt)
    if coeffs_t is None:
        return reject(0.0, "inadmissible")
    return True, w_opt, rt, coeffs_t, diag


def _jfnk_operator(disc, bk, U, R, dts, cfl: float, mask=None, Tm=None, scaling: _Scaling | None = None,
                   irs=None, epsilon: float = PTCSettings.jfnk_epsilon, norm: str = "state"):
    """Matrix-free operator :math:`v \\mapsto V/(\\sigma\\Delta t)\\,M v + (R(U + \\epsilon v) - R(U))/\\epsilon`,
    or :math:`D^{-1}(\\ldots)(Dv)` with a turbulence scaling. ``norm = "scaled"`` takes the
    norms in :math:`\\epsilon` of :math:`D^{-1}U` and :math:`v` instead of :math:`U` and :math:`Dv`."""
    Up = bk.empty_like(U)
    Rp = bk.empty_like(U)
    Jv = bk.empty_like(U)
    xs = bk.empty_like(U) if scaling is not None and scaling.active else None
    scaled = norm == "scaled" and xs is not None
    unorm = scaling.norm(U) if scaled else bk.norm(U)

    def matvec(x, y, z, alpha, beta):
        xn = bk.norm(x) if scaled else None
        if xs is not None:
            x = scaling.apply(x, scaling.d, xs)
        if not scaled:
            xn = bk.norm(x)
        if xn == 0.0:
            bk.fill(Jv, 0.0)
        else:
            eps = epsilon * (1.0 + unorm) / xn
            bk.launch(_scaled_sum_kernel, [U, x, wp.float64(1.0), wp.float64(eps)], [Up])
            disc.residual(Up, None, out=Rp)
            bk.launch(_scaled_sum_kernel, [Rp, R, wp.float64(1.0 / eps), wp.float64(-1.0 / eps)], [Jv])
        _add_pseudo_time(bk, dts, cfl, mask, Tm, x, Jv, irs)
        if xs is not None:
            scaling.apply(Jv, scaling.w, Jv)
        # beta = 0: y is not read (Krylov solvers pass uninitialized buffers, and 0 * nan = nan)
        bk.launch(_scaled_sum_kernel,
                  [Jv, Jv if beta == 0.0 else y, wp.float64(alpha), wp.float64(0.0 if beta == 0.0 else beta)], [z])

    return bk.operator(matvec)
