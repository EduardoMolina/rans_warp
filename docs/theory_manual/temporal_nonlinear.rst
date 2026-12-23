Time integration and nonlinear solver
=====================================

.. admonition:: Status

   The steady PTC Newton-Krylov solver is implemented (M3,
   :mod:`rans_warp.solver.ptc`). BDF2 for unsteady flow (M8) is
   postponed, see :doc:`../developer_guide/roadmap`.

Semi-discrete system
--------------------

After spatial discretization the system is

.. math::

   M \frac{dU}{dt} + R(U) = 0,

where :math:`U` collects all nodal states, :math:`M` is the (lumped) mass
matrix, with the nodal volumes :math:`V_i` on its diagonal, and :math:`R` is
the steady spatial residual (:doc:`spatial_discretization`).

Pseudo-transient continuation (PTC)
-----------------------------------

The steady problem :math:`R(U) = 0` is solved by marching in pseudo-time
:cite:p:`kelley1998`. Each nonlinear step solves

.. math::

   \Big(\frac{V_i}{\sigma\,\Delta t_i} I + \frac{\partial R}{\partial U}\Big)\Delta U = -R(U^k),
   \qquad U^{k+1} = U^k + \omega\,\Delta U,

where :math:`\sigma` is the CFL number and :math:`\Delta t_i` is the local
time-step scale of node :math:`i`: the smallest cell scale
:math:`\big(\sum_{k\in e}|\mathbf u_c\cdot\nabla\phi_k| + c_c|\nabla\phi_k|\big)^{-1}`
of the cells around the node. With a small :math:`\sigma` the update is a
damped, robust implicit time step. As :math:`\sigma\to\infty` it becomes
Newton's method and converges quadratically.

In viscous runs the time-step scale includes the viscous term
:math:`\nu_v|\nabla\phi_k|^2` (:ref:`sec-viscous-terms`). Equations replaced
by strong boundary conditions (no-slip and Dirichlet rows) get no pseudo-time
term: the discretization provides a 0/1 mask per node and component
(``pseudo_time_mask``), applied to the diagonal shift of the assembled
matrix and of the Jacobian-free products. The replaced rows are linear, so
the first Newton step satisfies them up to the linear tolerance.

With primitive unknowns :math:`Q` (:ref:`sec-solution-variables`) the
pseudo-time term is that of :math:`\partial U/\partial t`:

.. math::

   \Big(\frac{V_i}{\sigma\,\Delta t_i} M(Q_i) + \frac{\partial R}{\partial Q}\Big)\Delta Q = -R(Q^k),

with :math:`M = \partial U/\partial Q` at each node
(:meth:`~rans_warp.discretization.euler.EulerDiscretization.time_matrix`).
The step at a given CFL number is then the same backward-Euler step as with
conservative unknowns. The mask removes the rows of :math:`M` that belong to
replaced equations.

CFL control
^^^^^^^^^^^

The CFL number follows switched evolution relaxation (SER,
:cite:t:`mulder1985`) with a lower bound on clean steps:

.. math::

   \sigma_{k+1} = \sigma_k\, \max\Big(\min\big((\|R_k\|/\|R_{k+1}\|)^{p},\ g_{max}\big),\ g_{min}\Big),

clipped to :math:`[\sigma_{min}, \sigma_{max}]`. Plain SER (:math:`g_{min} = 0`)
lowers the CFL number whenever the residual grows. This happens normally
during a start-up transient, when waves leave the body and the residual
rises for a while. Lowering the CFL number then only slows the transient,
and on the ONERA M6 wing it made plain SER stall. The lower bound
:math:`g_{min}` (:attr:`~rans_warp.solver.ptc.PTCSettings.cfl_growth_min`) applies
only to *clean* steps, where the full update was applied and the linear
solve converged, and only in the transient phase, while
:math:`\|R_k\| > \text{cfl\_floor\_above}\times\|R_0\|` (default
:math:`10^{-2}`). The default :math:`g_{min} = 1` holds the CFL number; a value
above 1 ramps it. Closer to convergence, a residual that rises after a clean
step means the Newton direction is poor, for example because the residual is
not smooth. Plain SER then lowers the CFL number again, so the iteration
cannot drift upward. In either phase, real failures lower the CFL number:

* **Limited update** (:math:`\omega < 1`): the next CFL number is multiplied by
  :math:`\omega`, unless :math:`\omega \ge`
  :attr:`~rans_warp.solver.ptc.PTCSettings.cfl_omega_keep` (default 1, so
  never). Then the CFL number is held, or lowered by the SER factor if that
  is below 1 (see :ref:`sec-ptc-ahrabi`).
* **Linear solve not converged**: the factor is at most
  :attr:`~rans_warp.solver.ptc.PTCSettings.cfl_linear_cut` (0.5). The
  preconditioner is too weak for that CFL number.
* **Rejected step**: the factor is :attr:`~rans_warp.solver.ptc.PTCSettings.cfl_cut` (0.1).

The rule is :func:`rans_warp.solver.ptc.next_cfl`.

Update limiter and line search
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The relaxation :math:`\omega` is first set so that density and the linearized
pressure (primitive unknowns: pressure and temperature) decrease by at most
a fraction :attr:`~rans_warp.solver.ptc.PTCSettings.max_change` (20 %) of their
value at every node. The step is then accepted if the new state is physical
(positive density and pressure, or pressure and temperature) and
:math:`\|R(U^{k+1})\| \le` :attr:`~rans_warp.solver.ptc.PTCSettings.ls_growth`
:math:`\times \|R(U^k)\|`. Otherwise :math:`\omega` is halved, at most
:attr:`~rans_warp.solver.ptc.PTCSettings.max_backtracks` times, after which the
step is rejected.

With :attr:`~rans_warp.solver.ptc.PTCSettings.line_search_residual` ``"unsteady"``
the test uses the residual of the pseudo-transient system that the Newton
step solves instead of the steady residual:

.. math::

   \Big\|\frac{V}{\sigma\Delta t} M\, \omega\,\delta U + R(U^k + \omega\,\delta U)\Big\|
   \le \text{ls\_growth} \times \|R(U^k)\|.

Both residuals are equal at :math:`\omega = 0`. The pseudo-time term lets
the steady residual rise when the transient requires it. The CFL law still
uses the steady residual.

.. _sec-ptc-ahrabi:

Controller of Ahrabi and Mavriplis (2020)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``controller = "ahrabi"`` replaces the SER rules above with the PTC
controller of :cite:t:`ahrabi2020` (HOMA, P1/P2 SUPG with SA-neg; their
Algorithm 1 and eqs. 42–45). Each step:

1. **Linear solve.** FGMRES to ``linear_tol`` (:math:`10^{-3}` in the paper),
   with enough vectors that no restart is needed. If the final relative
   residual is above ``linear_accept_tol`` (:math:`tol_a = 0.5`), the step is
   rejected and the CFL number divided by :math:`\beta^3`. Between the two
   tolerances the step goes on. With JFNK, a failed solve is first retried
   with the assembled matrix.
2. **Physical bound.** :math:`\omega_{\rho T}` is the largest relaxation
   (at most 1) with :math:`|\omega\,\delta\rho_i/\rho_i|` and
   :math:`|\omega\,\delta T_i/T_i|` at most :math:`\theta` = ``max_change``
   (0.1–0.4) at every node, linearized:
   :math:`\delta\rho/\rho = \delta p/p - \delta T/T` with primitive unknowns.
3. **Cubic line search.** The pseudo-transient residual

   .. math::

      \text{Res}(\omega) = \Big\|R(U + \omega\,\delta U) + \omega\Big(\frac{V}{\sigma\Delta t}M + \text{IRS}\Big)\delta U\Big\|

   is evaluated at :math:`\omega = 0, \tfrac14, \tfrac12, 1` times
   :math:`\omega_{\rho T}`. The minimizer of the cubic through the four
   values on :math:`[0, \omega_{\rho T}]` is :math:`\omega_{opt}`
   (:func:`~rans_warp.solver.ptc.cubic_minimum`). If it is not a sample, it is
   evaluated, and the best sample is taken if its residual is lower. An
   inadmissible trial state (non-positive pressure or temperature) counts as
   an infinite residual, and the best admissible sample is taken.
4. **Update and CFL** (eq. 45, :func:`~rans_warp.solver.ptc.next_cfl_ahrabi`):
   the step is applied if :math:`\omega_{opt} \ge \omega_{min}`, and

   .. math::

      \sigma_{n+1} = \begin{cases}
        \beta\,\sigma_n & \omega_{opt} = 1 \\
        \sigma_n & \omega_{min} \le \omega_{opt} < 1 \\
        \sigma_n/\beta^3 & \omega_{opt} < \omega_{min}\ \text{(step rejected)}.
      \end{cases}

   A step capped by the physical bound (:math:`\omega_{\rho T} < 1`) never
   ramps the CFL number.

Two details are not in the paper:

* The paper gives no values for :math:`\beta` and :math:`\omega_{min}`.
  The defaults are ``cfl_beta`` = 1.5 and ``omega_min`` = 0.1.
* When the full step :math:`\omega_{\rho T}` has the smallest of the four
  residuals, it is taken as it is. The interpolating cubic through
  monotonically decreasing values can have its minimum just inside the
  interval (for 4, 3, 2, 1 at 0, ¼, ½, 1 it is at 0.97), which would hold the
  CFL number after what is in effect a full step.

The rest of their strategy is also available. The block-ILU smoother with a
dual-CFL matrix is described in :ref:`sec-ilub` (``preconditioner = "ilub"``,
``cfl_cap``), and implicit residual smoothing below
(``irs_coefficient``). The paper's Jacobian is exact (automatic
differentiation). Ours freezes :math:`\tau_e`, :math:`\nu_e` and the strong-
residual source terms. ``jfnk_below = inf`` gives the exact action of the
full residual from the first step, with the assembled matrix kept for the
preconditioner. ``scripts/jacobian_check.py`` measures how far the assembled
Jacobian is from the exact one on a given case.

The earlier options ``cfl_omega_keep`` and ``line_search_residual =
"unsteady"`` are a simplified version for the SER controller. On OAT15A
Level 1 they gave the same solution and no gain.

Implicit residual smoothing
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Following :cite:t:`kamenetskiy2014` and :cite:t:`ahrabi2020` (their eq. 46),
``irs_coefficient`` :math:`c > 0` adds an artificial transient diffusion to
the pseudo-transient system:

.. math::

   \text{IRS}_i = c\sum_e \frac{h_e^2}{\sigma\,\Delta t_e}
      \int_{\Omega_e}\nabla N_i\cdot\nabla\,\delta U_h\, d\Omega,
   \qquad h_e = \Big(\sum_k |\nabla N_k|^2\Big)^{-1/2},

with :math:`\delta U_j = M(Q_j)\,\delta Q_j` for primitive unknowns,
:math:`\Delta t_e` the cell time scale and :math:`c` = 1–10. It enters the
Jacobian, the dual-CFL matrix (at :math:`\sigma_{cap}`), the JFNK products
and the pseudo-transient residual of the line search. It never enters the
steady residual, so the converged solution is unchanged, and it vanishes as
:math:`\sigma \to \infty`. Rows replaced by strong boundary conditions get
none. The element matrices :math:`h_e^2\int\nabla N_a\cdot\nabla N_b` depend
only on the geometry and are computed once
(:mod:`rans_warp.discretization.smoothing`). In the paper it mattered on the
finer HL-CRM grids (half the steps) and not on the coarse ones.

Turbulence scaling
^^^^^^^^^^^^^^^^^^

Every decision above uses the :math:`L_2` norm of the residual over all
equations. In RANS runs the turbulence equation can dominate that norm (on
the OAT15A Level-3 grid its rows at the far-field nodes did, see
:doc:`../verification/index`). Following FUN3D's stabilized finite
elements :cite:p:`anderson2018`, the turbulence unknown can be scaled,
:math:`\tilde\nu = C\eta` (:math:`\rho\tilde\nu = C\eta` with conservative
unknowns), and its residual divided by :math:`C`
(:attr:`~rans_warp.solver.ptc.PTCSettings.turbulence_scale`; FUN3D uses
100–1000). With :math:`D = \operatorname{diag}(1, 1, 1, 1, 1, C)` per node,
each step solves

.. math::

   D^{-1} \Big(\frac{V}{\sigma\Delta t} M + J\Big) D\ \delta\hat X = -D^{-1} R,
   \qquad \delta X = D\,\delta\hat X.

This similarity transform leaves the exact Newton step unchanged, and block
ILU(0) commutes with it. What changes is every norm: the CFL control, the
line search, the convergence test and the GMRES tolerance weight the
turbulence residual by :math:`1/C`, and the reported residuals are the
scaled norms. In the matrix, the coupling of the turbulence equation to the
mean flow (row 6, columns 1–5) shrinks by :math:`C` and the reverse coupling
grows by :math:`C` (still small).

Jacobian: assembled and Jacobian-free
-------------------------------------

The assembled Jacobian (:doc:`spatial_discretization`) treats the
stabilization matrix :math:`\tau_e` and the shock-capturing viscosity
:math:`\nu_e` as constants. Freezing :math:`\tau_e` costs little, but
:math:`\nu_e` depends strongly on the state near shocks, so with the assembled
Jacobian alone Newton's method converges only linearly there. The solver is
therefore hybrid:

1. While :math:`\|R\| > \text{jfnk\_below}\times\|R_0\|` (default
   :math:`10^{-3}`), GMRES solves with the assembled matrix.
2. Below that, GMRES uses Jacobian-free products of the full residual,
   with coefficients re-evaluated at every product (JFNK, :cite:p:`knoll2004`):

   .. math::

      J v \approx \frac{R(U + \epsilon v) - R(U)}{\epsilon},
      \qquad \epsilon = \frac{\varepsilon\,(1 + \|U\|)}{\|v\|},
      \qquad \varepsilon = \sqrt{\varepsilon_{mach}} \text{ by default}.

   :math:`\varepsilon` is the setting ``jfnk_epsilon``. Too small a step loses the product in round-off, and too large a one crosses
   the kinks of the residual. In both cases the products are not those of one
   linear operator, and the true linear residual stays far above the GMRES
   estimate. On a small SA-neg plate (4,851 nodes, CFL 5000) the true relative residual was
   8e-4 with the default and with steps 10 and 100 times larger, but 8e-3, 8e-2
   and 0.8 with steps 10, 100 and 1000 times smaller.

   The assembled matrix (with the pseudo-time term) is the preconditioner.
3. If a JFNK linear solve does not converge, or the line search rejects
   its update, the step is solved again with the assembled Jacobian before
   the CFL number is cut (:attr:`~rans_warp.solver.ptc.PTCStep.operator`
   records which operator produced each accepted update). Both happen where
   the full residual is not smooth, e.g. through the shock-capturing
   viscosity: a finite-difference Newton direction is then not always a
   descent direction. Before the retry (M4), a rejected JFNK step cost two
   CFL cuts; on a stretched-cell test case this doubled the number of steps
   (18 instead of 9).

On the supersonic wedge, the hybrid solver converges to :math:`10^{-12}` in
46 steps, where the assembled Jacobian alone stalls in a limit cycle near
:math:`3\times10^{-9}` (:doc:`../verification/index`).

BDF2 for unsteady flow (M8)
---------------------------

The physical time derivative will be discretized with the second-order
backward difference formula, with constant step :math:`\Delta t`:

.. math::

   R^{*}(U^{n+1}) \equiv
   M\,\frac{3U^{n+1} - 4U^{n} + U^{n-1}}{2\Delta t} + R(U^{n+1}) = 0.

The first step uses BDF1 (backward Euler). Each time step solves
:math:`R^*(U^{n+1}) = 0` with the same PTC Newton-Krylov iteration (dual
time stepping).
