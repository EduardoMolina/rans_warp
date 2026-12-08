Time integration and nonlinear solver
=====================================

.. admonition:: Status

   The steady PTC Newton-Krylov solver is implemented (M3,
   :mod:`rans_warp.solver.ptc`). BDF2 for unsteady flow follows in M8.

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

Relation to Ahrabi and Mavriplis (2020)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``cfl_omega_keep`` and ``line_search_residual = "unsteady"`` are a simplified
version of the PTC controller of :cite:t:`ahrabi2020` (HOMA, SUPG RANS).
Their controller works as follows:

* An upper bound :math:`\omega_{\rho,T}` keeps the relative changes of
  density and temperature below :math:`\theta_{\rho,T}` = 0.1–0.4. This is
  our ``max_change``.
* The unsteady residual is evaluated at :math:`\omega = 0`,
  :math:`\tfrac14`, :math:`\tfrac12` and :math:`1` times
  :math:`\omega_{\rho,T}`. A cubic is fitted to the four norms, and its
  minimum gives :math:`\omega_{opt}`.
* The CFL number is multiplied by :math:`\beta` if :math:`\omega_{opt} = 1`,
  held if :math:`\omega_{min} \le \omega_{opt} < 1`, and divided by
  :math:`\beta` if :math:`\omega_{opt} < \omega_{min}`.

What we keep and what we leave out:

* We keep the unsteady residual as the line-search target, and the band
  :math:`[\omega_{min}, 1)` in which the CFL number is held
  (``cfl_omega_keep`` is :math:`\omega_{min}`). The aim is that a limiter
  acting at a few nodes (a forming shock, a wing tip, a trailing edge) does
  not pin the CFL number of the whole domain.
* We do not fit a cubic. The line search still halves :math:`\omega` and
  accepts the first step that passes the test.
* Below :math:`\omega_{min}` the CFL number is multiplied by :math:`\omega`
  rather than divided by a fixed :math:`\beta`.
* The SER and ``cfl_growth_min`` rules for full steps are unchanged.
* We have not implemented the paper's other ingredients: implicit residual
  smoothing (a :math:`c\,h_e^2 \int \nabla N\cdot\nabla\delta Q/\Delta t`
  term on the left-hand side only), the block-ILU smoother with a dual-CFL
  preconditioner matrix, and a pressure-based shock switch.

Both options are off by default. On OAT15A Level 1 they give the same
solution and the same number of steps to a :math:`10^{-4}` drop (see
:doc:`../verification/index`). They target larger cases such as the W1
wing, where the update limiter keeps the CFL number low.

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
      \qquad \epsilon = \frac{\sqrt{\varepsilon_{mach}}\,(1 + \|U\|)}{\|v\|}.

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
