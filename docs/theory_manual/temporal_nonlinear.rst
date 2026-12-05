Time integration and nonlinear solver
=====================================

.. admonition:: Status

   Design. PTC Newton-Krylov planned for M3; BDF2 for M8.

Semi-discrete system
--------------------

After spatial discretization the system is

.. math::

   M \frac{dU}{dt} + R(U) = 0,

where :math:`U` collects all nodal states, :math:`M` is the (lumped) mass
matrix and :math:`R` the steady spatial residual.

BDF2 for unsteady flow
----------------------

The physical time derivative is discretized with the second-order backward
difference formula, with constant step :math:`\Delta t`:

.. math::

   R^{*}(U^{n+1}) \equiv
   M\,\frac{3U^{n+1} - 4U^{n} + U^{n-1}}{2\Delta t} + R(U^{n+1}) = 0.

The first step uses BDF1 (backward Euler). The scheme is
:math:`O(\Delta t^2)`. Each time step requires solving the nonlinear system
:math:`R^*(U^{n+1}) = 0`; this is done with the same PTC Newton-Krylov
iteration as for steady problems (dual time stepping), and its convergence
per step is controlled by a residual-reduction tolerance.

Pseudo-transient continuation (PTC)
-----------------------------------

Both the steady problem :math:`R(U) = 0` and each BDF2 step are solved by
marching in a pseudo-time :math:`\tau` :cite:p:`kelley1998`:

.. math::

   \left(\frac{V_i}{\Delta\tau_i} I + \frac{\partial R^*}{\partial U}\right)\Delta U = -R^*(U^k),
   \qquad U^{k+1} = U^k + \alpha\,\Delta U.

The local pseudo-time step is
:math:`\Delta\tau_i = \mathrm{CFL}\, h_i/(|u| + a)_i`. The CFL number grows
as the residual drops, using switched evolution relaxation
:cite:p:`mulder1985`,

.. math::

   \mathrm{CFL}^{k+1} = \min\left(\mathrm{CFL}_{max},\;
   \mathrm{CFL}^{k}\,\frac{\|R^{k-1}\|}{\|R^{k}\|}\right),

and is cut back when an update fails (non-physical state or residual
increase). The relaxation :math:`\alpha \le 1` comes from a line search.
Far from the solution, small CFL gives robust, damped updates; as
:math:`\mathrm{CFL}\to\infty` the iteration becomes Newton's method and
converges quadratically.

Jacobian
--------

The Jacobian :math:`\partial R/\partial U` is assembled element by element
from hand-derived linearizations (Warp provides reverse-mode automatic
differentiation only, which is not efficient for Jacobians; see
:doc:`../developer_guide/warp_usage`). The stabilization matrix :math:`\tau` and
the shock-capturing viscosity are frozen. Every element linearization is
verified against finite differences in the test suite.

A Jacobian-free option (JFNK, :cite:p:`knoll2004`) computes the
matrix-vector product with a finite difference,

.. math::

   J v \approx \frac{R(U + \epsilon v) - R(U)}{\epsilon},

and uses the assembled (approximate) Jacobian only to build the preconditioner.
