Steady adjoint
==============

A converged state :math:`R(U, D) = 0` is a function of the design parameters :math:`D`, and so is a
coefficient :math:`C(U(D), D)`. Its total derivative follows from one linear solve that does
not depend on the number of parameters:

.. math::
   :label: eq-adjoint

   J^T\lambda = \Big(\frac{\partial C}{\partial U}\Big)^T, \qquad
   \frac{dC}{dD} = \frac{\partial C}{\partial D} - \lambda^T\frac{\partial R}{\partial D}.

This is the *discrete* adjoint: :math:`R` and :math:`C` are the computed residual and coefficient, so the
result is the gradient of the computed coefficient on the given grid, up to the convergence of the flow
and of the linear solve. The pieces are described elsewhere:

* :math:`J`, exact, with :math:`\tau_e`, shock capturing and the turbulence model differentiated
  (:doc:`spatial_discretization`), and the solution of the transposed system
  (:ref:`sec-linearized-solves`);
* :math:`\partial C/\partial U`, including the viscous force (:ref:`Wall forces <sec-force-derivatives>`).

Free-stream parameters
----------------------

The angles :math:`\alpha` and :math:`\beta`, the Mach number and the Reynolds number enter the residual through
the boundary states, the viscosity scaling :math:`M_\infty/Re`, the free-stream turbulence and the
reference values of the discretization, and the coefficients through the dynamic pressure and the force
directions. :math:`\partial R/\partial D` and :math:`\partial C/\partial D` are central differences at the fixed state
(:func:`~rans_warp.solver.adjoint.flow_partials`). They take two residual evaluations per parameter
and no flow solve. The state is smooth in these parameters at fixed :math:`U`, so the error is small
(1e-9 or less with the steps used). The Mach number derivative is at constant Reynolds
number, with the wall temperature ratio of isothermal walls fixed as well.

.. _sec-adjoint-walls:

Meaning of the field, and the wall
----------------------------------

A small source :math:`s` in the discrete equations, :math:`R(U) = s`, changes the coefficient by
:math:`\lambda\cdot s`. The components of :math:`\lambda` are therefore the effect of a unit source of mass,
momentum, energy and SA variable, whatever unknowns the solver uses.

At no-slip walls the momentum rows are replaced by :math:`\mathbf u = \mathbf u_w`, and the
entries of :math:`\lambda` there belong to that condition. The coefficient itself contains the original
rows: :math:`C = P - \sum_i\boldsymbol\ell_i\cdot\mathbf R_i`. Moving this term to the left of the adjoint
equation shows that the multiplier of the original momentum rows is :math:`\boldsymbol\ell_i`, for drag the
drag direction over :math:`q_\infty S`: momentum added at the wall goes entirely into the wall force.
The multiplier of a replaced energy or SA row is zero.
:func:`~rans_warp.solver.adjoint.adjoint_fields`, and with it the output files, use these values, which makes
the fields continuous up to the wall. On a turbulent plate the first node off the wall differs from the
wall value by 50 %, 10 % and 2 % with a first spacing of 5e-5, 1e-5 and 2e-6 (:math:`y^+` of
about 10, 2 and 0.4).

Unconverged states
------------------

If the residual is not zero, the coefficient would still change by about

.. math::

   \delta C = -\lambda^T R(U)

until convergence. ``rans-warp adjoint`` prints this estimate ("to convergence"). Gradients
are only meaningful if it is small compared with the changes of interest.

Limits
------

* Switches (the pressure sensor of the shock capturing, for example) make the coefficient only piecewise
  smooth. The adjoint gives the slope at the state; finite differences over a larger step can
  differ from it (:ref:`sec-results-adjoint`).
* Reconstructed viscous flux and SA-RC: one device only, with matrix-free products by reverse mode.
* Nodes equally far from two walls: the wall distance has a kink there, and the shape gradient takes the side of the
  wall found by the search.
