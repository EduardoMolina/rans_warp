.. _sec-design:

Shape design
============

``rans-warp design`` minimizes a force coefficient over the shape of the walls and, optionally, the angle of attack:

.. math::

   \min_{\mathbf d}\; C(\mathbf d)\quad\text{subject to}\quad R(U,\mathbf x(\mathbf d),\alpha)=0,\qquad
   \mathbf c_l\le \mathbf c(\mathbf d)\le\mathbf c_u,\qquad \mathbf d_l\le\mathbf d\le\mathbf d_u .

The constraints :math:`\mathbf c` are other force coefficients, the volume of the body and its thickness at given stations.

From the variables to the mesh
------------------------------

Free-form deformation (:mod:`rans_warp.design.ffd`) :cite:p:`sederberg1986` moves the wall nodes with a lattice of control points
:math:`\mathbf P_{ijk}` in a box around the wing:

.. math::

   \delta\mathbf x_w=\sum_{ijk}B_i(\xi)B_j(\eta)B_k(\zeta)\,\delta\mathbf P_{ijk},

with the Bernstein polynomials :math:`B` of the box coordinates of the undeformed node. The box is a frustum with chord along x,
span along y and thickness along z, by default fitted around the walls. One control point along the span
gives the same section everywhere, as an airfoil needs. The variables are:

* *shape*: displacement of a control point along z, in chords of the box at its span station. The first and the last chordwise
  station are held: moving them would rotate the section, which duplicates the angle of attack and the twist;
* *twist* of a span station, in degrees: a shear along z about the quarter chord,
  :math:`\delta z=-\theta(x-x_{c/4})`. The planform stays as it is. A true rotation would shorten the chord by
  :math:`1-\cos\theta`. The first span station has no twist variable, because the angle of attack does the same;
* *alpha*, the angle of attack.

The wall displacement :math:`D\mathbf d` moves the mesh through the linear map :math:`W` of :ref:`sec-mesh-motion`. Every design starts
from the undeformed mesh, so

.. math::

   \mathbf x(\mathbf d)=\mathbf x_0+WD\mathbf d,\qquad
   \frac{dC}{d\mathbf d}=D^TW^T\left[\frac{\partial C}{\partial\mathbf x}-\Lambda^T\frac{dR_w}{d\mathbf x}\right]_{\mathbf x(\mathbf d)}

is exact at every design. The bracket is the adjoint shape gradient (:ref:`sec-mesh-derivatives`) at the
deformed mesh, while :math:`D` and :math:`W` never change. Each force coefficient in the objective or the constraints takes one adjoint
solve per design, for any number of variables. The previous adjoint is the first guess.

Thickness and volume
--------------------

All variables move the wall along z only. This makes the geometric constraints linear (:mod:`rans_warp.design.geometry`):

* the volume is :math:`V=\oint z\,n_z\,dS=\sum_iw_iz_i`. Its weights depend on the x and y of the nodes, which are fixed.
  Side planes of constant y do not contribute, so a wing at a symmetry plane needs no cap;
* the thickness at a chord and span station is the distance between the points of the upper and lower side
  above each other. They are found on the undeformed wall and move with the FFD.

Both are relative to the undeformed body. The optimizer satisfies them exactly from its first feasible step on.

Flow of a new design
--------------------

The flow of the last accepted design starts that of the next one, with Newton's method and the exact Jacobian
(:mod:`rans_warp.solver.newton`). A transonic flow limits the change of shape it can take: if a shock has to
move by more than its thickness, the line search cuts the steps short. The change is then split into intermediate designs, each from a
linearly extrapolated state. If 15 Newton steps cover less than half of the change, or if the exact Jacobian is not available, pseudo-time stepping takes over. A design
without a converged flow, or with inverted cells, is reported to the optimizer as failed.

Optimizer
---------

The default is a trust-region SQP method (:mod:`rans_warp.design.sqp`) :cite:p:`nocedal2006`. With objective gradient
:math:`\mathbf g`, constraint Jacobian :math:`A` and a damped BFGS matrix :math:`B` of the Lagrangian
:math:`f-\boldsymbol\lambda\cdot\mathbf c`, each iteration solves

.. math::

   \min_{\mathbf p}\;\mathbf g^T\mathbf p+\tfrac12\mathbf p^TB\mathbf p,\qquad
   \mathbf c_l\le\mathbf c+A\mathbf p\le\mathbf c_u,\qquad \mathbf d_l\le\mathbf d+\mathbf p\le\mathbf d_u,\qquad
   \|\mathbf p\|_\infty\le\Delta .

* If the constraints cannot be met within :math:`\Delta`, a linear program first finds the smallest relaxation.
* The quadratic problem becomes a least-distance problem and is solved exactly by non-negative least squares
  :cite:p:`lawson1995`.
* A step is accepted if the merit function :math:`f+\mu\sum(\text{violation})` falls. A step rejected because a constraint is curved is
  repeated once with a second-order correction; without it, a curved equality such as constant lift
  forces tiny steps (the Maratos effect).
* A failed design shrinks :math:`\Delta` to a quarter of the step.

Trial points cost one flow, accepted points also the adjoints. The problem is scaled: variables by their limits, the objective by its first
value, force constraints by the size of their limits. The *optimality* in the output is the largest relative
improvement that the linear model promises for a feasible change of up to 1 in every scaled variable. It is zero at an optimum.

The trust region does not grow beyond its first size (``trust_radius``), because larger steps cost more in Newton iterations than they
save in designs.

``optimizer = "ipopt"`` uses IPOPT through the optional package ``cyipopt`` instead. It has no trust region; a failed design
shortens its step.

Smoothness
----------

The discrete residual is only piecewise smooth in the design: absolute values in :math:`\boldsymbol\tau` and in the far-field flux and the
ends of the shock sensor's ramp change branch cell by cell. The adjoint gives the exact slope on the branch of the current design. Across a
switch the slope of a coefficient jumps slightly, on the transonic airfoil of :ref:`sec-results-design` by 1e-3 to 1e-2 of its value. The
optimizer tolerates this, but it limits how small the optimality can get, and a comparison with finite differences needs small steps.

What the result means
---------------------

The method finds a local optimum of the discrete problem at one flow condition. Two consequences are well known:

* single-point drag minimization of a transonic section removes the shock at the design point and often makes the section worse
  at nearby Mach numbers and lift coefficients;
* the optimum exploits the discretization error of its grid. The gain should be confirmed on a finer grid.
