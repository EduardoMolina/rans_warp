Aeroelasticity
==============

A flexible wing in a flow is linear for small motions about its steady state. The structure is described by a few motions,
usually its natural modes; the flow answers each of them with forces that depend on the frequency; and flutter is where the coupled
system starts to oscillate without damping. The three parts are independent of each other: the forces are computed once per Mach number, after which every
mass, stiffness and density takes a fraction of a second.

.. _sec-structure:

Structure
---------

The displacement is :math:`\sum_i\boldsymbol\varphi_i(\mathbf x)\,\xi_i(t)`, with

.. math::

   M\ddot\xi + C\dot\xi + K\xi = \mathbf f, \qquad f_i = \sum_a\boldsymbol\varphi_i(\mathbf x_a)\cdot\mathbf F_a ,

where :math:`\mathbf F_a` are the aerodynamic forces at the wall nodes. For natural modes the matrices are diagonal, but they need not be.
A motion is a rigid one, known everywhere, or a set of displacements at structural points (:mod:`rans_warp.aeroelastic.structure`).

From structural points to the wall
----------------------------------

The points of a finite-element model are neither the nodes of the wall nor on it. A linear map :math:`H` takes their displacements to the wall,
:math:`\mathbf u_a=H\mathbf u_s`. The forces go back with its transpose, :math:`\mathbf f_s=H^T\mathbf F_a`, so that the virtual work is the same on both
sides for every displacement and every force (:mod:`rans_warp.aeroelastic.transfer`):

.. math::

   \mathbf f_s\cdot\mathbf u_s = \mathbf F_a\cdot H\mathbf u_s = \mathbf F_a\cdot\mathbf u_a .

In generalized coordinates the transpose is implicit: the same :math:`\boldsymbol\varphi_i(\mathbf x_a)=H\boldsymbol\varphi_i^s` moves the
wall and weights the forces.

``"plate"`` is the infinite-plate spline :cite:p:`harder1972`. The points lie in a plane with coordinates :math:`(\eta_1,\eta_2)`, and

.. math::

   u(\boldsymbol\eta) = a_0 + \mathbf a\cdot\boldsymbol\eta + \sum_s b_s\,r_s^2\ln r_s^2, \qquad \sum_s b_s = 0,\quad \sum_s b_s\boldsymbol\eta_s = 0 ,

for each component. A wall node at the height :math:`h` over the plane also follows the rotation of the plate,
:math:`-h\,\nabla w` in the plane. ``"volume"`` uses :math:`r_s` in three dimensions, for points that are not in one plane.
Both reproduce linear functions, hence all translations and small rotations, and so conserve the total force and moment as well.

.. _sec-gaf:

Generalized aerodynamic forces
------------------------------

For the motion :math:`\operatorname{Re}(\boldsymbol\varphi_j e^{i\omega t})` of the walls, the mesh deforms by the linear map of the mesh motion
(:doc:`mesh_derivatives`), and one solution of the linearized equations (:doc:`lfd`) gives the response of the flow. The forces per unit dynamic pressure are

.. math::

   Q_{ij}(k) = \frac1{q_\infty}\Big[\sum_a\boldsymbol\varphi_i(\mathbf x_a)\cdot\hat{\mathbf F}_a^{(j)}\Big], \qquad k=\frac{\omega c}{2V} ,

with the exact derivatives of the discrete wall forces, viscous ones included. :math:`\hat{\mathbf F}` contains the change of the steady pressure forces by the
rotation and stretching of the wall. A matrix of :math:`n` modes takes :math:`n` linear solves per frequency (:mod:`rans_warp.aeroelastic.gaf`).

The weights :math:`\boldsymbol\varphi_i` stay with the nodes, so the matrix is the derivative of
:math:`\sum_a\boldsymbol\varphi_i(\mathbf x_a)\cdot\mathbf F_a` as the wall moves. For small motions about a loaded shape the change of the *direction* of the
displacement with the amplitude (large rotations) is not included.

.. _sec-pk:

Flutter: the p-k method
-----------------------

With :math:`\xi=\operatorname{Re}(\hat\xi e^{pt})`, the coupled system is the nonlinear eigenvalue problem

.. math::

   \big[p^2M+pC+K-q\,Q(k)\big]\hat\xi=0,\qquad k=\frac{\operatorname{Im}(p)\,c}{2V}.

:math:`Q` is known for undamped oscillations only. Taking it at the frequency of a damped one is the p-k approximation :cite:p:`hassig1971`. It is exact
where :math:`\operatorname{Re}p=0`, so the flutter point has no error from it. Between the computed frequencies :math:`Q` is a cubic spline through the samples and
their mirror images :math:`Q(-k)=\overline{Q(k)}`.

:func:`~rans_warp.aeroelastic.flutter.flutter_sweep` raises the dynamic pressure from zero at a fixed Mach number. A second quantity is held fixed: the density,
so that the velocity grows with :math:`\sqrt q`, or the velocity, so that the density grows with :math:`q`. Each root starts from a natural frequency and is
followed in steps that are halved when its value or shape changes by more than 5 %; at each step :math:`k` is iterated to the root's own frequency
with a secant method. A root that crosses :math:`\operatorname{Re}p=0` is a flutter point, located to round-off. Static divergence is where
:math:`K-qQ(0)` is singular.

**Validity.** The flow is linearized about the steady flow over the *undeformed* shape. For a wing under load the static deformation can change the
flutter point; a symmetric wing at zero incidence has none. The amplitude is small, so that limit cycles are outside the method, and so are flows with
large separation (:doc:`lfd`). The gas is air with :math:`\gamma=1.4`, whereas some wind-tunnel tests use heavy gases.

Wing grids
----------

:func:`~rans_warp.mesh.wing.wing_mesh` makes hexahedral grids for inviscid flow around trapezoidal wings, for the test case below. O-grids of
the sections come from a Joukowski map, in which a thin airfoil is nearly a circle. Beyond the tip the interior of the last section is meshed too, so that
the flat tip has no collapsed cells.

:func:`~rans_warp.mesh.wing.viscous_wing_mesh` makes grids with a boundary layer. The sections are C-grids with a cut along the wake, because the thin
cells of an O-grid would have an angle of almost 180° at the sharp trailing edge. Grid lines leave the wall along its normal and fan out with the distance.
The flat tip has the same wall spacing, in the direction of the span and across the thickness. With ``tip="round"``, half of the
grid of the last section is turned about its chord line instead, which makes the tip half a body of revolution with the same wall spacing;
at incidence, the flow around the edges of a flat tip can keep a turbulent transonic case from converging.
``wake_spread`` lets the cells of the wake thicken with the distance behind the trailing edge. Without it they are as thin at the far field as
at the wall: for a first cell at :math:`y^+ = 1`, up to millions of times longer than thick.
