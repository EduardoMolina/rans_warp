Linearized frequency domain
===========================

Flutter and gust analyses need the loads on a body in small harmonic motion, for many modes and frequencies. The
linearized frequency-domain (LFD) method :cite:p:`hall1989` gets each of them from one complex linear system about the steady flow,
without integrating several periods in time (``rans-warp lfd``, :mod:`rans_warp.solver.lfd`). It is the
small-amplitude limit of the time-dependent discretization on a moving mesh, which comes first.

.. _sec-moving-mesh:

The equations on a moving mesh
------------------------------

The nodes move with the velocities :math:`\mathbf w_a`, and :math:`\mathbf w=\sum_a\phi_a\mathbf w_a`. Let :math:`\dot U` be the time derivative
of the conservative state *at the moving nodes*. The equations are

.. math::

   \dot U + (A_j - w_j)\,\partial_j U - \partial_j F^v_j - S = 0 .

The semi-discrete residual (:func:`~rans_warp.discretization.unsteady.unsteady_residual`) adds to the steady one of
:doc:`spatial_discretization`:

.. math::

   \int_\Omega \Big[(\mathbf w\cdot\nabla\phi_a)(U-U_a) + \phi_a\big(\dot U + (\nabla\cdot\mathbf w)(U-U_a)\big)\Big] d\Omega
   - \int_\Gamma \phi_a\,w_n(\hat U - U_a)\,d\Gamma .

The time derivative and the mesh velocity also enter the strong residual
:math:`Z=\dot U+(A_j-w_j)\partial_jU-S` of the stabilization, whose test function becomes
:math:`(A_{\nabla\phi_a}-\mathbf w\cdot\nabla\phi_a)\,\tau_e`. This gives the *consistent* SUPG mass matrix: it is not symmetric, and
without its stabilization part the scheme would lose accuracy in unsteady flow.

**Geometric conservation law.** The terms with the nodal value :math:`U_a` integrate to zero by the divergence theorem, and
subtracting them in this form makes every new term vanish for constant :math:`U`. A uniform flow therefore
stays uniform for any motion of any cell type and with any time integration. No special averaging of the mesh velocities is needed
(compare :cite:t:`farhat2001`).

**Change of observer.** The coefficients :math:`\tau_e` and :math:`\nu_e` are those of the steady scheme for an observer who moves with the cell. The state is
transformed to the frame of the cell velocity, and :math:`\tau_e` back. The residual of a flow and a mesh that move together
is then the steady one, to round-off. :math:`\tau_e` contains no term in the time step, so the
semi-discrete equations do not depend on the time integration, and the LFD equations below have only one frequency-dependent term.

**Walls.** The fluid moves with the wall. The slip-wall flux gets the work of the pressure, :math:`p\,w_n`. At no-slip nodes :math:`\mathbf u=\mathbf w`
replaces the momentum rows, and the energy row of an adiabatic wall gets the work of the wall reaction :math:`\mathbf R_m` (the momentum
rows before the replacement), :math:`-\mathbf w\cdot\mathbf R_m+\tfrac12|\mathbf w|^2R_\rho`.

The rotation correction (RC) is refused: its strain-rate derivative has a time derivative and frame terms that are not
implemented.

Linearization
-------------

With the displacement :math:`\operatorname{Re}(\hat{\mathbf x}\,e^{st})`, the mesh velocity is :math:`\operatorname{Re}(s\hat{\mathbf x}\,e^{st})`
and the state at the moving nodes responds with :math:`\operatorname{Re}(\hat X e^{st})`:

.. math::

   (J+sM)\,\hat X = -\Big(\frac{\partial R}{\partial\mathbf x} + s\,\frac{\partial R}{\partial\mathbf w}\Big)\hat{\mathbf x},
   \qquad s=i\omega .

* :math:`J` is the exact Jacobian of the steady residual (:ref:`sec-results-linearized`).
* :math:`M=\partial R/\partial\dot X` is assembled exactly (:func:`~rans_warp.discretization.unsteady.mass_matrix`). The residual is linear in
  :math:`\dot U`; the change of variables for the pressure-primitive unknowns is included.
* :math:`(\partial R/\partial\mathbf x)\hat{\mathbf x}` is the product of :doc:`mesh_derivatives`, with the change of the wall distance.
* :math:`(\partial R/\partial\mathbf w)\hat{\mathbf x}` comes from central differences in the mesh velocity
  (:func:`~rans_warp.discretization.unsteady.residual_velocity_product`), with the strong boundary rows differentiated as well.

None of the four depends on the frequency, so each further frequency costs a factorization and a linear solve per mode.

**Loads.** The coefficients depend on all four arguments of the residual, because the viscous force is the reaction of the
wall rows, which contain the mass matrix and the mesh velocity:

.. math::

   \hat C = \Big(\frac{\partial C}{\partial X}+s\frac{\partial C}{\partial\dot X}\Big)\hat X
          + \Big(\frac{\partial C}{\partial\mathbf x}+s\frac{\partial C}{\partial\mathbf w}\Big)\hat{\mathbf x} .

The moment center moves with the body. Lift and drag refer to the free stream, which does not move.

**Validity.** The result is exact for the discrete equations as the amplitude goes to zero. Shock motion is included, as the linearized
pressure peak at the smeared shock, as long as the shock moves by less than its width. Large separation, and
buffet in particular, is outside its range.

Complex linear solver
---------------------

:class:`~rans_warp.solver.frequency.FrequencySolver` runs flexible GMRES in complex arithmetic on pairs of real vectors.
The preconditioner is a factorization of the *real* matrix :math:`J+\theta\omega M` (``shift`` :math:`=\theta`, default 1), applied to
the real and the imaginary part. It is built in the storage of the factors (:ref:`sec-staged`). The factorizations and the halo exchanges are those of the steady and adjoint solvers, and a complex vector costs
twice the memory of a real one (:ref:`sec-one-basis`). The first guess at a frequency is the response at the previous one.

.. _sec-bdf2-reference:

Reference: BDF2 at small amplitude
----------------------------------

:func:`~rans_warp.solver.bdf2.solve_bdf2` integrates the same residual with second-order backward differences for the state and
the node positions. It is a verification tool, not a production solver. For :math:`e^{i\omega t}` the difference formula is a multiplication by

.. math::

   s_{\Delta t} = \frac{3-4e^{-i\omega\Delta t}+e^{-2i\omega\Delta t}}{2\Delta t} = i\omega + O(\omega^3\Delta t^2),

so the LFD solution with :math:`s=s_{\Delta t}` is the periodic solution of the BDF2 equations at small amplitude *for any time step*. The gate
(``scripts/lfd_check.py``) uses this: it compares amplitude and phase to many digits with few steps per period. The difference
between :math:`s_{\Delta t}` and :math:`i\omega` is the temporal error of the time integration, which LFD does not have.

SA without :math:`f_{t2}` has a small step in its residual where :math:`\tilde\nu` changes sign at a cell center (:ref:`slope at zero <sec-sa-slope-jump>`).
During a motion the solution crosses such places, and a time step that ends inside one stalls at the height of the step: Newton's method alternates between the two sides.
With ``stall_tol`` the integration accepts such a time step if its residual has fallen by that factor, goes on, and lists it in ``BDF2Result.stalled``. It is off by
default. The gate uses 1e-3 (``--stall-tol``), reports the stalled time steps, and still requires that the loads agree with LFD to 1e-3. A smaller amplitude avoids the
crossings: on ONERA M6 no cell center changes sign below 2.7e-6 radians (:ref:`sec-results-lfd`).
