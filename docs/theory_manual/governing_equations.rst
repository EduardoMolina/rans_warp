Governing equations
===================

.. admonition:: Status

   Model definition. The inviscid terms (M3) and the laminar viscous terms
   (M5, :mod:`rans_warp.physics.viscous`) are implemented; the turbulence
   model follows in M6.

Conservation form
-----------------

The compressible RANS equations and the Spalart-Allmaras transport equation
are solved as one fully coupled system for the conservative state

.. math::

   U = \begin{pmatrix} \rho \\ \rho u_1 \\ \rho u_2 \\ \rho u_3 \\ \rho E \\ \rho\tilde\nu \end{pmatrix},

written in conservation form as

.. math::
   :label: eq-conservation

   \frac{\partial U}{\partial t}
   + \frac{\partial F_j(U)}{\partial x_j}
   - \frac{\partial G_j(U, \nabla U)}{\partial x_j}
   = S(U, \nabla U, d),

with summation over :math:`j = 1, 2, 3`. :math:`F_j` are the inviscid
fluxes, :math:`G_j` the viscous (and turbulent diffusion) fluxes, :math:`S`
the turbulence-model source and :math:`d` the distance to the nearest wall.
The layout of :math:`U` in memory is given by :class:`rans_warp.types.Var`.

Inviscid fluxes
---------------

.. math::

   F_j = \begin{pmatrix}
      \rho u_j \\
      \rho u_1 u_j + p\,\delta_{1j} \\
      \rho u_2 u_j + p\,\delta_{2j} \\
      \rho u_3 u_j + p\,\delta_{3j} \\
      (\rho E + p)\, u_j \\
      \rho \tilde\nu\, u_j
   \end{pmatrix},
   \qquad
   p = (\gamma - 1)\left(\rho E - \tfrac12 \rho u_k u_k\right),

for a calorically perfect gas, :math:`\gamma = 1.4` for air (:ref:`other gases <sec-heavy-gas>`). The flux Jacobians
:math:`A_j = \partial F_j / \partial U` are needed both by the SUPG
stabilization and by the Newton linearization.

Viscous fluxes
--------------

.. math::

   G_j = \begin{pmatrix}
      0 \\
      \tau_{1j} \\
      \tau_{2j} \\
      \tau_{3j} \\
      u_k \tau_{kj} - q_j \\
      \dfrac{1}{\sigma}\left(\mu + \rho\tilde\nu f_n\right)\dfrac{\partial\tilde\nu}{\partial x_j}
   \end{pmatrix}.

The stress tensor uses the Boussinesq hypothesis with the total viscosity
:math:`\mu + \mu_t`,

.. math::

   \tau_{ij} = (\mu + \mu_t)\left(\frac{\partial u_i}{\partial x_j}
              + \frac{\partial u_j}{\partial x_i}
              - \frac{2}{3}\frac{\partial u_k}{\partial x_k}\delta_{ij}\right),

optionally augmented by the quadratic constitutive relation (QCR2000, see
:doc:`turbulence_model`). The heat flux is

.. math::

   q_j = -c_p\left(\frac{\mu}{Pr} + \frac{\mu_t}{Pr_t}\right)\frac{\partial T}{\partial x_j},
   \qquad Pr = 0.72 \text{ (air)},\; Pr_t = 0.9,

and the molecular viscosity follows Sutherland's law,
:math:`\mu/\mu_{ref} = (T/T_{ref})^{3/2}\,(T_{ref} + S_c)/(T + S_c)` with
:math:`S_c = 110.4\,\mathrm{K}` for air.

.. _sec-heavy-gas:

Heavy gases
-----------

Some wind tunnels use a gas with a low speed of sound. The NASA Transonic Dynamics Tunnel had R-12 until 1996 and has R-134a since. In this code a gas is given by
three numbers (:data:`~rans_warp.physics.gas.FLUIDS`, from the conditions of the tests in :cite:t:`heeg2015`, table 4):

.. list-table::
   :header-rows: 1

   * - Gas
     - :math:`\gamma`
     - :math:`Pr`
     - :math:`S_c`
   * - Air
     - 1.4
     - 0.72
     - 110.4 K
   * - R-134a (95 % pure)
     - 1.113
     - 0.683
     - 243.37 K
   * - R-12
     - 1.136
     - 0.755
     - 251.18 K

The equation of state is still :math:`p=\rho R T` with constant specific heats. :math:`\gamma` and :math:`Pr` of the real gases change with temperature and pressure: the
same table has 1.116 and 0.674 for another test in R-134a, 1.2 K warmer and at a lower pressure. The turbulence model and :math:`Pr_t` are the same for all gases.

What changes with the gas at fixed Mach and Reynolds number:

* The compression of the flow. In linear subsonic flow :math:`\gamma` drops out at a given Mach number: pressure coefficients and generalized forces per dynamic pressure
  are the same. It matters where the local Mach number varies much; in the transonic small-disturbance equation it appears as
  :math:`(\gamma+1)M_\infty^2`, which is 12 % smaller in R-134a than in air, so shocks differ in place and strength.
* The temperature. :math:`T` rises by only :math:`\tfrac{\gamma-1}{2}M^2`, less than a third of the rise in air, so a boundary layer is nearly isothermal.
* In flutter, the density at a given dynamic pressure, :math:`\rho=2q/(M a)^2`. The speed of sound of R-134a is about half that of air, so its density is about four times
  as high: the ratio of structural to fluid mass and the reduced frequency change. This enters through ``[flutter]`` and not through the flow solution (:doc:`aeroelasticity`).

Nondimensionalization
---------------------

Variables are scaled with free-stream density :math:`\rho_\infty`, free-stream
speed of sound :math:`a_\infty`, free-stream temperature :math:`T_\infty`,
free-stream viscosity :math:`\mu_\infty`, and the grid length unit
:math:`L_{ref}`:

.. math::

   \rho^* = \frac{\rho}{\rho_\infty},\quad
   u_i^* = \frac{u_i}{a_\infty},\quad
   p^* = \frac{p}{\rho_\infty a_\infty^2},\quad
   T^* = \frac{T}{T_\infty},\quad
   x_i^* = \frac{x_i}{L_{ref}},\quad
   t^* = \frac{t\, a_\infty}{L_{ref}}.

The free-stream state is then :math:`\rho^*_\infty = 1`,
:math:`p^*_\infty = 1/\gamma`, :math:`|u^*_\infty| = M_\infty`, and the
viscous terms are multiplied by :math:`M_\infty / Re`, where
:math:`Re = \rho_\infty U_\infty L_{ref}/\mu_\infty` is the Reynolds number
per grid unit. The asterisks are dropped elsewhere in this manual.

With these scales the temperature is :math:`T = \gamma p/\rho` (1 in the free
stream), :math:`c_p = 1/(\gamma - 1)`, and the laminar fluxes read

.. math::

   \tau_{ij} = c_\mu\, \mu\left(\frac{\partial u_i}{\partial x_j}
              + \frac{\partial u_j}{\partial x_i}
              - \frac{2}{3}\frac{\partial u_k}{\partial x_k}\delta_{ij}\right),
   \qquad
   -q_j = c_q\, \mu\, \frac{\partial T}{\partial x_j},
   \qquad
   c_\mu = \frac{M_\infty}{Re},\quad c_q = \frac{c_\mu}{(\gamma - 1)Pr},

with :math:`\mu = T^{3/2}(1 + S)/(T + S)`, :math:`S = S_c/T_\infty`
(Sutherland's law; :math:`T_\infty = 288.15` K by default), or :math:`\mu = 1`
(:class:`~rans_warp.physics.viscous.ViscousGas`).

Unsteady (URANS) form
---------------------

URANS uses the same equations with the physical time derivative discretized
by BDF2 (:doc:`temporal_nonlinear`). The mesh is fixed; moving and deforming
meshes are outside the current scope.
