Spatial discretization
======================

.. admonition:: Status

   Elements and quadrature (M1), the scalar SUPG prototype (M2,
   :doc:`scalar_supg`), the inviscid (Euler) SUPG discretization with
   YZ\ :math:`\beta` shock capturing and weak boundary conditions (M3,
   :mod:`rans_warp.discretization.euler`) and the laminar viscous terms with
   strong no-slip walls (M5, :mod:`rans_warp.discretization.navier_stokes`)
   and the SA-neg model with conservative or pressure-primitive unknowns
   (M6, :mod:`rans_warp.discretization.rans`, :mod:`rans_warp.physics.variables`)
   are implemented.

Mesh and unknowns
-----------------

The domain is covered by an unstructured mesh of tetrahedra, pyramids,
prisms (wedges) and hexahedra, read from CGNS or SU2. The unknowns sit at
the mesh nodes (node-centered). By default they are the conservative
variables :math:`U = (\rho, \rho\mathbf u, \rho E, \rho\tilde\nu)`, and the
solution is approximated by continuous piecewise-linear functions,

.. math::

   U_h(\mathbf x, t) = \sum_{i} \phi_i(\mathbf x)\, U_i(t),

where :math:`\phi_i` is the P1 basis function of node :math:`i`: linear on
tetrahedra, trilinear on hexahedra, linear-times-bilinear on prisms and the
rational P1 basis on pyramids (see :doc:`elements`). Gradients
:math:`\nabla\phi_i` come from the inverse of the element Jacobian at each
quadrature point. The scheme is second-order accurate, :math:`O(h^2)`, for
smooth solutions. The unknowns can also be the pressure-primitive variables
(:ref:`sec-solution-variables`).

Nondimensionalization
---------------------

States are scaled with the free-stream density and speed of sound, so that
:math:`\rho_\infty = 1`, :math:`|\mathbf u_\infty| = M_\infty` and
:math:`p_\infty = 1/\gamma` (:class:`rans_warp.physics.gas.FreeStream`). The
free-stream velocity for angle of attack :math:`\alpha` and sideslip
:math:`\beta` is
:math:`M_\infty(\cos\alpha\cos\beta,\ -\sin\beta,\ \sin\alpha\cos\beta)`.

.. _sec-solution-variables:

Solution variables
------------------

:attr:`~rans_warp.discretization.euler.EulerSettings.variables` selects the
nodal unknowns :math:`X` that are linear inside each element:

* ``"conservative"`` (default): :math:`X = U`;
* ``"primitive"``: :math:`X = Q = (p, u, v, w, T, \tilde\nu)`, with the
  nondimensional temperature :math:`T = \gamma p/\rho` (1 in the free stream).

The equations are the same conservation laws in both cases. With primitive
unknowns the state and its gradient at a quadrature point are

.. math::

   Q_h = \sum_i \phi_i\, Q_i, \qquad U_h = U(Q_h), \qquad
   \partial_j U_h = M(Q_h)\, \partial_j Q_h, \qquad
   M = \frac{\partial U}{\partial Q},

with :math:`\rho = \gamma p/T`,

.. math::

   M = \begin{pmatrix}
   \rho_p & 0 & \rho_T & 0\\
   \rho_p\,\mathbf u & \rho I & \rho_T\,\mathbf u & 0\\
   \frac{1}{\gamma - 1} + \frac{|\mathbf u|^2}{2}\rho_p & \rho\,\mathbf u^T & \frac{|\mathbf u|^2}{2}\rho_T & 0\\
   \rho_p\tilde\nu & 0 & \rho_T\tilde\nu & \rho
   \end{pmatrix},
   \qquad \rho_p = \frac{\gamma}{T},\quad \rho_T = -\frac{\rho}{T}.

Every term of the residual (Galerkin, SUPG, shock capturing, viscous,
source, boundary fluxes) is evaluated from :math:`U_h` and
:math:`\nabla U_h` exactly as with conservative unknowns, so one set of
kernels serves both (:mod:`rans_warp.physics.variables`). The two choices
are second-order consistent perturbations of each other; both converge at
second order on the manufactured solutions (:doc:`../verification/index`).
:cite:t:`kamenetskiy2014` describe two SUPG codes that offer entropy and
pressure-primitive variables as alternatives to conservative ones.

The choice matters at no-slip walls. With conservative unknowns and
:math:`\rho\mathbf u = 0` at a wall node, the interpolated mass flux
:math:`(\rho\mathbf u)_h` inside the wall cells does not depend on the
wall-node density, and the wall pressure depends on it only through the
kinetic energy. The wall density is then held only by heat conduction and
the SUPG term. On the OAT15A airfoil the wall cooled to
:math:`T_w \approx 0.3` (the recovery temperature is about 1.09) and a wall
node next to the blunt trailing edge collapsed to zero density
(:doc:`../verification/index`). With primitive unknowns the wall pressure
and temperature enter :math:`\rho_h = \gamma p_h/T_h` and through it the mass,
momentum and energy fluxes of the wall cells. The wall conditions become
:math:`\mathbf u = \mathbf u_w` (and :math:`T = T_w` on isothermal walls),
and the wall pressure is an unknown of the continuity equation.

Euler residual
--------------

Multiplying the Euler equations by :math:`\phi_i`, integrating by parts and
adding the SUPG term of :cite:t:`brooks1982` and :cite:t:`shakib1991` and a
shock-capturing term gives the steady residual at node :math:`i`:

.. math::
   :label: eq-euler-residual

   R_i(U_h) = \sum_e \int_{\Omega_e} \Big[ -F_{\nabla\phi_i}(U_h)
      + A_{\nabla\phi_i}(U_h)\, \tau_e\, Z(U_h)
      + \nu_e\, \nabla\phi_i \cdot \nabla U_h
      - \phi_i S \Big]\, d\Omega
      + \int_{\Gamma} \phi_i\, \hat F(U_h, U_b, \mathbf n)\, d\Gamma .

Here :math:`F_{\mathbf n} = n_j F_j` is the inviscid flux projected on a
vector :math:`\mathbf n`, :math:`A_{\mathbf n} = \partial F_{\mathbf n}/\partial U`
its Jacobian, :math:`Z = A_j(U_h)\,\partial_j U_h - S` the strong residual of
the element, :math:`S(\mathbf x)` an optional source (used by manufactured
solutions), :math:`\tau_e` the stabilization matrix and :math:`\nu_e` the
shock-capturing viscosity. The pseudo-time term is added by the nonlinear
solver (:doc:`temporal_nonlinear`). The SA working variable
:math:`\rho\tilde\nu` is transported passively in M3.

Volume integrals use the element Gauss rules of degree 2 (exact for the P1
mass matrix); boundary integrals use face rules on triangles and
quadrilaterals with the traces of the cell basis (linear on triangles,
bilinear on quadrilaterals).

Stabilization matrix
--------------------

For each element, :math:`\tau_e` is computed once from the state at the
centroid :math:`U_c`:

.. math::

   \tau_e^{-1} = \sum_{k \in e} \big| A_{\nabla\phi_k}(U_c) \big|,

where :math:`\nabla\phi_k` is evaluated at the centroid and
:math:`|A_{\mathbf n}| = R\,|\Lambda|\,R^{-1}` is the matrix absolute value
from the eigen-decomposition of the projected flux Jacobian (eigenvalues
:math:`\mathbf u\cdot\mathbf n` (four times) and
:math:`\mathbf u\cdot\mathbf n \pm c|\mathbf n|`). To keep :math:`\tau_e^{-1}`
invertible at stagnation and sonic points, each eigenvalue gets a Harten
entropy fix,

.. math::

   |\lambda| \to \frac{\lambda^2 + \delta^2}{2\delta} \quad\text{if } |\lambda| < \delta,
   \qquad \delta = \epsilon\, c\, |\mathbf n|,

with :math:`\epsilon` = :attr:`~rans_warp.discretization.euler.EulerSettings.entropy_fix`
(default 0.1). In the variables
:math:`(\delta p/a, \rho\,\delta\mathbf u)` the sum of the
:math:`|A_n|` is a symmetric positive definite :math:`4\times 4` matrix, and
:math:`\delta\rho - \delta p/a^2` decouples from them, so
:func:`~rans_warp.physics.inviscid.abs_jacobian_inverse` gets
:math:`\tau_e` from a small :math:`LDL^T` factorization without pivoting. This
definition follows
:cite:t:`anderson2018` without the time-step term, which arrives with the
unsteady solver; the viscous term is described in :ref:`sec-viscous-terms`.

.. _sec-shock-capturing:

Shock capturing
---------------

SUPG alone does not keep the solution monotone across shocks. The options
add an isotropic term :math:`\nu_e\,\nabla\phi_i\cdot\nabla U_h` to every
equation, with a viscosity :math:`\nu_e` per element chosen by
:attr:`~rans_warp.discretization.euler.EulerSettings.sc_method`:
``"yzbeta"`` (default, below), ``"larsson"``
(:ref:`sec-larsson-sensor`, for viscous flows) or ``"pressure"``
(:ref:`sec-pressure-sensor`, which diffuses :math:`\rho h_t` instead of
:math:`\rho E`).

The YZ\ :math:`\beta` discontinuity-capturing viscosity of :cite:t:`tezduyar2006`
adds an isotropic diffusion that scales with the local strong residual:

.. math::

   \nu_e = C\, \|Y^{-1}Z\| \Big(\sum_j \|Y^{-1}\partial_j U_h\|^2\Big)^{\beta/2 - 1}
           \Big(\frac{h}{2}\Big)^{\beta},
   \qquad h = 2\Big(\sum_k |\mathbf j\cdot\nabla\phi_k|\Big)^{-1},\quad
   \mathbf j = \frac{\nabla\rho_h}{|\nabla\rho_h|}.

* :math:`Y = \operatorname{diag}(\rho_\infty,\ \rho_\infty v_{ref},\ \rho_\infty v_{ref},\ \rho_\infty v_{ref},\ (\rho E)_\infty)`
  with :math:`v_{ref} = \max(M_\infty, 1)` scales the five mean-flow components
  to comparable magnitude; the norms run over these components.
* :math:`h` is the element length in the direction of the density gradient.
* :math:`\beta = 1` gives sharper shocks, :math:`\beta = 2` smoother ones.
  The default averages the two viscosities
  (:attr:`~rans_warp.discretization.euler.EulerSettings.sc_beta` ``= None``).
* :math:`C` = :attr:`~rans_warp.discretization.euler.EulerSettings.sc_coefficient`
  (default 1).

Everything is evaluated at the element centroid. In viscous runs :math:`Z`
includes the reconstructed viscous term (:ref:`sec-viscous-terms`). Because
:math:`Z` is the strong residual, :math:`\nu_e = O(h^2)` for smooth solutions and the
second-order accuracy is kept (verified with manufactured solutions, see
:doc:`../verification/index`). When the scaled state varies by less than
:math:`10^{-10}` across the element (:math:`h_{\rho}\,\|Y^{-1}\nabla U_h\| < 10^{-10}`),
:math:`\nu_e` is set to zero, so that round-off in a uniform flow does not
produce a viscosity. The same holds when the density varies by less than
:math:`10^{-8}` of its value across the element
(:math:`|\nabla\rho_h| \le 10^{-8}\rho \max_k|\nabla\phi_k|`): then
:math:`\mathbf j` is the direction of round-off and :math:`h` would be an
arbitrary element length, up to the longest edge of a high-aspect-ratio cell.
This happens in an impulsive start with no-slip walls, where :math:`Z` is
large at the wall but the density is still uniform (on the OAT15A grid the
initial residual was :math:`3\times10^6` times larger than without shock
capturing). Shocks always carry a density jump, so they are not
affected.

Regularization of the :math:`\beta = 1` term
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Write :math:`d = (h/2)\,\|Y^{-1}\nabla U_h\|` for the scaled variation of the
state across the element and :math:`\nu_2 = \|Y^{-1}Z\|\,(h/2)^2` for the
:math:`\beta = 2` viscosity. The :math:`\beta = 1` viscosity of the formula
above is then :math:`\nu_1 = \nu_2 / d`. Near a uniform flow,
:math:`U_h = U_\infty + s\,\delta U`, both :math:`\|Z\|` and :math:`d` are
proportional to :math:`s`. :math:`\nu_1` therefore stays finite as
:math:`s \to 0`, and its value depends on the direction of the perturbation
:math:`\delta U`, not on its size: :math:`\nu_1` is not a smooth function of
the state there. In M3 this stalled Newton's method on smooth flows: on the
subsonic bump the residual stopped decreasing near :math:`10^{-3}` of its
initial value. The code uses instead

.. math::

   \nu_1 = \frac{\nu_2}{\sqrt{d^2 + \kappa^2}},

with :math:`\kappa` = :attr:`~rans_warp.discretization.euler.EulerSettings.sc_smoothing`
(default :math:`10^{-2}`).

* Where :math:`d \gg \kappa` (shocks, where :math:`d` is of the order of
  the scaled jump, 0.1 to 1), :math:`\nu_1` is the original term to a
  relative :math:`\kappa^2/(2d^2)`.
* Where :math:`d \ll \kappa` (near-uniform flow), :math:`\nu_1 \approx \nu_2/\kappa`.
  This is smooth and vanishes linearly with the perturbation.
* :math:`\nu_1` never exceeds the original term, so the order of accuracy of
  smooth solutions is unchanged.

:math:`\kappa = 0` restores the original term. Any :math:`\kappa` between
:math:`10^{-3}` and :math:`10^{-1}` removes the stall of the bump case. The
default :math:`10^{-2}` leaves the shock on the supersonic wedge
practically unchanged (see :doc:`../verification/index`).

.. _sec-larsson-sensor:

Larsson sensor (viscous flows)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

YZ\ :math:`\beta` follows the strong residual and the density gradient, and
both are large in boundary layers: on the OAT15A airfoil it nearly doubled
the drag (:doc:`../verification/index`). FUN3D's stabilized finite elements
:cite:p:`anderson2018` use instead the dilatation-vorticity sensor of
:cite:t:`larsson2011`, which switches on only in compression that is not
accompanied by vorticity:

.. math::

   \nu_e = C\,(|\mathbf u| + c)\,h_s\,\psi(\xi;\ 0.05,\ 0.1),
   \qquad
   \xi = \frac{\psi(-h_s\nabla\cdot\mathbf u;\ 0,\ 10^{-3})\,(-h_s\nabla\cdot\mathbf u)}
              {\operatorname{smax}(1.5\,|\boldsymbol\omega|\,h_s,\ 0.05\,c)},

* :math:`h_s = V_e/S_e`, the element volume over its surface area
  (:func:`~rans_warp.mesh.geometry.cell_volume_to_surface`): the shock is
  spread over about one element, :math:`h_s\,\Delta u/\nu \approx 1` with the
  velocity jump approximated by :math:`|\mathbf u| + c`.
* :math:`\psi(x;\ x_s,\ x_e)` is the smooth ramp, 0 below :math:`x_s`,
  :math:`(\sin\theta + 1)/2` with
  :math:`\theta = \tfrac{\pi}{2}(2x - x_s - x_e)/(x_e - x_s)` in between and 1
  above :math:`x_e`. The inner ramp replaces the sign test on the
  divergence (velocities in units of :math:`a_\infty`); the outer one keeps the
  switch off in smooth flow (:math:`\xi < 0.05`), which would otherwise make the
  scheme first order.
* :math:`\operatorname{smax}(a, b) = \tfrac12(a + b + \langle a - b\rangle)`
  with the smoothed absolute value
  :math:`\langle x\rangle = |x|` for :math:`|x| \ge \epsilon` and
  :math:`\tfrac12(x^2/\epsilon + \epsilon)` below, :math:`\epsilon = 0.01\,c`.
  The vorticity term turns the switch off in boundary layers; the
  :math:`0.05\,c` floor keeps :math:`\xi` bounded in irrotational flow.

The velocity gradient, :math:`|\mathbf u|` and :math:`c` are evaluated at the
element centroid. Unlike YZ\ :math:`\beta`, :math:`\nu_e` is bounded by the
element size even in the large far-field elements, and it is zero in
uniform flow, in expansions and in shear layers. FUN3D applies the
same viscosity to the gradient of its unknowns
:math:`(\rho, \mathbf u, T, \tilde\nu)`; here it acts on the conservative
gradient, like YZ\ :math:`\beta`, so that both options share one term and
its linearization.

.. _sec-pressure-sensor:

Pressure switch (Ahrabi and Mavriplis)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``sc_method = "pressure"`` follows section 3.2 of :cite:t:`ahrabi2020`:

.. math::

   \nu_e = C\,\psi(\epsilon_s;\ x_s,\ x_e)\,(|\mathbf u| + c)\,h_e, \qquad
   \epsilon_s = \begin{cases}
      \dfrac{\Delta p_s}{\Delta p_s + \kappa_s\,p_\infty} & \Delta p_s > 0 \\
      0 & \text{otherwise}
   \end{cases}, \qquad
   \Delta p_s = h_e\,\frac{\mathbf u\cdot\nabla p}{|\mathbf u|},

with :math:`h_e = (\sum_k |\nabla N_k|^2)^{-1/2}` (their eq. 32) and
everything at the element centroid. The switch acts only on compressions
along the streamline, so it is off in expansion fans. Unlike a switch on
the pressure gradient alone, it stays small where a smooth compression
changes the pressure by little across one cell. The term diffuses
:math:`\tilde Q = (\rho, \rho\mathbf u, \rho h_t, \rho\tilde\nu)`,

.. math::

   \nu_e \int \nabla\phi_i \cdot \nabla\tilde Q_h\, d\Omega, \qquad
   \nabla\tilde Q_h = \Big(I + e_4 \otimes \frac{\partial p}{\partial U}\Big)\nabla U_h,

so total enthalpy rather than total energy is diffused across the shock, as
the Rankine-Hugoniot relations require of a steady shock.

Three details are not given in the paper and are our choices:

* the unit streamline vector :math:`\mathbf u/|\mathbf u|` in
  :math:`\Delta p_s`, so that :math:`\epsilon_s` is dimensionless (the
  paper writes :math:`(u_i\partial_i p)h^e/((u_i\partial_i p)h^e + \kappa_s p_c)`);
* :math:`p_c = p_\infty`;
* the defaults :math:`\kappa_s = 0.5` (``sc_pressure_kappa``; the paper gives
  0.1 for strong to 1 for weak shocks) and
  :math:`(x_s, x_e) = (0.05, 0.2)` (``sc_pressure_ramp``).

:math:`\nu_e` is frozen in the Jacobian. The :math:`\rho h_t` form is
linearized exactly, including the derivative of :math:`\partial p/\partial U`.

Linearization
-------------

The Jacobian :math:`\partial R/\partial U` is assembled from hand-derived
element linearizations. :math:`\tau_e` and :math:`\nu_e` are *frozen*
(treated as constants); all other terms are linearized exactly. The
derivative of the SUPG term needs the second derivative of the flux,

.. math::

   \frac{\partial}{\partial U_b}\big(A_{\nabla\phi_a}(U)\, w\big)
   = A'_{\nabla\phi_a}[w]\, \phi_b,
   \qquad A'_{\mathbf n}[w] = \frac{\partial (A_{\mathbf n}(U)\,w)}{\partial U},

which is evaluated without forming a matrix
(:func:`rans_warp.physics.inviscid.flux_tensor_second`), using the symmetry of
the second derivative of the flux. Freezing :math:`\nu_e` makes the assembled
Newton method converge only linearly near the solution of a flow with
shocks. The nonlinear solver therefore switches to Jacobian-free products of
the full residual once the residual is small (:doc:`temporal_nonlinear`).
Each linearization is checked against central finite differences in
``tests/discretization/test_euler.py``.

Adjoint gradients need the derivative without frozen terms. With
:math:`c(U)` standing for the cell coefficients (:math:`\tau_e`,
:math:`\nu_e`, the strong-residual sources and the recovered velocity Hessian
of SA-RC),

.. math::

   J^T w = \Big(\frac{\partial R}{\partial U}\Big|_c\Big)^T w
         + \Big(\frac{\partial c}{\partial U}\Big)^T
           \Big(\frac{\partial R}{\partial c}\Big)^T w .

:class:`rans_warp.discretization.linearization.ResidualTape` evaluates this by
reverse-mode differentiation of the residual kernels. The inverse in
:math:`\tau_e = T^{-1}` and the least-squares solve of the Hessian recovery use
their analytic adjoints: :math:`\bar T = -\tau_e^T\, \bar\tau_e\, \tau_e^T`, and
for :math:`Z = B A^{-1}` with symmetric :math:`A`,
:math:`\bar B = \bar Z A^{-1}` and :math:`\bar A = -Z^T\bar B`. Strong rows are
part of the residual, so :math:`J^T` includes them.

:func:`rans_warp.discretization.linearization.exact_jacobian` assembles
:math:`J`. Without the reconstructed viscous flux and without SA-RC the
coefficients of a cell depend on its own nodes only, and the second term adds to
the blocks that the frozen Jacobian already has. For row :math:`a`, node
:math:`b` and :math:`T = \tau_e^{-1}`,

.. math::

   \int_{\Omega_e} \Big[ -A_{\nabla\phi_a}\tau_e\Big(\frac{\partial T}{\partial U_b}\,\tau_e Z
   + \mathbf e_6\frac{\partial S_{SA}}{\partial U_b}\Big)
   + (\nabla\phi_a\cdot\nabla U_h)\,\frac{\partial\nu_e}{\partial U_b}\Big]\, d\Omega ,

where :math:`S_{SA}` is the SA source in the strong residual. It costs about 1.5
times the frozen matrix to assemble. With the reconstructed viscous flux or
SA-RC the exact Jacobian couples nodes two or more cells apart; only products
are available then.

With primitive unknowns the Jacobian is taken with respect to :math:`Q`.
A nodal change :math:`\delta Q_b` changes the state and gradient at a
quadrature point by

.. math::

   \delta U_h = \phi_b\, M\,\delta Q_b, \qquad
   \delta(\partial_j U_h) = \partial_j\phi_b\, M\,\delta Q_b
      + \phi_b\, M'[\partial_j Q_h]\,\delta Q_b,

where :math:`M'[v]` is the derivative of :math:`M` along :math:`v`
(:func:`rans_warp.physics.variables.dcons_dprim_dir`). The element block is
therefore the conservative block times :math:`M`, plus :math:`\phi_b` times
the terms that depend on :math:`\nabla U` (the SUPG strong residual, shock
capturing and the viscous fluxes) applied to :math:`M'[\partial_j Q_h]`. The
viscous and SA tangents take :math:`(\delta U, \delta\nabla U)` as inputs and
need no change.

Boundary conditions
-------------------

All M3 conditions are weak: they enter only through the boundary flux
:math:`\hat F` of :eq:`eq-euler-residual`
(:class:`~rans_warp.discretization.euler.BCKind`). :math:`U_b` is the free-stream
state, unless it is set per node (manufactured solutions).

.. list-table::
   :header-rows: 1
   :widths: 22 45 33

   * - Kind
     - Flux :math:`\hat F`
     - Use
   * - ``farfield``
     - :math:`\tfrac12\big(F_n(U) + F_n(U_b)\big) - \tfrac12 |A_n(U_b)|\,(U_b - U)`
     - far field (characteristic, upwind in each wave)
   * - ``slip_wall``
     - :math:`(0,\ p\,\mathbf n,\ 0,\ 0)`
     - inviscid wall, symmetry plane
   * - ``supersonic_inflow``
     - :math:`F_n(U_b)`
     - all characteristics enter
   * - ``supersonic_outflow``
     - :math:`F_n(U)`
     - all characteristics leave (extrapolation)
   * - ``pressure_outlet``
     - :math:`F_n(U_o)`, :math:`U_o = U(\rho,\ \mathbf u,\ p_b)`
     - subsonic outflow at a fixed static pressure (interior density and
       velocity, pressure of :math:`U_b`)

The far-field flux linearizes the characteristic splitting about the
boundary state, so it is exact for :math:`U = U_b` and the free stream is
preserved to round-off on any mesh (tested). Markers not listed in the case
file take their condition from the CGNS ``BCType_t``
(:data:`~rans_warp.discretization.euler.CGNS_BC_KINDS`). In inviscid runs,
viscous walls become slip walls.

The pressure outlet imposes only the static pressure. The characteristic
far field imposes the free-stream value of the incoming acoustic invariant
:math:`p - \rho c\,u_n` instead, which is wrong where a boundary layer or
wake leaves the domain: on the laminar flat plate it raised the skin
friction downstream by up to 46 %, and pressure outlets on the outflow and
top boundaries brought it back within 2.4 % of Blasius
(:doc:`../verification/index`). The flux is linearized exactly; only the
energy component of :math:`U_o` depends on :math:`U` differently from
:math:`U` itself. The strong conditions of viscous runs
(``no_slip_adiabatic``, ``no_slip_isothermal``, ``dirichlet``) are described
in :ref:`sec-viscous-terms`, the ``wall_function`` of RANS runs in :ref:`sec-wall-function`.

.. _sec-viscous-terms:

Viscous terms (laminar Navier-Stokes)
-------------------------------------

Residual
^^^^^^^^

:class:`~rans_warp.discretization.navier_stokes.NavierStokesDiscretization`
adds the Galerkin form of the viscous fluxes :math:`F^v_j = G_j` of
:doc:`governing_equations` to the Euler residual :eq:`eq-euler-residual`:

.. math::
   :label: eq-ns-residual

   R_i \mathrel{+}= \sum_e \int_{\Omega_e} \partial_j\phi_i\, F^v_j(U_h, \nabla U_h)\, d\Omega
      - \int_{\Gamma_{\rm open}} \phi_i\, F^v_j(U_h, \nabla U_h)\, n_j\, d\Gamma .

:math:`F^v` is written directly in terms of the conservative state and its
gradient (:func:`rans_warp.physics.viscous.viscous_flux`). With
:math:`\partial_j u_i = (\partial_j(\rho u_i) - u_i\,\partial_j\rho)/\rho`,
:math:`T = \gamma p/\rho` and :math:`\partial_j T` from the chain rule, the
stress is
:math:`c_\mu\,\mu(T)\,(\partial_j u_i + \partial_i u_j - \tfrac23\,\partial_k u_k\,\delta_{ij})`
and the energy flux is :math:`u_i\tau_{ij} + c_q\,\mu\,\partial_j T`, with
:math:`c_\mu = M_\infty/Re` and :math:`c_q = c_\mu/((\gamma-1)Pr)`.

The boundary integral runs over far-field, supersonic and Dirichlet faces
("open" boundaries). It uses the gradient of the cell that owns the face,
evaluated at the face quadrature points. This one-sided gradient is only
first-order accurate, so an open boundary imposes no viscous condition of
its own. That is harmless where the viscous fluxes are negligible, as at a
far field. It is not consistent for manufactured solutions, which therefore
use Dirichlet conditions. The integral is omitted on slip walls and
symmetry planes (zero shear stress and heat flux) and on no-slip walls.

Stabilization
^^^^^^^^^^^^^

The SUPG matrix and the local time-step scale include the viscous
diffusivity :math:`\nu_v = c_\mu\mu/\rho\,\max(4/3,\ \gamma/Pr)`:

.. math::

   \tau_e^{-1} = \sum_{k \in e} \big| A_{\nabla\phi_k}(U_c) \big|
                + \nu_v \sum_{k\in e} |\nabla\phi_k|^2\, I,
   \qquad
   \Delta t_e = \Big(\sum_k |\mathbf u\cdot\nabla\phi_k| + c|\nabla\phi_k|
                + \nu_v |\nabla\phi_k|^2\Big)^{-1}.

The strong residual of the SUPG term must include the viscous part,
:math:`Z = A_j\,\partial_j U_h - \partial_j F^v_j - S`. Inside a linear
element the second-derivative part of :math:`\partial_j F^v_j` is lost.
Dropping the term altogether makes the scheme first-order accurate wherever
the viscous terms are significant and :math:`\tau_e` is not limited by its
viscous part. At low Mach numbers the acoustic eigenvalues dominate
:math:`\tau_e` even inside viscous layers. Following :cite:t:`jansen1999`,
the viscous flux is reconstructed at the nodes and the divergence of its
interpolant is used:

.. math::

   \partial_j F^v_j \approx \sum_{k \in e} \partial_j\phi_k\, \tilde F^v_{j,k} .

Jansen et al. use the lumped L2 projection of :math:`F^v(U_h, \nabla U_h)`.
That projection is one-sided at boundary nodes, and so only first-order
accurate there; this cost one order of accuracy in compressible Couette
flow. The code uses a least-squares patch recovery instead.
:math:`\tilde F^v_k` is the value at node :math:`k` of the linear function
that best fits the cell-centroid fluxes
:math:`F^v(U_c, \nabla U_h(\mathbf x_c))`, weighted by cell volume, over the
cells around the node. Boundary nodes use two rings of cells, because their
one-ring patch can be a single layer.

* Hexahedra have their most accurate gradient at the centroid, and the fit
  is exact for linear fluxes on any mesh.
* On tetrahedra, and on the triangular faces of prisms, the P1 gradient has
  no superconvergent point, so the reconstruction converges slowly there
  (tested).

The term is evaluated with the other cell coefficients and frozen in the
Jacobian, like :math:`\tau_e`. The shock-capturing sensor uses the same
strong residual. For comparison, the term can be switched off with
``viscous_strong_residual=False``.

Strong conditions
^^^^^^^^^^^^^^^^^

Viscous walls are strong conditions. At every node of a no-slip marker the
momentum equations are replaced by

.. math::

   R_{i,1+k} = (\rho u_k)_i - \rho_i\, u_{w,k},

where :math:`\mathbf u_w` is the wall velocity (zero unless the marker
moves). On isothermal walls the energy equation is replaced as well, by
:math:`R_{i,4} = (\rho E)_i - \rho_i\big(T_w/(\gamma(\gamma-1)) + \tfrac12|\mathbf u_w|^2\big)`.

* The continuity equation is kept at every wall node.
* On adiabatic walls the energy equation is kept too. Its natural boundary
  condition is :math:`\mathbf q\cdot\mathbf n = 0`, since the work
  :math:`u_i\tau_{ij}n_j` vanishes at a wall at rest.
* With ``wall_energy = "diffusive"`` the energy equation of adiabatic wall nodes
  keeps the viscous terms only,

  .. math::

     R_{i,4} = \int_\Omega \nabla\phi_i\cdot(\boldsymbol\tau\mathbf u - \mathbf q)\,d\Omega

  (and the body source, if any), without the convective, SUPG and
  shock-capturing terms. No energy is convected through a wall at rest, so the
  convective flux grows from zero across the first cells and the dropped terms
  act like a wall heat flux of second order in their height. See
  :ref:`sec-cold-wall-nodes` for the reason.
* ``dirichlet`` markers replace all equations: :math:`R_i = U_i - U_{b,i}`.
  Their faces carry the far-field flux, which only the free rows of nodes
  shared with other markers see.
* ``wall_function`` markers (:ref:`sec-wall-function`) replace the SA equation only; their momentum equations are kept
  and contain the friction.
* At nodes shared by several strong markers, no-slip wins over wall functions, these over Dirichlet,
  and isothermal over adiabatic.

The replaced rows are linear in :math:`U` and are linearized exactly. They
get no pseudo-time term (:doc:`temporal_nonlinear`).

With primitive unknowns (:ref:`sec-solution-variables`) the replaced rows
are :math:`R_{i,1+k} = u_{k,i} - u_{w,k}`, :math:`R_{i,4} = T_i - T_w`
(isothermal), :math:`R_{i,5} = \tilde\nu_i` (RANS) and
:math:`R_i = Q_i - Q(U_{b,i})` (Dirichlet). The same equations are kept
(continuity, and energy on adiabatic walls), now with the wall pressure and
the adiabatic wall temperature as their unknowns. The initial state keeps
the free-stream pressure at all wall nodes; with conservative unknowns
isothermal wall nodes keep the free-stream density instead.

.. _sec-cold-wall-nodes:

Cold wall nodes
^^^^^^^^^^^^^^^

The full energy equation of an adiabatic wall node has no lower bound for its
temperature where the first cells are coarse along the wall. The discrete
continuity equation only makes the mass flux through the first cell layer
vanish on average around the node. At a blunt trailing edge two cells high the
nodes above the corners move with the wake, and the node above the middle
moves towards the wall in return. Fluid enters the row of the middle wall node
at its own temperature and leaves it at the temperature of the warmer corners,
which takes heat from the node, and more of it the colder the node is. Only
heat conduction opposes this. It loses when the Peclet number of the flow
normal to the wall in the first cell, :math:`\rho |u_n| c_p h/k`, exceeds about
one. The temperature then falls towards zero, the density grows without bound,
and the continuity equation of the node has no solution.

This was found on the CRM wing-body of DPW-8 (:doc:`../verification/index`),
where :math:`|u_n| = 0.05\,a_\infty` one cell (:math:`y^+ \approx 1`) above the
trailing-edge base. The diffusive form removes the exchange from the row.

Wall forces
^^^^^^^^^^^

Before the replacement, the momentum residual at a wall node is the missing
boundary flux,
:math:`\mathbf R_i = \int_{\Gamma_w}\phi_i\,\boldsymbol\tau\cdot\mathbf n\,d\Gamma`.
:meth:`~rans_warp.discretization.navier_stokes.NavierStokesDiscretization.wall_forces`
returns, at each wall node, the force of the fluid on the wall and the
lumped wall area. The force is the pressure part
:math:`\int\phi_i\,p_h\mathbf n\,d\Gamma` plus the viscous part
:math:`-\mathbf R_i` (the discrete reaction). This is consistent with
discrete conservation and more accurate than one-sided wall gradients: on
Couette flow with 8 cells across the channel, the shear stress is exact to
0.2 % (tested). The wall-normal component of the viscous part also
contains the discretization error of the normal momentum balance.

.. _sec-force-derivatives:

Every force and moment coefficient is a weighted sum of these nodal forces,

.. math::

   C = \sum_i \boldsymbol\ell_i\cdot\Big(\int_{\Gamma}\phi_i\,(p_h - p_\infty)\,\mathbf n\,d\Gamma
   - \mathbf R_i\Big),

with constant :math:`\boldsymbol\ell_i` for lift and drag and one that is linear in the position for
moments. Its derivative with respect to the nodal unknowns, the right-hand side of an adjoint, is

.. math::

   \frac{\partial C}{\partial U_b} = \Big(\sum_i\int_{\Gamma}\phi_b\,\phi_i\,\boldsymbol\ell_i\cdot\mathbf n\,d\Gamma\Big)
   \frac{\partial p_b}{\partial U_b} - \big(J_w^T\,\boldsymbol\ell\big)_b ,

where :math:`J_w` is the exact Jacobian of the residual before the replacement of the wall rows and
:math:`\boldsymbol\ell` acts on the momentum rows of the wall nodes. The product comes from reverse
mode through the residual kernels, so the stabilization, shock capturing and the turbulence model are
differentiated as well (:func:`~rans_warp.post.forces.force_derivatives`).

Linearization of the viscous terms
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The Jacobian blocks of :eq:`eq-ns-residual` are

.. math::

   \frac{\partial R_a}{\partial U_{b,c}} = \int \partial_j\phi_a\,
      \delta F^v_j\big[\delta U = \phi_b\,\mathbf e_c,\ \delta(\nabla U) = \nabla\phi_b\otimes\mathbf e_c\big],

where :math:`\delta F^v` is the forward-mode tangent of
:func:`rans_warp.physics.viscous.viscous_flux_tangent`. The tangent is
hand-written and checked against complex-step derivatives. The volume integrals
use its parts, the derivatives by the state and by the gradient in one direction
(:func:`rans_warp.physics.viscous.viscous_flux_dstate`,
:func:`rans_warp.physics.viscous.viscous_flux_dgradient`), as described in
:ref:`sec-element-integration`. The boundary integral is linearized with the
tangent, over the nodes of the owning cell. Two checks
(``tests/discretization/test_navier_stokes.py``):

* the assembled Jacobian matches central differences of the residual, with
  every boundary condition;
* the momentum block of a fluid at rest equals the compressible Stokes
  stiffness matrix that ``warp.fem`` assembles on tetrahedra and hexahedra.

.. _sec-element-integration:

Element integration
-------------------

The residual and Jacobian are computed in raw Warp kernels, one launch per
element type for the residual, with one thread per element. The volume
integrand depends on the unknowns :math:`X` of an element only through their
value and gradient at the quadrature point, whatever the number of nodes. With
the flux tensor :math:`P` that multiplies :math:`\nabla\phi_a` and the source
:math:`s`, a block of the element matrix is

.. math::

   K_{ab} = \sum_q w_q \Big[\nabla\phi_a\cdot\Big(\phi_b\,\frac{\partial P}{\partial X}
      + \partial_k\phi_b\,\frac{\partial P}{\partial(\partial_k X)}\Big)
      - \phi_a\Big(\phi_b\,\frac{\partial s}{\partial X}
      + \partial_k\phi_b\,\frac{\partial s}{\partial(\partial_k X)}\Big)\Big] .

A first kernel evaluates these derivatives once per quadrature point, along the
six components of :math:`X` and of its gradient in each direction, and a second
one, the same for all equations, combines them for every pair of nodes
(:mod:`rans_warp.discretization.element_matrix`). Residual
contributions are scattered to the nodes with atomic adds. Jacobian blocks
are scattered into the fixed BSR pattern, whose element-to-block map is built
once at setup. Boundary faces have their own kernels, one per face type. The
per-element coefficients :math:`\tau_e`, :math:`\nu_e` and the local
time-step scale are computed in a separate kernel, so the residual, Jacobian
and JFNK products share them (see :doc:`../developer_guide/architecture`).

.. note::

   In the laminar flat-plate case (Mach 0.2) the nonlinear solver stalls
   when shock capturing is on, and converges without it. A likely cause,
   not yet confirmed, is the length scale :math:`h`: it follows the density
   gradient, whose direction is ill-defined in a low-Mach boundary layer,
   so :math:`\nu_e` can be noisy from cell to cell. Subsonic viscous cases therefore run without shock
   capturing for now. A robust sensor for transonic viscous flow is an open
   item for M6/M7.
