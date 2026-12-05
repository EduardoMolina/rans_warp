Spatial discretization
======================

.. admonition:: Status

   Elements and quadrature (M1), the scalar SUPG prototype (M2,
   :doc:`scalar_supg`) and the inviscid (Euler) SUPG discretization with
   YZ\ :math:`\beta` shock capturing and weak boundary conditions (M3) are
   implemented in :mod:`rans_warp.discretization.euler`. Viscous terms
   and no-slip walls follow in M5, the turbulence model in M6.

Mesh and unknowns
-----------------

The domain is covered by an unstructured mesh of tetrahedra, pyramids,
prisms (wedges) and hexahedra, read from CGNS or SU2. The unknowns are the
conservative variables :math:`U = (\rho, \rho\mathbf u, \rho E, \rho\tilde\nu)`
at the mesh nodes (node-centered), and the solution is approximated by
continuous piecewise-linear functions,

.. math::

   U_h(\mathbf x, t) = \sum_{i} \phi_i(\mathbf x)\, U_i(t),

where :math:`\phi_i` is the P1 basis function of node :math:`i`: linear on
tetrahedra, trilinear on hexahedra, linear-times-bilinear on prisms and the
rational P1 basis on pyramids (see :doc:`elements`). Gradients
:math:`\nabla\phi_i` come from the inverse of the element Jacobian at each
quadrature point. The scheme is second-order accurate, :math:`O(h^2)`, for
smooth solutions.

Nondimensionalization
---------------------

States are scaled with the free-stream density and speed of sound, so that
:math:`\rho_\infty = 1`, :math:`|\mathbf u_\infty| = M_\infty` and
:math:`p_\infty = 1/\gamma` (:class:`rans_warp.physics.gas.FreeStream`). The
free-stream velocity for angle of attack :math:`\alpha` and sideslip
:math:`\beta` is
:math:`M_\infty(\cos\alpha\cos\beta,\ -\sin\beta,\ \sin\alpha\cos\beta)`.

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
(default 0.1). The :math:`6\times 6` inverse uses
:func:`warp.fem.linalg.inverse_qr`. This definition follows
:cite:t:`anderson2018` without the viscous and time-step terms, which arrive with
the viscous and unsteady solvers.

Shock capturing (YZ\ :math:`\beta`)
-----------------------------------

SUPG alone does not keep the solution monotone across shocks. The
YZ\ :math:`\beta` discontinuity-capturing viscosity of :cite:t:`tezduyar2006`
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

Everything is evaluated at the element centroid. Because :math:`Z` is the
strong residual, :math:`\nu_e = O(h^2)` for smooth solutions and the
second-order accuracy is kept (verified with manufactured solutions, see
:doc:`../verification/index`). When the scaled state varies by less than
:math:`10^{-10}` across the element (:math:`h_{\rho}\,\|Y^{-1}\nabla U_h\| < 10^{-10}`),
:math:`\nu_e` is set to zero, so that round-off in a uniform flow does not
produce a viscosity.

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

which is evaluated with
:func:`rans_warp.physics.inviscid.flux_jacobian_dir`, using the symmetry of
the second derivative of the flux. Freezing :math:`\nu_e` makes the assembled
Newton method converge only linearly near the solution of a flow with
shocks. The nonlinear solver therefore switches to Jacobian-free products of
the full residual once the residual is small (:doc:`temporal_nonlinear`).
Each linearization is checked against central finite differences in
``tests/discretization/test_euler.py``.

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

The far-field flux linearizes the characteristic splitting about the
boundary state, so it is exact for :math:`U = U_b` and the free stream is
preserved to round-off on any mesh (tested). Markers not listed in the case
file take their condition from the CGNS ``BCType_t``
(:data:`~rans_warp.discretization.euler.CGNS_BC_KINDS`). In inviscid runs,
viscous walls become slip walls. No-slip walls (strong conditions) come with
the viscous terms in M5.

Element integration
-------------------

The residual and Jacobian are computed in raw Warp kernels, one launch per
element type: one thread per element and test node for the residual, and
one per element and (test, trial) node pair for the Jacobian. Residual
contributions are scattered to the nodes with atomic adds. Jacobian blocks
are scattered into the fixed BSR pattern, whose element-to-block map is built
once at setup. Boundary faces have their own kernels, one per face type. The
per-element coefficients :math:`\tau_e`, :math:`\nu_e` and the local
time-step scale are computed in a separate kernel, so the residual, Jacobian
and JFNK products share them (see :doc:`../developer_guide/architecture`).
