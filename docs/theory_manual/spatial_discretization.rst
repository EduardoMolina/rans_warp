Spatial discretization
======================

.. admonition:: Status

   Design. Implementation planned for milestones M1 (elements and
   quadrature), M2 (scalar SUPG prototype) and M3 (compressible SUPG and
   shock capturing). Details such as the exact form of :math:`\tau` will be
   finalized and verified in those milestones.

Mesh and unknowns
-----------------

The domain is covered by an unstructured mesh of tetrahedra, pyramids,
prisms (wedges) and hexahedra, read from CGNS. The unknowns live at the mesh
nodes (node-centered), and the solution is approximated by continuous
piecewise-linear functions,

.. math::

   U_h(\mathbf x, t) = \sum_{i} \phi_i(\mathbf x)\, U_i(t),

where :math:`\phi_i` is the P1 basis function of node :math:`i`: linear on
tetrahedra, trilinear on hexahedra, linear-times-bilinear on prisms and the
rational P1 basis on pyramids. Each element is mapped from a reference
element; gradients :math:`\nabla\phi_i` are computed from the inverse of the
element Jacobian at each quadrature point. The scheme is second-order
accurate, :math:`O(h^2)`, for smooth solutions.

Weak form with SUPG stabilization
---------------------------------

Multiplying :eq:`eq-conservation` by :math:`\phi_i`, integrating by parts and
adding the SUPG term of :cite:t:`brooks1982` and :cite:t:`shakib1991` gives the
residual at node :math:`i`:

.. math::

   R_i(U_h) =
   \int_\Omega \phi_i \frac{\partial U_h}{\partial t}\, d\Omega
   - \int_\Omega \frac{\partial\phi_i}{\partial x_j}\left(F_j - G_j\right) d\Omega
   - \int_\Omega \phi_i\, S\, d\Omega
   + \int_{\Gamma} \phi_i \left(\hat F_n - \hat G_n\right) d\Gamma
   + \sum_e \int_{\Omega_e} \left(\frac{\partial\phi_i}{\partial x_k} A_k\right) \tau\, \mathcal R(U_h)\, d\Omega
   + \sum_e \int_{\Omega_e} \nu_{sc}\, \frac{\partial\phi_i}{\partial x_j}\frac{\partial U_h}{\partial x_j}\, d\Omega
   = 0,

where :math:`\mathcal R(U_h)` is the strong residual of :eq:`eq-conservation`
evaluated element-wise, :math:`\hat F_n`, :math:`\hat G_n` are boundary
fluxes set by the boundary conditions, :math:`\tau` is the (matrix)
stabilization parameter and :math:`\nu_{sc}` the shock-capturing viscosity.

Stabilization matrix
--------------------

The stabilization matrix of each element is built from the element's
convective and diffusive operators, following :cite:t:`anderson2018`:

.. math::

   \tau^{-1} = \sum_{k \in e}\left( \left| \frac{\partial\phi_k}{\partial x_j} A_j \right|
   + \frac{\partial\phi_k}{\partial x_i} K_{ij} \frac{\partial\phi_k}{\partial x_j} \right)
   + \frac{V_e}{\Delta t}\, I,

where :math:`|\cdot|` denotes the matrix absolute value obtained from the
eigen-decomposition of the projected flux Jacobian, :math:`K_{ij}` are the
viscous diffusivity matrices, and the last term (time-step contribution)
is included for unsteady runs. :math:`\tau` is frozen in the Newton
linearization.

Shock capturing
---------------

In transonic flow, SUPG alone does not keep the solution monotone across
shocks. A residual-based discontinuity-capturing viscosity
:math:`\nu_{sc}`, proportional to the local strong residual and active only
where pressure varies sharply, is added. It vanishes in smooth regions and
in boundary layers, so it does not degrade the second-order accuracy or smear
the viscous layers. Its precise form is chosen in M3.

Boundary conditions
-------------------

* **Far field**: weak, characteristic (Roe-type) flux between the interior
  state and the free-stream state.
* **Slip wall / symmetry**: weak, zero normal mass flux; only pressure
  contributes to the momentum flux.
* **No-slip wall** (adiabatic or isothermal): strong; the velocity and
  :math:`\tilde\nu` equations at wall nodes are replaced by
  :math:`u = 0`, :math:`\tilde\nu = 0` (and :math:`T = T_w` if isothermal).

Element integration
-------------------

All volume and boundary integrals are evaluated with Gauss quadrature on
each element type, in one Warp kernel per element type (see
:doc:`../developer_guide/architecture`). Element contributions are scattered to the
nodes: atomically for residuals and through a precomputed element-to-block
map for the Jacobian.
