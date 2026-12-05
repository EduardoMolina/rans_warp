Scalar SUPG prototype
=====================

.. admonition:: Status

   Implemented and verified in milestone M2
   (:mod:`rans_warp.discretization.scalar_supg`).

Before the compressible equations, the complete discretization path —
table-driven element kernels on mixed meshes, the fixed sparsity pattern and
its element-to-block map, strong boundary conditions, Krylov solution — is
exercised on the scalar model problem whose stabilization has the same
structure as the flow solver's.

Model problem
-------------

Find :math:`u` such that

.. math::

   \mathbf a\cdot\nabla u - \kappa\,\Delta u = f \quad \text{in } \Omega,
   \qquad u = g \quad \text{on } \Gamma_D,

with a constant velocity :math:`\mathbf a` and diffusivity
:math:`\kappa \ge 0`; on the rest of the boundary the natural condition
:math:`\kappa\,\partial u/\partial n = 0` holds.

Discrete equations
------------------

With the P1 basis :math:`\phi_i` of :doc:`elements`, the solution
:math:`u_h = \sum_j \phi_j u_j` satisfies, for every node :math:`i` not on
:math:`\Gamma_D`,

.. math::

   \sum_e \int_{\Omega_e} \Big[
       \phi_i\, \mathbf a\cdot\nabla u_h
     + \kappa\, \nabla\phi_i\cdot\nabla u_h
     + \tau_e\, (\mathbf a\cdot\nabla\phi_i)\,(\mathbf a\cdot\nabla u_h - f)
     - \phi_i f \Big]\, d\Omega = 0 .

The last but one term is the SUPG term of :cite:t:`brooks1982`: the strong
residual weighted by the streamline derivative of the test function. Its
strong residual omits :math:`-\kappa\Delta u_h`, which is zero on linear
tetrahedra and on affine hexahedra and is customarily neglected on the other
P1 cells. The omission makes the method slightly inconsistent, by
:math:`\tau_e\kappa\Delta u` (see :ref:`scalar-supg-consistency`).

Stabilization parameter
-----------------------

One value per cell, evaluated at the reference-cell centroid
(:data:`~rans_warp.mesh.reference.REFERENCE_CENTROID`):

.. math::

   \tau_e^{-1} = \sum_{k \in e} \Big( |\mathbf a\cdot\nabla\phi_k|
                 + \kappa\, \nabla\phi_k\cdot\nabla\phi_k \Big).

This is the scalar form of the stabilization matrix of
:doc:`spatial_discretization`; the matrix absolute value becomes the absolute
value of a scalar. Two limits fix its scale:

* advective limit, uniform hexahedra of size :math:`h` with
  :math:`\mathbf a = (a, 0, 0)`: the four nodes of the downstream and the
  four of the upstream face contribute :math:`|a|/(4h)` each, so
  :math:`\tau = h/(2|a|)`, the classical one-dimensional optimum;
* diffusive limit: :math:`\tau \sim h^2/\kappa`.

``stabilization="galerkin"`` sets :math:`\tau_e = 0` (plain Galerkin) for
comparisons.

Boundary conditions
-------------------

Dirichlet conditions are imposed strongly by **row replacement**: the matrix
row of each constrained node becomes the identity row and its right-hand side
the prescribed value (:func:`~rans_warp.linalg.bsr_tools.apply_dirichlet_rows`).
The pattern is unchanged, so the same element-to-block map serves every
assembly — the property the Newton solver needs. The matrix becomes
non-symmetric even for pure diffusion, which GMRES handles.

Assembly
--------

Three kernels per cell type, all reading the reference tables of the cell
type (weights, :math:`N`, :math:`\partial N/\partial\xi` at the quadrature
points):

#. ``_tau_kernel``: one thread per cell, :math:`\tau_e` from the gradients
   at the centroid.
#. ``_matrix_kernel``: one thread per (cell, test node :math:`a`, trial node
   :math:`b`); it loops over quadrature points, computes the Jacobian and its
   inverse, and adds the entry to ``values[blocks[e, a*nv + b]]`` with an
   atomic add. ``blocks`` is the element-to-block map of
   :class:`~rans_warp.mesh.connectivity.SparsityPattern`.
#. ``_rhs_kernel``: one thread per (cell, node); the source is evaluated by
   the caller at the physical quadrature points
   (:func:`~rans_warp.mesh.geometry.quadrature_points`).

The default quadrature has degree 2: 4 points on tetrahedra, 2x2x2 Gauss on
hexahedra, the matching product rules on prisms and pyramids.

.. _scalar-supg-consistency:

Accuracy and consistency
------------------------

For smooth solutions continuous P1 elements give :math:`O(h^2)` errors in
:math:`L_2`. The neglected :math:`\kappa\Delta u_h` term adds a consistency
error of size :math:`\tau_e\kappa\,|\Delta u|`:

* advection-dominated cells (cell Péclet number
  :math:`\mathrm{Pe}_h = |\mathbf a| h/(2\kappa) \gg 1`):
  :math:`\tau \approx h/(2|\mathbf a|)`, error :math:`O(h\kappa)`, small
  because :math:`\kappa` is small;
* diffusion-dominated cells (:math:`\mathrm{Pe}_h \lesssim 1`):
  :math:`\tau \sim h^2/\kappa`, error :math:`O(h^2)`.

For a fixed :math:`\kappa`, refinement eventually makes every cell diffusive,
so the asymptotic order is 2. On meshes whose cell Péclet numbers lie around
1, the two error sources have similar size and can partly cancel, and the
observed order is erratic. For example, with :math:`\kappa = 0.05` and
:math:`h = 1/4 \dots 1/16`, hexahedral meshes give orders between 0 and 1. The
verification therefore measures each regime on its own
(:doc:`../verification/index`). The compressible solver behaves in the same
way: viscous second derivatives are neglected in its strong residual, and
boundary-layer cells are diffusive.

Linear solver
-------------

Warp's restarted GMRES (:func:`~rans_warp.linalg.krylov.solve_gmres`) with
the diagonal (Jacobi) preconditioner; the initial guess holds the Dirichlet
values. Warp's GMRES always runs complete restart cycles, so the reported
iteration count is a multiple of the restart length (30 by default).
