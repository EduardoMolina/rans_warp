Verification and validation
===========================

.. admonition:: Status

   M1 and M2 verification complete (see below); later items are planned.

Results: mesh and geometry (M1)
-------------------------------

Tests in ``tests/mesh`` and ``tests/io``:

* **Shape functions** (all four cell types): Kronecker property at the
  nodes, partition of unity, exact reproduction of linear functions,
  :math:`\sum_a \mathbf x_a \otimes \nabla_\xi N_a = I`, gradients equal to
  finite differences.
* **Quadrature**: every monomial of degree up to the rule's degree (0 to 6)
  integrated exactly on all four reference cells; positive weights; points
  inside the cell.
* **Volumes**: affinely mapped cells give :math:`\det A` times the reference
  volume; kernel volumes equal an independent NumPy implementation; on
  distorted meshes of all five kinds (hex, tet, prism, pyramid, mixed) the
  sum of cell volumes, the sum of lumped nodal volumes and the volume from
  the divergence theorem over the boundary agree to round-off.
* **Gradients**: the gradient of a linear field is exact at every quadrature
  point of distorted meshes of all cell types.
* **warp.fem cross-check**: on tetrahedral and hexahedral meshes, volumes,
  boundary areas and boundary face counts equal those of ``warp.fem``.
* **VTK cross-check**: VTK's cell volumes equal ours on all cell types,
  confirming the CGNS = VTK node ordering.
* **Topology**: generated meshes are conforming (no non-manifold faces) and
  their boundary covers the exterior exactly with outward faces; missing,
  extra, inward and duplicated boundary faces are detected; orientation
  errors are repaired.
* **Sparsity**: the pattern equals a SciPy reference; every element slot maps
  to the right block; assembling through the map gives the expected matrix.
* **I/O**: CGNS round trips (separate, ``MIXED`` with and without offsets,
  face-center and vertex BCs), multi-zone merging, BC types from families,
  SU2 round trips and variants, identical meshes from CGNS and SU2, error
  handling for unsupported content, ADF conversion path.

Results: scalar SUPG prototype (M2)
-----------------------------------

Tests in ``tests/discretization``, ``tests/linalg`` and
``tests/verification``; theory in :doc:`../theory_manual/scalar_supg`.

* **Independent assembly**: on distorted tetrahedral and hexahedral meshes
  the SUPG matrix (advection, diffusion and stabilization terms with the same
  per-cell :math:`\tau`) equals the matrix ``warp.fem`` builds from the same
  integrand, to :math:`10^{-13}` relative; the right-hand sides agree to the
  quadrature error of the non-polynomial source.
* **Exactness**: linear solutions are reproduced to round-off on distorted
  meshes of every kind, with and without SUPG; the rows of the matrix sum to
  zero (constants are in the kernel); pure diffusion gives a symmetric
  positive semi-definite matrix; :math:`\tau = h/(2|a|)` on uniform hexahedra
  in the advective limit.
* **Stability**: for a boundary layer of thickness :math:`10^{-3}` (cell
  Péclet number 62), the Galerkin solution oscillates with amplitude of order
  one; the SUPG solution is monotone, without overshoot, and exact upstream
  to :math:`10^{-3}`.
* **Order of accuracy** (method of manufactured solutions): exact solution
  :math:`u = \sin(1.3x + 0.7)\cos(1.1y - 0.4)\,e^{0.6z}` on the unit cube,
  velocity :math:`(1, 0.6, 0.3)`, Dirichlet conditions on the whole boundary,
  interior nodes randomly displaced by 15 % of the spacing, meshes with
  :math:`n = 4, 8, 16, 32` divisions per direction, error in the discrete
  :math:`L_2` norm weighted by the lumped nodal volumes. Both regimes converge
  at second order on every cell type. The pyramid mesh splits each hexahedron
  into six pyramids around a central node, so it has 1.5 to 1.9 times as
  many nodes; its :math:`h` is correspondingly smaller.

.. image:: figures/scalar_supg_mms_light.png
   :class: only-light
   :alt: Discrete L2 error against mesh size for tetrahedral, hexahedral,
         prism, pyramid and mixed meshes in the advection- and
         diffusion-dominated regimes; all lines follow the slope-2 reference.

.. image:: figures/scalar_supg_mms_dark.png
   :class: only-dark
   :alt: Discrete L2 error against mesh size for tetrahedral, hexahedral,
         prism, pyramid and mixed meshes in the advection- and
         diffusion-dominated regimes; all lines follow the slope-2 reference.

The full results (``order`` is the observed order between the mesh and the
previous one; ``iterations`` the GMRES iterations, a multiple of the restart
length 30) are produced by ``python scripts/verify_scalar_supg.py``:

.. csv-table:: MMS study of the scalar SUPG discretization
   :file: data/scalar_supg_mms.csv
   :header-rows: 1

The intermediate regime, where the cell Péclet number is close to 1, is left
out on purpose: there the observed order is erratic for this method (see
:ref:`scalar-supg-consistency`).

Verification (is the code solving the equations right?)
-------------------------------------------------------

* Exactness of shape functions and quadrature on every element type (M1).
* Comparison of the scalar SUPG operator with an independent ``warp.fem``
  assembly on tetrahedral and hexahedral meshes (M2).
* Method of manufactured solutions: second-order spatial convergence on
  tetrahedral, pyramid, prism, hexahedral and mixed meshes for scalar
  advection-diffusion (M2), Euler (M3), Navier-Stokes (M5) and SA-neg (M6).
* Second-order temporal convergence of BDF2 (M8).
* Jacobians against finite differences (every milestone).
* Partitioned against serial results (M7).

Validation (are we solving the right equations?)
------------------------------------------------

* Supersonic wedge (oblique shock relations), subsonic bump, ONERA M6
  (inviscid) (M3).
* Laminar flat plate (Blasius) (M5).
* NASA TMR cases :cite:p:`tmr`: zero-pressure-gradient flat plate,
  bump-in-channel, NACA 0012 (M6).
* DPW-8 CRM wing-body and HLPW-6 CRM-HL against workshop results (M10).
