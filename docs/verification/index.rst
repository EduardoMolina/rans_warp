Verification and validation
===========================

.. admonition:: Status

   M1 verification complete (see below); later items are planned.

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
