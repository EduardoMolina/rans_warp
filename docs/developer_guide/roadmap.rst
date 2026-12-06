Roadmap
=======

Each milestone ends with its tests passing and the documentation updated.
The approved plan with the full rationale is kept in ``ROADMAP.md`` at the
repository root; this page tracks status.

.. list-table::
   :header-rows: 1
   :widths: 6 20 54 20

   * - #
     - Milestone
     - Content
     - Status
   * - M0
     - Foundation
     - Package layout, pytest with GPU-aware markers, Sphinx documentation
       (user/theory/developer manuals, API reference), device runtime,
       shared types
     - **Done**
   * - M1
     - Mesh and I/O
     - CGNS/HDF5 reader (mixed sections, BCs, families), ADF conversion,
       SU2 native mesh reader/writer, mixed-element mesh, reference elements and quadrature, geometry,
       connectivity and BSR pattern, PyVista writer, test mesh generators,
       ``rans-warp`` command (mesh-info, convert)
     - **Done**
   * - M2
     - Scalar SUPG prototype
     - Advection-diffusion SUPG on mixed meshes with raw kernels, mapped BSR
       assembly, GMRES; cross-check with ``warp.fem``; MMS order 2
     - **Done**
   * - M3
     - Euler + PTC Newton
     - Inviscid fluxes, :math:`\tau`, weak BCs, YZ\ :math:`\beta` shock capturing,
       hand Jacobian, PTC/SER with hybrid JFNK, own FGMRES, TOML case files and
       ``rans-warp run``; MMS order 2, wedge, bump, ONERA M6
     - **Done**
   * - M4
     - Preconditioners
     - Block ILU(0) (level-scheduled, default; fine-grained iterative),
       geometric lines, line Jacobi and multicolor line Gauss-Seidel
     - **Done**
   * - M5
     - Laminar Navier-Stokes
     - Viscous terms with hand Jacobian, Sutherland or constant viscosity,
       strong no-slip walls (adiabatic, isothermal, moving), reconstructed
       viscous strong residual, Dirichlet and pressure-outlet conditions,
       wall forces; MMS, Couette, Blasius flat plate
     - **Done**
   * - M6
     - SA-neg RANS
     - Wall distance, SA-neg, RC, QCR2000, CC; TMR verification
     - Next
   * - M7
     - Multi-GPU
     - Partitioning, halo exchange, distributed GMRES, scaling on AWS
     - Planned
   * - M8
     - URANS
     - BDF2 with PTC sub-iterations
     - Planned
   * - M9
     - Post-processing
     - Forces, :math:`C_p`/:math:`C_f`, sections, restart
     - Planned
   * - M10
     - Applications
     - DPW-8 (CRM wing-body) and HLPW-6 (CRM-HL)
     - Planned

Known risks
-----------

* **Memory on the largest grids**: a 6x6 double block is 288 bytes and rows
  hold about 15 (tetrahedra) to 27 (hexahedra) blocks, so the Jacobian and
  its ILU take roughly 4-8 KB per node each. Eight 80 GB GPUs fit about
  40-80 million nodes; single-precision preconditioners or JFNK reduce this.
* **Pyramids** need a rational basis and a dedicated quadrature rule.
* **ILU and line solves are sequential by nature**; level scheduling and
  iterative ILU are the GPU-friendly substitutes and their quality must be
  measured.
* **Shock capturing in viscous layers**: the YZ\ :math:`\beta` length scale
  follows the density gradient and stalls the nonlinear solver in a low-Mach
  boundary layer, so subsonic viscous runs turn it off. Transonic RANS cases
  (M6, M10) need a sensor that stays quiet in boundary layers.
* **Viscous strong residual on simplices**: the patch-recovered viscous flux
  converges slowly on tetrahedra and on the triangular faces of prisms, and
  at Re = 10 the manufactured-solution order is about 1.75. Prisms with their
  triangles parallel to the wall (the usual boundary-layer layout) are not
  affected.
