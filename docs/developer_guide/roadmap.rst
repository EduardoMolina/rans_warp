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
     - In progress: wall distance, SA-neg with hand Jacobian, forces, ADF
       reader, MMS and TMR flat plate done; pressure-primitive unknowns
       converge DPW-8 OAT15A Level 1; OAT15A Level 3, W1 and shock capturing
       in RANS open (see Known risks); RC, QCR2000, CC to do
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
  (M6, M10) need a sensor that stays quiet in boundary layers. On the OAT15A
  grid it switches on right after an impulsive start and every step is
  rejected; started from a solution without it, it nearly doubles the drag
  (:math:`C_D` 0.0214 to 0.0389) and is largest in the far-field cells
  (:math:`\nu \propto h^2/\kappa`). Candidates: a pressure-based sensor like
  the default ``metric_pressure`` smoother of FUN3D's stabilized finite
  element solver, ramped in after start-up, or a sensor switched off where
  the wall distance is inside the boundary layer.
* **Wall-node density** (found on DPW-8 OAT15A and W1, M6): with conservative
  unknowns and :math:`\rho\mathbf u = 0` imposed at no-slip nodes, the
  density of a wall node enters neither the Galerkin mass flux nor the wall
  pressure; the wall becomes cold and dense during the start-up transient
  and a node at the blunt OAT15A trailing edge collapses. **Resolved on the
  airfoil** by pressure-primitive unknowns :math:`(p, \mathbf u, T,
  \tilde\nu)` :cite:p:`kamenetskiy2014` (``variables = "primitive"``): the
  OAT15A Level-1 case converges with the wall at the recovery temperature.
  On the W1 wing the wall cools to :math:`T_w = 0.52` during the first
  steps and then recovers; a full W1 run is pending.
* **Turbulence model on coarse transonic grids**: on OAT15A Level 3 the
  residual grows while lift builds up and stalls about 30 times above its
  initial value; :math:`\tilde\nu` reaches :math:`-67` above the near wake
  and the update limiter acts at the stagnation and trailing-edge nodes.
  The global norm is dominated by the far-field cells (not scaled by
  volume), so a volume-scaled monitor would show the near field better.
* **SUPG on coarse boundary layers**: in wall cells whose wall-normal spacing
  grows by a factor of 1.5–2, the SUPG term is as large as the Galerkin
  viscous term and cancels it, because the reconstructed viscous divergence
  is poor on such cells (the OAT15A Level-1 grid has about eight points
  across the boundary layer). A laminar flat plate on a similar grid gives
  a skin friction that varies by 30 % between stations.
* **Viscous strong residual on simplices**: the patch-recovered viscous flux
  converges slowly on tetrahedra and on the triangular faces of prisms, and
  at Re = 10 the manufactured-solution order is about 1.75. Prisms with their
  triangles parallel to the wall (the usual boundary-layer layout) are not
  affected.
