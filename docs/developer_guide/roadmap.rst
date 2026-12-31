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
       converge DPW-8 OAT15A Level 1; turbulence scaling and Larsson shock
       capturing added; RC and QCR2000 done (any combination, second order
       on the manufactured solutions); W1 Levels 1 and 2 run on an A10G
       (150 steps, residual down 4e-6 and 2e-9; W1 convergence and Level 3
       moved to M7); OAT15A Level 3 and shock-capturing convergence open
       (see Known risks); CC, bump-in-channel and NACA 0012 validation to do
   * - M7
     - Multi-GPU and performance
     - Partitioning, halo exchange, distributed GMRES, scaling on AWS;
       multi-block ILUB for the GPU; faster Jacobian assembly; DPW-8 W1
       converged on Levels 1–3
     - In progress (partitioning, partitioned residual/Jacobian,
       distributed FGMRES with additive Schwarz, partitioned PTC and
       ``[parallel]`` runs done; GPU runs, scaling, multi-block ILUB,
       Jacobian assembly and W1 to do)
   * - M8
     - URANS
     - BDF2 with PTC sub-iterations
     - Postponed; a minimal version (prescribed mesh motion, constant time step) exists as the
       verification reference of M15 (:mod:`rans_warp.solver.bdf2`)
   * - M9
     - Post-processing
     - Forces, :math:`C_p`/:math:`C_f`, sections, restart
     - Planned
   * - M10
     - Applications
     - DPW-8 (CRM wing-body) and HLPW-6 (CRM-HL)
     - Planned (buffet cases wait for M8)
   * - M11
     - Exact linearization
     - Transposed products with every coefficient differentiated, exact
       assembled Jacobian, force derivatives, transposed preconditioners and
       halo exchange; linear solves without the time term
     - In progress: transposed products (one device), assembled Jacobian
       (:mod:`rans_warp.discretization.linearization`) and solves with
       :math:`J` and :math:`J^T` (:mod:`rans_warp.solver.linearized`) and
       force derivatives (:func:`rans_warp.post.forces.force_derivatives`)
       done, checked on ONERA M6, the solves on GPUs too; W1 to do
   * - M12
     - Steady adjoint
     - Euler and RANS-SA adjoint for lift, drag and moment
     - Done on the CPU: ``rans-warp adjoint`` (:mod:`rans_warp.solver.adjoint`),
       gradients in :math:`\alpha`, :math:`\beta`, Mach and Reynolds number;
       gate passed on ONERA M6 (:ref:`sec-results-adjoint`), on a GPU too. W1 to do
   * - M13
     - Mesh derivatives and motion
     - Residual derivatives with respect to the node positions, mesh motion
       and its transpose (shared by M14 and M15)
     - Done on the CPU: exact transposed product, forward product by differences, shape gradients
       (``rans-warp adjoint --shape``) and mesh motion (:doc:`../theory_manual/mesh_derivatives`);
       gate passed on ONERA M6 (:ref:`sec-results-shape`), on a GPU too. W1 to do
   * - M14
     - Shape design
     - FFD, geometric constraints, optimizer; airfoils, then ONERA M6
     - Done on the CPU: ``rans-warp design`` (:doc:`../theory_manual/design`), own SQP optimizer or IPOPT;
       gradients checked on NACA 0012 and ONERA M6, lift-constrained drag minimization of airfoils
       (:ref:`sec-results-design`) and, on a GPU, of ONERA M6
   * - M15
     - Linearized frequency domain
     - Consistent SUPG mass matrix, ALE terms, complex GMRES
     - Done on the CPU: ``rans-warp lfd`` (:doc:`../theory_manual/lfd`), pitch and plunge or any mode shape;
       gate against BDF2 passed on small cases, a transonic NACA 0012 and ONERA M6 (:ref:`sec-results-lfd`), the last on a GPU too.
       BDF2 over full periods on ONERA M6 to do
   * - M16
     - Aeroelasticity
     - Modal mapping, generalized aerodynamic forces, p-k flutter
     - Done on the CPU: ``rans-warp gaf`` and ``rans-warp flutter`` (:doc:`../theory_manual/aeroelasticity`). AGARD 445.6, inviscid: within
       7.2 % of the test up to Mach 0.901, 12 % to 17 % too low at 0.954 to 0.960 on the finer grid and not grid-converged there, first bending 45 % to 80 % too high
       at Mach 1.072 and 1.141 (:ref:`sec-results-aeroelastic`). RANS on coarse grids: first bending
       flutters first at Mach 0.960, 1.072 and 1.141, as in the test. Finer grids, RANS on the default grid and the Benchmark Supercritical Wing on a GPU to do
   * - M17
     - Solver on adapted meshes
     - Convergence on the stretched tetrahedra of metric-based remeshers, viscous and with shocks
     - Done on the CPU: turbulent plate and supersonic wedge (:ref:`sec-results-adaptation`), settings in
       :ref:`sec-adapted-grids`. GPU runs to do
   * - M18
     - Adaptation loop
     - Start from another mesh, stopping on forces, ``rans-warp adapt`` with a Mach metric and Tucanos (refine as a check)
     - Done on the CPU: ``rans-warp adapt`` (:ref:`sec-adapt`), wedge and turbulent plate with both remeshers
       (:ref:`sec-results-adaptation-loop`). GPU runs to do
   * - M19
     - Adapted ONERA M6
     - Curved walls from a fine surface mesh, first mesh without a boundary layer
     - Done on the CPU up to 800,000 cells: ``rans-warp adapt`` with ``surface``, ``surface_tol`` and ``wall_spacing`` (:ref:`sec-adaptation-walls`). Geometry gate passed. On 158,000 nodes the
       drag of the published adapted run at a similar size, 4 to 5 % above the finest published grids, lift within 0.8 % and moment within their range (:ref:`sec-results-adapted-m6`). Larger sizes on GPUs to do
   * - M20
     - Adapted HLPW-6 TC1
     - 10 degrees angle of attack first; for the workshop of June 2027
     - Started: geometry, first mesh, case for 8 GPUs, remeshing on several cores, start from the angle before
       (:ref:`sec-results-adapted-tc1`). The loop converges on the CPU at sizes too small for the forces. GPU runs to do
   * - M21
     - Goal-oriented metric
     - Metric for lift or drag from the adjoint of M12
     - Planned
   * - M22
     - Later adaptation work
     - Unsteady metrics (with M8), metric computation in Warp
     - Planned

M11 to M16 were added on 2026-12-23, when the adjoint and the linearized
frequency domain took priority over production URANS. ``ROADMAP.md`` lists
their contents and exit gates.
M17 to M22, mesh adaptation, were added on 2026-12-26.

Known risks
-----------

* **Linear solves without the time term** (M11): the adjoint and the LFD
  systems have no pseudo-time term and need a tight tolerance. With ILU(1) they
  reach 1e-8 on the turbulent ONERA M6 wing in 366 (:math:`J`) and 398
  (:math:`J^T`) vectors on one partition, but in 821 and 895 on four
  (:ref:`sec-results-linearized`). W1 is not tested: on Level 2, Jacobian-free solves
  already reach the 100-vector limit unconverged above CFL 2000. If the counts
  grow with the grid or the partitions: a coarse level or Krylov recycling before M12.

* **Memory on the largest grids**: a 6x6 double block is 288 bytes and rows
  hold about 15 (tetrahedra) to 27 (hexahedra) blocks, so the Jacobian and
  its ILU take roughly 4-8 KB per node each. Eight 80 GB GPUs fit about
  40-80 million nodes; ``ilu_precision = "single"`` halves the ILU part.
* **Pyramids** need a rational basis and a dedicated quadrature rule.
* **ILU and line solves are sequential by nature**; level scheduling and
  iterative ILU are the GPU-friendly substitutes and their quality must be
  measured.
* **Shock capturing in viscous layers**: the YZ\ :math:`\beta` length scale
  follows the density gradient, so the viscosity is large in boundary layers
  (it nearly doubled the OAT15A drag) and in far-field cells. The Larsson
  dilatation-vorticity sensor of FUN3D's stabilized finite elements
  (``sc_method = "larsson"``, M6) stays off in boundary layers and removes
  the shock oscillations on OAT15A Level 3, but the nonlinear solver stalls
  at 0.4 of the initial residual with it, and it switches on in large cells
  of smooth compression (coarse grids). To try: Jacobian-free steps while
  the switch moves (its viscosity is frozen in the assembled Jacobian), the
  CFL-ramped start-up smoothing of :cite:t:`anderson2018`, and finer grids.
* **Wall-node density** (found on DPW-8 OAT15A and W1, M6): with conservative
  unknowns and :math:`\rho\mathbf u = 0` imposed at no-slip nodes, the
  density of a wall node enters neither the Galerkin mass flux nor the wall
  pressure; the wall becomes cold and dense during the start-up transient
  and a node at the blunt OAT15A trailing edge collapses. **Resolved on the
  airfoil** by pressure-primitive unknowns :math:`(p, \mathbf u, T,
  \tilde\nu)` :cite:p:`kamenetskiy2014` (``variables = "primitive"``): the
  OAT15A Level-1 case converges with the wall at the recovery temperature.
  On the W1 wing the wall cools to :math:`T_w = 0.52` during the first
  steps and then recovers; 150 steps on Levels 1 and 2 drop the residual
  by 4e-6 and 2e-9 (see :doc:`../verification/index`). Full convergence and
  Level 3 wait for multi-GPU runs (M7).
* **Turbulence equation convergence** (OAT15A Level 3): without scaling,
  the turbulence rows of the large far-field cells dominated the residual
  norm and the run stalled 30 times above its initial residual. A
  turbulence scale of 1000 (:attr:`~rans_warp.solver.ptc.PTCSettings.turbulence_scale`)
  removes the stall (mean flow 2.5 orders down, forces steady), but the
  turbulence residual still converges slowly and ILU(0) reaches the GMRES
  iteration limit at CFL :math:`\approx 3000`; a stronger preconditioner
  (ILU(k), as FUN3D uses ILU(2)) may be needed.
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
