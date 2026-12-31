Verification and validation
===========================

.. admonition:: Status

   M1–M4 verification complete (see below); later items are planned.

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
  SU2 round trips and variants, identical meshes from CGNS and SU2, UGRID
  round trips in every storage and the UGRID pyramid ordering, error handling for unsupported content, ADF conversion path.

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

Results: Euler solver (M3)
--------------------------

Tests in ``tests/physics``, ``tests/discretization/test_euler.py``,
``tests/solver``, ``tests/verification/test_euler_mms.py`` and
``tests/validation``; theory in :doc:`../theory_manual/spatial_discretization`
and :doc:`../theory_manual/temporal_nonlinear`.

* **Flux functions**: flux Jacobian, directional second derivative and
  :math:`|A_n|` (with and without entropy fix) agree with complex-step
  derivatives and an eigen-decomposition in NumPy.
* **Free-stream preservation**: a uniform flow at an angle of attack and sideslip on
  distorted meshes of every kind, with far-field conditions, gives a residual
  below :math:`10^{-14}`, and the shock-capturing viscosity is exactly zero.
* **Discrete conservation**: with extrapolation conditions the nodal
  residuals sum to the boundary integral of the flux (interior contributions
  cancel), and slip walls add no mass or energy flux.
* **Jacobian**: on a distorted mixed mesh with all four boundary conditions,
  a source term and active shock capturing, the assembled Jacobian equals
  central finite differences of the residual (frozen :math:`\tau_e`,
  :math:`\nu_e`) to :math:`10^{-7}` relative, for SUPG and Galerkin.
* **Stabilization**: :math:`\tau_e` on uniform hexahedra equals the inverse
  of :math:`\sum_k|A_{\nabla\phi_k}|` computed in NumPy; the YZ\ :math:`\beta`
  options (:math:`\beta = 1, 2`, average, coefficient) scale as defined.
* **Nonlinear solver**: PTC converges quadratically (decreasing contraction
  factors, last below :math:`10^{-2}`) with the assembled Jacobian; with
  shock capturing, the hybrid JFNK converges in fewer steps than the frozen
  Jacobian and to the same solution; large updates are limited, and the
  CFL rule (:func:`~rans_warp.solver.ptc.next_cfl`) is tested case by case.
* **FGMRES**: exact solutions of small dense, block-sparse and flexible
  (varying preconditioner) systems; agreement with Warp's GMRES. With one set of
  vectors (:ref:`sec-one-basis`): every kind marked as a fixed matrix is linear to
  round-off, and the iterations and the true residual are those of two sets, serial,
  on 3 partitions and in complex arithmetic. With a preconditioner that amplifies one
  direction by :math:`10^{13}` the residual of a cycle is still that of two sets, and a
  recomputed update is theirs bit by bit.
* **Factors in single precision** (:ref:`sec-single-factors`): the stored numbers are
  those of a NumPy ILU(0) in double precision that rounds what it stores, and the
  triangular solves with them are exact to :math:`10^{-14}`. A small turbulent plate
  converges to :math:`10^{-9}` in the same 17 steps with ``ilu0``, ``iluk`` and ``ilub``, and solves with
  :math:`J`, :math:`J^T` and in the frequency domain reach :math:`10^{-11}`, serial and
  on 3 partitions. The peak memory falls by exactly half of the factors.

Order of accuracy (manufactured solution)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The exact solution (:class:`~rans_warp.verification.euler_mms.EulerManufacturedSolution`)
is a subsonic flow along :math:`x` (mean Mach number 0.5) with smooth
trigonometric perturbations of 10 % in density, velocity and pressure; the
source is computed by complex-step differentiation. Far-field conditions use
the exact state; meshes of the unit cube with :math:`n = 4, 8, 16` divisions
and interior nodes randomly displaced by 15 % of the spacing. Every solve
starts from the uniform mean flow and converges to :math:`10^{-10}` relative
in the number of PTC steps listed. The error is the discrete :math:`L_2` norm
of the five mean-flow components, weighted by the lumped nodal volumes.
All cell types converge at second order, with and without shock
capturing: the YZ\ :math:`\beta` viscosity is proportional to the strong
residual and does not spoil the accuracy of smooth solutions. Since the regularization
of the :math:`\beta = 1` term (M4), the errors with shock capturing are
2–17 % smaller than with the original term (orders 2.1–2.4).

.. image:: figures/euler_mms_light.png
   :class: only-light
   :alt: Discrete L2 error against mesh size for the Euler manufactured
         solution on tetrahedral, hexahedral, prism, pyramid and mixed meshes,
         without and with shock capturing; all lines follow the slope-2
         reference.

.. image:: figures/euler_mms_dark.png
   :class: only-dark
   :alt: Discrete L2 error against mesh size for the Euler manufactured
         solution on tetrahedral, hexahedral, prism, pyramid and mixed meshes,
         without and with shock capturing; all lines follow the slope-2
         reference.

Produced by ``python scripts/verify_euler_mms.py``:

.. csv-table:: MMS study of the Euler discretization (``steps``: PTC steps to convergence)
   :file: data/euler_mms.csv
   :header-rows: 1

Supersonic wedge
^^^^^^^^^^^^^^^^

A :math:`M_\infty = 2.5` flow over a :math:`10^\circ` compression ramp
(``ramp_mesh``, :math:`40\times 20` cells, hexahedra and tetrahedra;
supersonic inflow and outflow, slip walls, far field at the top). The exact
solution is an oblique shock at :math:`\beta = 31.85^\circ` with pressure
ratio :math:`p_2/p_1 = 1.8639`.

* The mean wall pressure behind the shock matches :math:`p_2/p_1` to
  0.01 % (test tolerance 0.2 %).
* The shock crosses the grid line at 60 % of the height within two cells of
  the exact position.
* Continuous SUPG is not strictly upwind: the corner is felt upstream, with
  a disturbance of 2 % one cell upstream that decays about fivefold per cell
  (below :math:`10^{-4}` six cells upstream).
* PTC with the hybrid JFNK converges to :math:`10^{-12}` relative in 46
  steps; with the frozen shock-capturing Jacobian alone it stalls in a limit
  cycle near :math:`3\times10^{-9}`.

Subsonic bump
^^^^^^^^^^^^^

A :math:`M_\infty = 0.5` channel flow over a smooth :math:`\sin^2` bump
(height 5 % of the chord, ``bump_mesh``, hexahedra; far field at inlet and
outlet, slip walls elsewhere; no shock capturing). The exact solution is
isentropic, so the entropy error :math:`p\gamma/\rho^\gamma - 1` measures the
discretization error. On :math:`24\times8`, :math:`48\times16` and
:math:`96\times32` meshes the observed orders are 2.04 and 2.16 (the test
checks the first two meshes).
With the default shock capturing (average of :math:`\beta = 1` and 2) and
the *unregularized* :math:`\beta = 1` term, the :math:`48\times16` solve
stalled near :math:`10^{-3}` of the initial residual (60 steps), while
:math:`\beta = 2` alone converged in 18 steps. With the regularization
:math:`\kappa` (:doc:`../theory_manual/spatial_discretization`) it converges
for every :math:`\kappa` tried between :math:`10^{-3}` and :math:`10^{-1}`, in
15–17 steps with block-Jacobi preconditioning and in 9 steps with ILU(0);
``test_subsonic_bump_converges_with_shock_capturing`` checks this. On the
supersonic wedge the default :math:`\kappa = 10^{-2}` leaves the shock
practically unchanged against :math:`\kappa = 0` (hexahedra: same width of
four points between 10 % and 90 % of the jump, overshoot 7.6 % instead of
7.1 %, mean :math:`p_2/p_1` within :math:`1.3\times10^{-4}`), and the
tetrahedral solve takes 18 PTC steps instead of 45.

ONERA M6 wing (inviscid)
^^^^^^^^^^^^^^^^^^^^^^^^

:math:`M_\infty = 0.8395`, :math:`\alpha = 3.06^\circ`, on the inviscid grid of
the SU2 tutorials (108,396 nodes, 582,752 tetrahedra; slip walls on the wing
and the symmetry plane, far field elsewhere), with shock capturing and the
case file ``cases/onera_m6/case.toml``.

* **Convergence** (M4 defaults: ILU(0), regularized YZ\ :math:`\beta`):
  :math:`\|R\|` drops from :math:`5.4\times10^{-3}` to
  :math:`4.3\times10^{-11}` (8.1 orders) in 47 PTC steps with 738 GMRES
  iterations, in 17.5 minutes on the CPU device of the development machine
  (Apple M4). For the first 13 steps the residual rises during the start-up
  transient while the CFL number ramps from 5 by 1.2 per step
  (``cfl_growth_min``). It then falls, but only by about 12 % per step
  between steps 28 and 36: the frozen shock-capturing coefficients make the
  assembled Newton step inexact. The switch to JFNK at a relative residual
  of :math:`10^{-3}` (step 37) gives a 74-fold reduction in one step. The
  last steps crawl near :math:`2\times10^{-8}` relative, the noise level of
  the finite-difference Jacobian-vector products. With block-Jacobi
  preconditioning the same run needs 42 steps and 2,337 GMRES iterations
  (21 minutes). In M3 (unregularized :math:`\beta = 1`, block Jacobi) it took
  33 steps and 18 minutes. Plain SER cut the CFL number during the transient
  (from 5 to 2.5 in 24 steps) and made no progress; this led to the
  clean-step CFL floor (:doc:`../theory_manual/temporal_nonlinear`). The
  regularization changes the surface :math:`C_p` by 0.005 on average and by
  at most 0.065 at the shocks.
* **Surface pressure**: the sections show the expected lambda shock on the
  upper surface. Inboard there are two shocks (near 10 % and 60 % of the chord at
  :math:`\eta = 0.20`). They approach each other along the span and merge
  into a single shock near 20–25 % of the chord outboard of
  :math:`\eta \approx 0.9`. The shocks are captured over about two cells,
  without oscillations.
  A quantitative comparison with the experiment of Schmitt and Charpin
  (AGARD AR-138) is left for a later milestone, since the experimental data
  are not distributed with the code. The inviscid solution is expected to
  place the shocks somewhat aft of the experiment.

.. image:: figures/onera_m6_cp_light.png
   :class: only-light
   :alt: Pressure coefficient against x/c on the ONERA M6 wing at six span
         stations; a double shock inboard merges into a single shock near
         the tip.

.. image:: figures/onera_m6_cp_dark.png
   :class: only-dark
   :alt: Pressure coefficient against x/c on the ONERA M6 wing at six span
         stations; a double shock inboard merges into a single shock near
         the tip.

Produced by ``rans-warp run cases/onera_m6/case.toml`` followed by
``python scripts/plot_onera_m6.py``.

Results: preconditioners (M4)
-----------------------------

**Block ILU(0)**:

Tests in ``tests/linalg/test_ilu.py`` and ``tests/solver/test_ptc.py``;
theory in :doc:`../theory_manual/linear_algebra`.

* **Level schedule**: every row appears in exactly one level, and every row
  depends only on rows of earlier levels (lower and upper), on a mixed mesh;
  a chain gives one row per level.
* **ILU(0) property**: on tetrahedral, hexahedral and mixed patterns with
  random blocks, the computed factors satisfy :math:`(LU)_{ij} = A_{ij}` on
  every stored block to :math:`10^{-12}`, the stored inverses invert the
  diagonal blocks of :math:`U`, and the triangular solves equal a dense
  solve with :math:`LU`; on every available device.
* **Exactness**: on a block-tridiagonal matrix ILU(0) is the exact LU
  factorization, and the preconditioner inverts the matrix to round-off.
* **Iterative variant**: the fine-grained factorization error decreases
  with every sweep and vanishes after a finite number (28 sweeps for 15
  levels in the test); the Jacobi triangular solves become exact after as
  many sweeps as there are levels.
* **Graph replay** (``tests/linalg/test_graph.py``): the runner runs the body
  eagerly, then captures once and replays; a new key captures again; a
  failed capture falls back to eager execution. Captured ILU(0) (levels and
  iterative, odd and even sweep counts) and ILUB give bitwise the eager
  results over several matrices and right-hand sides, including the early
  stop and the divergence stop of ILUB inside the graph and an FGMRES solve
  with the captured operator; on every available device.
* **Operator**: :math:`z = \alpha M^{-1}x + \beta y`, and with
  :math:`\beta = 0` a ``nan``-filled ``y`` is not read (same test for the
  JFNK operator); PTC converges with each preconditioner.

Iteration counts on one Newton system (pseudo-time Euler Jacobian of a
smooth flow on a distorted mixed box, 825 nodes; FGMRES to :math:`10^{-8}`
relative, restart 100; times on the CPU device of the development machine).
ILU(0) needs 4–5 times fewer iterations than block Jacobi, and the gap
grows with the CFL number:

.. csv-table:: Preconditioned FGMRES on one Euler system (``levels``: lower levels of the schedule)
   :file: data/preconditioners_linear.csv
   :header-rows: 1

Whole PTC solves (Euler manufactured solution on the same kind of mesh;
subsonic bump :math:`48\times16` with shock capturing):

.. csv-table:: PTC solves with each preconditioner
   :file: data/preconditioners_ptc.csv
   :header-rows: 1

On the bump, ILU(0) cuts the GMRES iterations 16-fold and the run time
10-fold, and the stronger linear solves let the CFL number grow faster (9
steps instead of 15). ILU(0) is therefore the default from M4 on.
The fine-grained variant with three sweeps each works on the single system,
but inside PTC it is weaker than block Jacobi on the manufactured solution
and fails on the bump. At large CFL numbers three Jacobi sweeps do not
solve the triangular systems well enough. It remains an experimental option
for GPUs, to be tuned there (sweeps, node ordering).

Produced by ``python scripts/compare_preconditioners.py``.

**Line-implicit preconditioners** (tests in ``tests/mesh/test_lines.py``,
``tests/linalg/test_line_precond.py``):

* **Lines**: on wall-clustered meshes of every cell type
  (:func:`~rans_warp.mesh.generators.cluster_toward_wall`), every wall node
  of the grid starts a line; lines are straight, monotone, wall-normal
  chains of coupled nodes, and end where the next edge is no longer
  ``line_aspect`` times shorter than the median edge. A stricter threshold
  gives shorter lines, and an isotropic mesh gives none. The nodes are
  partitioned exactly.
* **Line solve**: on independent tridiagonal chains (one traversed
  backwards) the line solve inverts the matrix to round-off; on general
  matrices line Jacobi equals a dense solve with the line-tridiagonal part
  :math:`T`, and line Gauss-Seidel (1 and 2 symmetric sweeps) equals a dense
  NumPy implementation of the colored sweeps. Coupled lines never share a
  color.
* **Iterations**: on Euler systems of stretched prism meshes (first-cell
  aspect ratio about 40 and 1000; FGMRES to :math:`10^{-8}`):

.. csv-table:: Line preconditioners on stretched cells
   :file: data/preconditioners_stretched.csv
   :header-rows: 1

.. csv-table:: PTC on a stretched prism mesh (disturbed free stream, slip wall)
   :file: data/preconditioners_stretched_ptc.csv
   :header-rows: 1

Line Gauss-Seidel needs 5–12 times fewer iterations than block Jacobi and
3–4 times fewer than line Jacobi. ILU(0) remains 2–5 times better still,
and it is the only preconditioner that converges for the steady system
(CFL :math:`10^8`) at aspect ratio 1000. On these inviscid systems ILU(0)
is the best choice; the line methods are kept for GPUs (24 fully parallel
launches per application) and will be evaluated again with the viscous
terms (M5/M6), whose wall-normal coupling is much stronger.

The stretched PTC case also exposed a solver weakness: the first JFNK step
was rejected by the line search, and the two CFL cuts that followed doubled
the number of steps with ILU(0) (18 instead of 9). A rejected JFNK step is
now retried with the assembled Jacobian
(:doc:`../theory_manual/temporal_nonlinear`;
``test_rejected_jfnk_step_is_retried_with_assembled_jacobian``).

Results: laminar Navier-Stokes (M5)
-----------------------------------

Tests in ``tests/physics/test_viscous.py``,
``tests/discretization/test_navier_stokes.py``,
``tests/verification/test_ns_mms.py``, ``tests/mesh/test_flat_plate_mesh.py``
and ``tests/validation/test_ns_cases.py``; theory in
:ref:`sec-viscous-terms`.

* **Viscous flux**: :func:`~rans_warp.physics.viscous.viscous_flux` gives
  the analytic stress and heat flux of simple shear and conduction, equals
  a NumPy evaluation from primitive gradients, and its hand-written tangent
  agrees with complex-step derivatives, for Sutherland's law and constant
  viscosity.
* **Free-stream preservation**: a uniform flow with far-field conditions
  gives a residual below :math:`10^{-14}` on distorted meshes of every kind.
* **Discrete consistency**: a constant viscous flux (linear velocity field)
  gives no viscous residual at interior nodes.
* **Jacobian**: on a distorted mixed mesh with far-field, slip, no-slip
  (adiabatic and isothermal) markers, and on a second mesh with Dirichlet
  and pressure-outlet markers, the assembled Jacobian equals central
  differences of the residual to :math:`10^{-7}` relative, with both
  viscosity laws.
* **Independent assembly**: for a fluid at rest the momentum block of the
  Jacobian equals the compressible Stokes stiffness matrix assembled by
  ``warp.fem`` on tetrahedra and hexahedra.
* **Strong conditions**: the replaced rows of moving, isothermal and
  adiabatic walls and of Dirichlet markers equal their defining linear
  expressions, their Jacobian rows are exact, they have no pseudo-time term,
  and nodes shared by several strong markers follow the documented
  priority. CGNS ``BCWall*`` types map to no-slip walls.
* **Stabilization**: the viscous part of the local time step and of
  :math:`\tau_e` matches its definition on hexahedra.
* **Viscous strong residual**: the reconstructed divergence of the
  manufactured viscous flux converges under refinement on hexahedral,
  prism, tetrahedral and mixed meshes.
* **Wall forces**: on Couette flow with 8 cells across the channel, the
  wall shear stress from the discrete reaction is exact to 0.2 %.

Order of accuracy (manufactured solution)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The manufactured solution
(:class:`~rans_warp.verification.ns_mms.NavierStokesManufacturedSolution`)
is the Euler one of M3 with viscous terms; the source includes the
complex-step divergence of :math:`F^v`. All boundaries are Dirichlet
conditions: the one-sided viscous boundary flux of far-field faces is only
first-order accurate (:ref:`sec-viscous-terms`). Meshes and error norm are
those of the Euler study.

At Re = 100 every cell type converges at second order (2.06–2.08 on the
finest pair). Without the viscous strong residual the orders are higher
(2.1–2.5) and the errors 10–40 % smaller on these meshes: at Re = 100 the
SUPG term is small, and the reconstructed flux adds its own error. At
Re = 10 the viscous terms dominate the strong residual, and the orders are
1.75–1.87. Without the reconstruction the order there fell to 0.4–0.9
(measured during development, not in the table), because the SUPG term
then lacks an O(1) part of the strong residual. The reconstruction is
therefore on by default; its accuracy on simplices is an open item
(:doc:`../developer_guide/roadmap`).

.. image:: figures/ns_mms_light.png
   :class: only-light
   :alt: Discrete L2 error against mesh size for the Navier-Stokes
         manufactured solution on every cell type, at Re = 100 with and
         without the viscous strong residual and at Re = 10.

.. image:: figures/ns_mms_dark.png
   :class: only-dark
   :alt: Discrete L2 error against mesh size for the Navier-Stokes
         manufactured solution on every cell type, at Re = 100 with and
         without the viscous strong residual and at Re = 10.

.. csv-table:: MMS study of the Navier-Stokes discretization (``steps``: PTC steps to convergence)
   :file: data/ns_mms.csv
   :header-rows: 1

Compressible Couette flow
^^^^^^^^^^^^^^^^^^^^^^^^^

Flow between two isothermal plates (:class:`~rans_warp.verification.ns_mms.CouetteFlow`):
the upper wall moves at :math:`0.5\,a_\infty` and is 20 % hotter than the
lower one, :math:`Re = 10`, Prandtl 0.72, constant viscosity. The exact
solution has a linear velocity and a quartic temperature profile (viscous
heating), at constant pressure. The ends of the channel are Dirichlet
conditions with the exact state, the sides are slip planes. Unlike the
manufactured solution, this case tests the strong no-slip and isothermal
conditions and the viscous strong residual next to walls.

Hexahedra, pyramids and prisms with their triangles parallel to the walls
(the usual boundary-layer layout) converge at second order. Tetrahedra
reach 1.6 on the finest pair, and prisms with their triangles across the
channel only 1.2: on triangles the P1 gradient has no superconvergent
point, so the reconstructed viscous flux converges slowly
(:ref:`sec-viscous-terms`). Without the viscous strong residual the orders
are similar, but the errors are equal or larger at :math:`n = 16`.

.. image:: figures/couette_light.png
   :class: only-light
   :alt: Discrete L2 error against mesh size for compressible Couette flow;
         hexahedra, prisms and pyramids follow the slope-2 reference,
         tetrahedra slightly less steep; prisms with triangles across the
         channel converge at order 1.2.

.. image:: figures/couette_dark.png
   :class: only-dark
   :alt: Discrete L2 error against mesh size for compressible Couette flow;
         hexahedra, prisms and pyramids follow the slope-2 reference,
         tetrahedra slightly less steep; prisms with triangles across the
         channel converge at order 1.2.

.. csv-table:: Couette study (``normal_axis``: wall-normal coordinate; prisms extrude along :math:`z`)
   :file: data/couette.csv
   :header-rows: 1

Laminar flat plate (Blasius)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A flat plate of unit length at :math:`Re_L = 10^4` and
:math:`M_\infty = 0.2` (:func:`~rans_warp.verification.blasius.flat_plate_case`;
:func:`~rans_warp.mesh.generators.flat_plate_mesh`, hexahedra, 16 cells
upstream, 32 along the plate and 32 across, stretched toward the leading edge and the
wall). The plate is an adiabatic no-slip wall, a symmetry plane precedes
it, the inflow is a far field and the outflow and top boundaries are
pressure outlets. Shock capturing is off and the preconditioner is line
Gauss-Seidel. The run (3234 nodes) converges
to :math:`10^{-7}` relative in 79 PTC steps (6 minutes on the CPU device).
Between :math:`x = 0.03` and 0.9 the skin friction is within 2.4 % of
Blasius, :math:`C_f = 0.664/\sqrt{Re_x}`. It drifts slightly below
toward the trailing edge (2.8 % at :math:`x = 0.95`; not investigated
further), and the first two stations next to the leading-edge singularity
deviate by 4 %. The velocity profile at mid-plate is within 0.012
:math:`U_\infty` of Blasius.

.. image:: figures/flat_plate_light.png
   :class: only-light
   :alt: Left: skin friction times the square root of the local Reynolds
         number against Reynolds number, close to the Blasius constant
         0.664. Right: velocity profile at mid-plate against the similarity
         variable, on top of the Blasius profile.

.. image:: figures/flat_plate_dark.png
   :class: only-dark
   :alt: Left: skin friction times the square root of the local Reynolds
         number against Reynolds number, close to the Blasius constant
         0.664. Right: velocity profile at mid-plate against the similarity
         variable, on top of the Blasius profile.

Two findings shaped the setup:

* **Outflow condition**: with the characteristic far field on the outflow
  and top boundaries, the skin friction rose downstream to 46 % above
  Blasius. The far field imposes the free-stream acoustic invariant on the
  boundary layer that leaves the domain. The ``pressure_outlet`` condition,
  which imposes only the static pressure, fixes this
  (``test_flat_plate_outflow_conditions``).
* **Preconditioner**: ILU(0) did not converge in 100 PTC steps, while line
  Gauss-Seidel along the wall-normal lines did. The viscous wall-normal
  coupling is what the line methods were designed for (M4).

Produced by ``python scripts/verify_navier_stokes.py`` (all three studies,
about 20 minutes on the CPU device).

Results: SA-neg RANS (M6, part 1)
---------------------------------

Tests in ``tests/physics/test_sa_neg.py``,
``tests/physics/test_viscous.py``, ``tests/mesh/test_wall_distance.py``,
``tests/discretization/test_rans.py``, ``tests/verification/test_rans_mms.py``,
``tests/post/test_forces.py`` and ``tests/validation/test_rans_cases.py``;
theory in :doc:`../theory_manual/turbulence_model`.

* **SA-neg source**: the Warp source term equals an independent NumPy
  evaluation, and its hand-written tangent agrees with complex-step
  derivatives (with and without :math:`f_{t2}`); the samples cover both
  branches of the :math:`\tilde S` modification and the negative branch,
  which is also checked against a hand calculation. Zero :math:`\tilde\nu`
  gives zero source, and in the log layer
  (:math:`\tilde\nu = \kappa u_\tau d`) the source equals its exact value.
* **Turbulent viscous flux**: :math:`\mu_t`, the turbulent heat flux and the
  SA diffusion flux, and their tangent, agree with NumPy and complex-step
  evaluations.
* **Wall distance**: exact on planar walls, equal to a brute-force search on
  curved walls of every cell type, and accurate for thin layers far from the
  origin (where the single-precision BVH alone is not).
* **Jacobian**: the assembled RANS Jacobian equals central differences of
  the residual for a positive :math:`\tilde\nu` field and for one that changes
  sign, with and without :math:`f_{t2}`.
* **Free-stream preservation** with :math:`\chi_\infty = 3` on every cell
  type, strong :math:`\tilde\nu = 0` at no-slip walls, and the laminar limit
  (:math:`\chi = 0` reproduces the Navier-Stokes residual).
* **Forces**: pressure forces on planar faces are integrated exactly, and the
  lift, drag and pitching-moment axes follow the free stream.
* **RC and QCR2000 corrections** (M6): with RC (with and without
  :math:`f_{t2}`) the source matches NumPy and its tangent complex-step
  derivatives (strain-rate gradient held fixed); :math:`f_{r1}` is 1 in
  uniform flow and plane shear, :math:`-1` in solid-body rotation and 3 in
  irrotational strain, and on swirling flows :math:`u_\theta = c\,r^n` it
  equals the polar-coordinate form, :math:`\tilde r = (u_\theta/r)\,\omega_z
  S^2/D^4`, positive (production reduced) where the angular momentum grows
  outwards and negative where the flow is Rayleigh-unstable. The recovered
  velocity Hessian is exact for quadratic velocities at interior and
  boundary nodes of every cell type, with either set of unknowns. QCR2000
  gives the normal stresses :math:`\mp 2c_{cr1}\mu_t\,\partial u/\partial y`
  in plane shear, and its flux and tangent match NumPy and complex-step
  derivatives. The Jacobian with RC, QCR2000 and both equals central
  differences (frozen coefficients), free streams are preserved, and the
  model names in case files map to the right options.
* **Initial state**: the impulsive start keeps the free-stream pressure at
  adiabatic walls, and shock capturing gives no viscosity where the density
  is uniform (see :ref:`sec-shock-capturing` and the airfoil and wing
  cases below).

Order of accuracy (manufactured solution)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The manufactured solution
(:class:`~rans_warp.verification.rans_mms.RANSManufacturedSolution`) adds a
:math:`\tilde\nu` field and an analytic wall distance to the Navier-Stokes
one, at Re = 100. Two fields are used: a positive one
(:math:`\tilde\nu/\nu_\infty = 6 + 4\sin(x + y + z)`), and one that is
negative on about 35 % of the box
(:math:`0.5 + 2\sin(2(x + y + z))`), which exercises the SA-neg branch.
The error norm covers all six variables (:math:`\tilde\nu` scaled by its
mean); all boundaries are Dirichlet conditions.

With the reconstructed viscous strong residual every cell type converges at
second order for both fields (2.06–2.10 on the finest pair for the positive
field, 2.10–2.20 for the sign-changing one). Without it the order drops to
1.71 on hexahedra and 1.81 on mixed meshes, which is why the reconstruction
stays on by default. With pressure-primitive unknowns
(:ref:`sec-solution-variables`) the positive field converges at 2.07–2.10
on every cell type, with errors within a few percent of the conservative
ones. With SA-neg-RC-QCR2000 (the manufactured source uses the exact
:math:`\partial_k S_{ij}`; :math:`f_{r1}` ranges from :math:`-1.9` to
:math:`3.4` over the box) the orders on the finest pair are 1.97–2.14 for the
positive field and 2.05–2.20 for the sign-changing one. Differentiating the
patch-recovered velocity gradient for :math:`\partial_k S_{ij}`, the first
version, gave 1.72 on pyramids; the least-squares Hessian gives 2.14.

.. image:: figures/rans_mms_light.png
   :class: only-light
   :alt: Discrete L2 error against mesh size for the RANS manufactured
         solution on every cell type: positive nu-tilde with and without
         the viscous strong residual, with primitive unknowns, a
         nu-tilde field that changes sign, and both fields with the RC and
         QCR2000 corrections; all at slope 2.

.. image:: figures/rans_mms_dark.png
   :class: only-dark
   :alt: Discrete L2 error against mesh size for the RANS manufactured
         solution on every cell type: positive nu-tilde with and without
         the viscous strong residual, with primitive unknowns, a
         nu-tilde field that changes sign, and both fields with the RC and
         QCR2000 corrections; all at slope 2.

.. csv-table:: MMS study of the RANS discretization (``steps``: PTC steps to convergence)
   :file: data/rans_mms.csv
   :header-rows: 1

Turbulent flat plate (NASA TMR)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The zero-pressure-gradient plate of the NASA Turbulence Modeling Resource
:cite:p:`tmr` (:func:`~rans_warp.verification.turbulent_plate.turbulent_plate_case`):
:math:`M_\infty = 0.2`, :math:`Re = 5\times10^6` per unit length,
:math:`T_\infty = 300` K, :math:`\chi_\infty = 3`, a plate of length 2
behind a symmetry plane of length 0.33, hexahedra (12 cells upstream, 48
along the plate, 48 across with a geometric wall spacing of
:math:`2\times10^{-6}`, 5978 nodes). The run converges to :math:`10^{-9}`
relative in 147 PTC steps (25 minutes on the CPU device). The number of steps
depends on round-off: seven runs that differ in the last digit of a state, the
form of the GMRES update or the use of JFNK took 105 to 147. The skin friction at
:math:`x = 0.97` is 0.002669, 1.5 % below the TMR SA value of about 0.00271 on
its finest grids, with :math:`y^+ = 0.37` at the first node. Between
:math:`x = 0.3` and 1.9 the skin friction is 6–9 % below the correlation
:math:`0.455/\ln^2(0.06\,Re_x)`, as is SA on the TMR grids.

.. image:: figures/turbulent_plate_light.png
   :class: only-light
   :alt: Skin friction along the turbulent flat plate, slightly below the
         turbulent correlation and on top of the TMR SA value at x = 0.97.

.. image:: figures/turbulent_plate_dark.png
   :class: only-dark
   :alt: Skin friction along the turbulent flat plate, slightly below the
         turbulent correlation and on top of the TMR SA value at x = 0.97.

With the ILU factors in single precision (:ref:`sec-single-factors`) it takes 131
steps and 22,251 Krylov vectors instead of 25,528, to the same skin friction and drag
in nine and eight digits.

Three solver settings were needed:

* **CFL ramp through the transient**: the residual rises by more than an order of
  magnitude while the turbulent boundary layer develops. With the default
  CFL control (hold the CFL number while the residual rises) the CFL number
  fell to 80 and the run stalled with the skin friction still 58 % high;
  ramping by 1.2 per clean step (``cfl_growth_min = 1.2``,
  ``cfl_floor_above = 1e-7``) passes the transient.
* **Node order**: with the generator's plane-by-plane numbering, GMRES
  preconditioned by ILU(0) or line Gauss-Seidel hit its iteration limit at
  CFL numbers around :math:`10^3` and the residual dropped only
  :math:`10^{-5}`–:math:`10^{-6}` in 200–300 steps. Reverse Cuthill-McKee
  ordering (:func:`~rans_warp.mesh.ordering.rcm_order`) with ILU(0) and
  GMRES(80) converges.
* **No JFNK** (``jfnk = false``): with the default ``jfnk_epsilon`` the matrix-free
  solves fail from about step 47 on (450 to 950 times above their tolerance
  after 400 vectors at the three states checked), and every step is then repeated with
  the assembled Jacobian. The result is the same, but the run took 2.3 to 3 hours.

Airfoil and wing cases (DPW-8 OAT15A, W1)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The DPW-8 scatter cases ``cases/Oat15a`` (test case 1c: OAT15A airfoil,
:math:`M_\infty = 0.73`, :math:`Re_c = 3\times10^6`,
:math:`\alpha = 1.5^\circ`, Level-1 grid, 2340 nodes, symmetry planes
instead of periodic side walls) and ``cases/DPW8-W1`` (test case 1d: wing
W1, :math:`M_\infty = 0.76`, :math:`Re = 5\times10^6`,
:math:`\alpha = 0.5^\circ`, L1 grid, 150,292 nodes) are the first transonic
RANS cases. Findings so far:

* **Conservative unknowns fail at the wall**: during the start-up transient
  the wall becomes cold and dense (:math:`T_w` down to 0.3, against a
  recovery temperature of 1.09) and a wall node next to the blunt OAT15A
  trailing edge collapses (:math:`\rho \to 0`). The density of a no-slip
  wall node enters neither the Galerkin mass flux nor the wall pressure
  (both depend on :math:`\rho\mathbf u = 0` and :math:`\rho E` only); only
  heat conduction and SUPG determine it, a weakly controlled mode.
* **Pressure-primitive unknowns fix it on the airfoil**
  (:ref:`sec-solution-variables`, as in the Boeing SUPG codes
  :cite:p:`kamenetskiy2014`): with :math:`(p, \mathbf u, T, \tilde\nu)` the
  wall pressure is an unknown of the continuity row and the wall stays at
  the recovery temperature. The OAT15A Level-1 case drops the residual by
  eight orders in 150 steps (JFNK at the end), :math:`C_L = 0.7924`,
  :math:`C_D = 0.02140`, :math:`T_w = 1.077`–:math:`1.110`. With
  conservative unknowns the same run stops after 150 steps with
  :math:`\rho_{\min} = 2\times10^{-8}`.
* **YZ**\ :math:`\beta` **shock capturing is not usable in RANS**: from the
  free stream it switches on in the boundary layer after one step and every
  step is rejected, with either variable set. Started from the converged
  solution without it, the steps are accepted but the residual falls by only
  two orders in 150 steps and stalls, and the viscosity in the boundary layer
  (nondimensional, up to about 0.8) nearly doubles the drag:
  :math:`C_D = 0.0389` and :math:`C_L = 0.677`, against 0.0214 and 0.792
  without it. It also reaches several hundred in the large far-field cells,
  because the regularized length scale grows like :math:`h^2/\kappa`.
* **Turbulence scaling** (``turbulence_scale = 1000``, as in FUN3D's
  stabilized finite elements :cite:p:`anderson2018`) gives the same Level-1
  solution and reaches the round-off floor (about :math:`10^{-8}` of the
  initial residual; the far-field cells are :math:`10^{10}` times larger
  than the wall cells) by step 80 instead of past step 100. On **OAT15A
  Level 3** (19,302 nodes) it removes the stall: without it the residual
  grew 30-fold while lift built up and stayed there for 300 steps, dominated
  by the turbulence rows at the far-field nodes; with it the mean-flow
  residuals fall 2.5 orders below the free-stream ones in 300 steps
  (:math:`C_L = 0.8131`, :math:`C_D = 0.01549`, steady to four digits). The
  turbulence residual is still converging slowly (18 times below the
  unscaled run, 1.6 times its free-stream value), and GMRES with ILU(0)
  reaches its 300-iteration limit in some steps. :math:`\tilde\nu` reaches
  :math:`-67` above the near wake in both runs, a feature of the discrete
  solution on this grid.
* **Larsson shock capturing** (:ref:`sec-larsson-sensor`) stays off in the
  boundary layer and is accepted from the free stream. On OAT15A Level 3
  (with turbulence scaling) it removes the node-to-node :math:`C_p`
  oscillations that the solution without shock capturing has ahead of and
  behind the shock (:math:`x/c \approx 0.5`–0.75), as in
  :cite:t:`anderson2018`. :math:`C_L = 0.796`, :math:`C_D = 0.0171`. But the
  residual stalls at 0.4 of its initial value from step 100, and the sensor
  also switches on in the large smooth-flow cells above the airfoil
  (:math:`z/c` = 0.4–0.8, :math:`\nu` up to 8 in units of
  :math:`a_\infty\,\text{mm}`), where a smooth compression spans more than
  0.25 % of the speed of sound across one cell. On the coarse Level-1 grid
  this covers the whole supersonic region and lowers :math:`C_L` by 7 %
  (0.737). The case files keep shock capturing off for now.
* **W1 wing with primitive unknowns** (30 steps, 49 minutes on the CPU
  device): the wall still cools during the first steps (:math:`T_w` down to
  0.52 at step 12, :math:`\rho_{\min} = 0.19`) but then recovers
  (:math:`T_w \ge 0.96` at step 30), where conservative unknowns lost the
  wall within six steps. The run is still in the start-up transient
  (residual rising while lift develops, :math:`C_D` falling from 0.30 to
  0.10); see the 150-step Level-1 and Level-2 runs below.
* **SUPG on coarse boundary layers**: on the OAT15A Level-1 boundary layer
  (about eight points, growth ratio 1.5–2) the SUPG term at the first node
  off the wall is as large as the viscous term and cancels it, and a laminar
  flat plate on a similar wall-normal grid has a skin friction 32 % low at
  mid-plate. The reconstructed viscous divergence does not change this.
* **Checks that pass**: the adiabatic recovery temperature on a laminar
  flat plate at :math:`M_\infty = 0.73` is exact (1.0902–1.0906 against
  1.0904), the linear solves converge on the OAT15A Jacobian with every
  preconditioner, and every MMS study keeps second order with primitive
  unknowns (Euler, Navier-Stokes, Couette, SA-neg).

* **PTC controller after** :cite:t:`ahrabi2020` (:ref:`sec-ptc-ahrabi`), OAT15A
  Level 1, ILU(0), 150 steps, CPU device:

  .. list-table::
     :header-rows: 1

     * - Settings
       - Drop
       - Step at 1e-4 / 1e-6
       - Transient peak
       - GMRES at limit
     * - default
       - 1.7e-8
       - 66 / 76
       - step 40
       - 19
     * - ``line_search_residual = "unsteady"``
       - identical
       - 66 / 76
       - step 40
       - 19
     * - ``cfl_omega_keep = 0.2``
       - 1.8e-8
       - 66 / 99
       - step 33
       - 24
     * - both
       - 2.0e-8
       - 66 / 99
       - step 33
       - 24

  :math:`C_L` = 0.792372 and :math:`C_D` = 0.0214045 in every run.

  * **Unsteady line search:** no step was ever backtracked here, so it
    changes nothing.
  * **CFL hold:** it ramps the CFL number 3–6× faster through the start-up
    (10 against 1.8 at step 5) and passes the transient peak 7 steps
    earlier.
  * **Tail:** the end of the run is limited by GMRES (300 iterations), as
    in the default run.
  * **Next test:** the case where the limiter matters is W1. On an A10G, 60
    steps ended at CFL 84 with :math:`\omega` = 0.91, CL 0.482 and CD
    0.0231, still in the transient.
* **W1 wing, Levels 1 and 2** (``cases/DPW8-W1/case.toml``, SA-neg,
  primitive unknowns, 150 steps each on one A10G):

  .. list-table::
     :header-rows: 1

     * - Grid
       - Nodes
       - Residual drop
       - Wall time
       - :math:`C_L`
       - :math:`C_D` (pressure + viscous)
       - :math:`C_M`
     * - L1
       - 150,292
       - 4.2e-6
       - 4,255 s
       - 0.46682
       - 0.021066 (0.014955 + 0.006111)
       - −0.065321
     * - L2
       - 602,844
       - 1.9e-9
       - 12,229 s
       - 0.47263
       - 0.020541 (0.014466 + 0.006075)
       - −0.066311

  Neither run met the tolerance in 150 steps, but L2 converges much
  better than L1 and lift, drag and moment change little between the
  grids. The side force of these runs (:math:`C_Y` −0.0025 and 0.0217)
  is not meaningful: the forces were then integrated over every wall
  marker, slip walls included, so :math:`C_Y` held the pressure on the
  symmetry plane ``2_POS``. That plane carries a force along :math:`y`
  only, so :math:`C_L`, :math:`C_D` and :math:`C_M` are not affected.
  Forces are now integrated over the no-slip walls by default
  (``[reference] markers`` chooses others). Converging W1 and running the
  Level-3 grid wait for multi-GPU runs (M7).
* **ilu0_iterative on OAT15A Level 1** fails. Its Jacobi triangular sweeps
  become unstable once the CFL number passes about 13: GMRES hits its limit
  with a growing linear residual, and the run never leaves CFL 6–15. This
  is the high-CFL instability of iterated ILU smoothers described by
  :cite:t:`ahrabi2020`, which they cure with a preconditioner matrix at a
  capped CFL number.

The OAT15A Level-1 grid has 64 faces around the airfoil; workshop results
need the finer levels in any case.

CRM wing-body (DPW-8 test case 2a)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``cases/DPW8-CRM`` (:math:`M_\infty = 0.85`, :math:`Re = 5\times10^6`, :math:`\alpha = 2.5^\circ`, HeldenMesh
Level 1, 3.7 million nodes) has converged forces; the residual is at 1.3e-5 of its first value. The first two user runs on GPUs stopped at the smallest CFL number:

* From the uniform free stream after 28 steps, because the density of a node on the blunt wing trailing edge fell. The
  edge is two cells high and the node is in its middle.
* With ``initial_layer = 5.0`` after 119 steps, limited by the temperature next to the wing-fuselage junction.

Pieces of the grid with the far-field condition on the cut were run on a CPU with the settings of the case:

=================================  =============  ==================  ===================  ================  ===============
Piece (nodes)                      Start          ``wall_energy``     Residual             Wall temperature  Lowest density
=================================  =============  ==================  ===================  ================  ===============
Trailing edge, kink (3825)         uniform        full                stops at step 28     0.11 to 1.20      0.004
Trailing edge, kink (3825)         uniform        diffusive           stops at step 40     0.61 to 2.21      0.0004
Trailing edge, kink (3825)         layer 5.0      full                stalls at 4e-4       0.007 to 1.37     0.56
Trailing edge, kink (3825)         layer 5.0      diffusive           3e-10 in 46 steps    0.93 to 1.19      0.57
Trailing edge, tip (6640)          layer 5.0      diffusive           4e-10 in 41 steps    0.98 to 1.20      0.50
Fuselage tail end (9949)           layer 5.0      diffusive           8e-10 in 49 steps    1.03 to 1.16      0.60
Wing-fuselage junction (3484)      uniform        full                converged            1.10 to 1.15      0.84
Wing-fuselage junction (3484)      uniform        diffusive           4e-10 in 46 steps    1.11 to 1.19      0.84
Wing-fuselage junction (17939)     uniform        diffusive           converged            1.11 to 1.18      0.83
=================================  =============  ==================  ===================  ================  ===============

The first row stops at the same step and the same node, (1511, 423.3, 178.3), as the run of the whole grid.

The full energy equation of the wall node at the trailing edge loses heat to the flow through the first cell layer
(:ref:`sec-cold-wall-nodes`). Shock capturing, the entropy fix and the viscous strong residual make no difference to it.

What the diffusive form changes where both converge:

* Junction piece: pressure force by 0.005 %, friction by 0.2 %. The wall is 0.6 % warmer on average and up to 5 % at one
  node in the corner.
* Turbulent flat plate at Mach 0.85 (first cell :math:`y^+ = 1.05`, 6 + 16 by 24 cells): the same drag, 0.0026935, and
  wall temperature, 1.1306 to 1.1312.
* Manufactured solution with an adiabatic wall (hexahedra and prisms, 4, 8 and 16 cells): order 2.4 for the field and
  the wall temperature with both forms. On the finest mesh the errors of the diffusive form are 1.6 to 1.8 times larger.

The failure at the junction did not occur on the pieces. A third run, with both settings, passed steps 28 and 119. The time
limit of the machine ended it at step 448, at 0.6 % of the first residual (656, computed on a CPU) after a rise to 3,700. The
forces were still creeping. The references with the same turbulence model (SA-neg, all from the
`DPW8-Scatter repository <https://github.com/Drag-Prediction-Workshop/DPW8-Scatter/tree/main/TestCase2a>`__) are:

=============================================  ==============  ===========  ============  ===========
Solution                                       Nodes           :math:`C_L`  :math:`C_D`   :math:`C_M`
=============================================  ==============  ===========  ============  ===========
rans_warp, HeldenMesh Level 1, step 624        3.68 million    0.5156       0.02667       -0.1023
FELight, HeldenMesh Level 1 (003.07)           3.68 million    0.5089       0.02674       -0.0982
FELight, HeldenMesh Level 2 (003.07)           8.33 million    0.5119       0.02638       -0.0996
FELight, HeldenMesh Level 6 (003.07)           520 million     0.5170       0.02621       -0.1027
FELight, Cadence Level 5 (003.08)              279 million     0.5162       0.02619       -0.1021
OVERFLOW, Ames Level 5 (003.09)                414 million     0.5159       0.02636       -0.1021
=============================================  ==============  ===========  ============  ===========

On the same grid the lift is 1.3 % above that of FELight, the drag 0.7 counts below and the moment 0.004 more nose-down. All
three are closer to FELight's finest grid, except the drag, which is 4.5 counts above it. At the lift of that grid (drag
corrected by 6.3 counts per 0.01 of :math:`C_L`, from the FELight polar of entry 003.01 between 2.50 and 2.75 degrees) the drag
of Level 1 is 5 counts above it here, 10 with FELight on Level 1 and 5 with FELight on Level 2. Whether both codes tend to the
same values needs a second level.

From step 335 to 448 the CFL number stayed at 657 with the assembled Jacobian: the line search took 0.25 to 0.75 of each step,
in the same pattern while the residual fell from 47 to 4. A nonlinearity would fade with the residual, an error of the
Jacobian does not. The RAE 2822 airfoil (27,874 nodes, :math:`M_\infty` = 0.729, :math:`\alpha` = 2.31°, solver settings of
the CRM case without ``initial_layer``, CPU) shows the same pattern, and exact products (JFNK) from the same state remove it:

========================  ====================  ===================  ===================  ====================
From step 66              Residual at step 66   Residual at step 81  Later                CFL number
========================  ====================  ===================  ===================  ====================
Assembled Jacobian        8.0e-4                6.4e-4               3.9e-4 (step 104)    195 to 438
Exact products (JFNK)     8.0e-4                1.9e-7               --                   195 to 10,000
========================  ====================  ===================  ===================  ====================

With JFNK every step but the first was taken in full. ``jfnk_below`` of the CRM case is therefore 1e-1 instead of 1e-3.

On the full grid this holds only up to CFL 657. There the JFNK steps 447 and 453 were taken in full, each with 18 %
less residual. At CFL 985 to 2217 every JFNK solve failed, with true linear residuals of 1 to 26 after 100 vectors, and the
assembled ones ended at 0.03 to 0.7; the CFL number fell back to 657 every six steps. The cause is not known. The airfoil does
not show it, neither with a finite-difference step 11 times larger (the ratio of the norms of the two grids; up to CFL 2217)
nor with an uncapped preconditioner (``cfl_cap``, up to CFL 4989). ``cfl_max`` of the case is therefore 657. With a ``cfl_cap`` below that as well (300 was suggested; the log shows that a cap was
active) steps 590 to 624 were full JFNK steps with 58 vectors to the tolerance of 1e-3, where 100 had left 0.008 to 0.03, so the
ILU(0) preconditioner was at least part of the problem. The residual falls by 2.8 % per step at the end. On the airfoil, JFNK
held at this CFL number takes 10 to 16 % off the residual in every step (steps 81 to 94) and does not stall.

A piece at the wing-root trailing edge (17,887 nodes, initial state kept on the cut) does not converge: its residual
stalls at 1.3e-4 of the first value. The largest residuals are in the wake next to the cut, so this may come from the cut.

Turbulent ONERA M6: deep convergence with the Ahrabi-Mavriplis strategy
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``cases/onera_m6/turb_hexa.toml``: the SU2 ``turb_ONERAM6`` grid (43,008
hexahedra, 46,417 nodes), :math:`M_\infty` = 0.8395, :math:`\alpha` = 3.06°,
:math:`Re` = 11.72 million on the mean aerodynamic chord, SA-neg without
:math:`f_{t2}`, primitive unknowns, turbulence scale 1000, no reconstructed
viscous strong residual. CPU device, five runs sharing the machine (the wall
times are not comparable). Paper settings unless noted: ``controller =
"ahrabi"``, CFL from 1 with :math:`\beta` = 1.5, :math:`\omega_{min}` = 0.1,
:math:`\theta` = 0.2, FGMRES to :math:`10^{-3}` with 100 vectors and no
restart, ``preconditioner = "ilub"`` (20 sweeps, :math:`\omega_L` = 0.4),
``cfl_cap`` = 1000, RCM ordering. The case file uses the settings of the
pressure-switch row.

.. list-table::
   :header-rows: 1

   * - Run
     - Steps to :math:`10^{-6}` / :math:`10^{-10}`
     - Final drop
     - Krylov vectors
     - :math:`C_L` / :math:`C_D`
   * - SER, ILU(0) applied once, RCM (previous settings)
     - — / — (100 steps)
     - 2.5e-4
     - 8415
     - 0.270272 / 0.0178045
   * - Ahrabi, ILUB, JFNK from step 1, no shock capturing
     - 68 / 72
     - 4.6e-12
     - 797
     - 0.270272 / 0.0178045
   * - same, JFNK below :math:`10^{-3}`
     - 66 / 70
     - 5.5e-12
     - 737
     - same
   * - same as row 2 with ILU(0) applied once (dual CFL kept)
     - 68 / 74
     - 2.4e-11
     - 3004
     - same
   * - row 2 + pressure switch (:math:`\kappa_s` = 0.5, ramp 0.05–0.2)
     - 57 / 61
     - 4.7e-12
     - 1513
     - 0.271668 / 0.0182939
   * - row 2 + IRS, :math:`c` = 5
     - failed (CFL to 0.1 at step 65)
     - 1.4e-1
     - —
     - —

* **The controller and the dual-CFL matrix carry the result.** With either
  preconditioner the run reaches :math:`10^{-10}` in 70–74 steps; the tail is
  quadratic, with the CFL number multiplied by 1.5 per step up to
  :math:`10^6`. SER with one ILU(0) application stalls above CFL 1000,
  where GMRES hits 300 iterations.
* **ILUB makes the linear solves converge**: about 40 vectors per step at
  the end. ILU(0) applied once hits the 100-vector limit in every late step
  (relative residual 0.1–0.3, accepted under ``linear_accept_tol`` = 0.5)
  and still converges, with 4 times more vectors.
* **JFNK from the first step gains nothing here** (72 against 70 steps). The
  assembled Jacobian is exact apart from the frozen cell coefficients
  (``scripts/jacobian_check.py``: J v against central differences is exact to
  :math:`10^{-10}` with frozen coefficients; freezing them costs 0.1–6 % in
  the mean-flow rows after 10 steps, up to 26 % in the wall layer at the free
  stream).
* **Without shock capturing**, the update limiter holds the CFL number at
  195 for 25 steps: the nodes that set :math:`\omega_{\rho T}` are above the
  outboard upper surface at the shock (:math:`x/c \approx 0.65`), where each
  Newton update asks for an 80 % change of density. The run gets through, but
  with the pressure switch the limiter no longer acts there and the run
  needs 11 steps fewer. Shock capturing changes :math:`C_L` by 0.5 % and
  :math:`C_D` by 2.7 %. Its parameters are not tuned.
* **With SER, the pressure switch stalls** (limit cycle at CFL 2–5): the
  steady-residual line search rejects the steps where the switch turns
  on. The pseudo-transient line search of the Ahrabi controller does not.
* **Implicit residual smoothing** with :math:`c` = 5 and no shock capturing
  drove the CFL number to its minimum. The paper found no gain on its
  coarse grids either; smaller :math:`c` with shock capturing is untested.
* OAT15A Level 1 with the default (SER) settings is unchanged after these
  changes: drop 1.7e-8 in 150 steps, :math:`C_L` = 0.792372, :math:`C_D` =
  0.0214045.

Produced by ``python scripts/verify_rans.py`` (MMS and flat plate, about
an hour on the CPU device).

Verification (is the code solving the equations right?)
-------------------------------------------------------

* Exactness of shape functions and quadrature on every element type (M1).
* Comparison of the scalar SUPG operator with an independent ``warp.fem``
  assembly on tetrahedral and hexahedral meshes (M2).
* Method of manufactured solutions: second-order spatial convergence on
  tetrahedral, pyramid, prism, hexahedral and mixed meshes for scalar
  advection-diffusion (M2), Euler (M3), Navier-Stokes (M5) and SA-neg (M6).
* Compressible Couette flow, an exact solution with walls (M5).
* Uniform flow on moving meshes, change of observer and the linearized frequency domain against BDF2 (M15).
* Flutter of a typical section with analytical aerodynamics, generalized forces against converged flows on displaced meshes (M16).
* Jacobians against finite differences (every milestone).
* Partitioned against serial results (M7).

Validation (are we solving the right equations?)
------------------------------------------------

* Supersonic wedge (oblique shock relations), subsonic bump, ONERA M6
  (inviscid) (M3).
* Laminar flat plate (Blasius) (M5).
* NASA TMR cases :cite:p:`tmr`: zero-pressure-gradient flat plate (M6,
  done), bump-in-channel, NACA 0012 (M6).
* Flutter boundary of the AGARD wing 445.6 (M16, inviscid; RANS on coarse grids only); Benchmark Supercritical Wing (to do on a GPU).
* DPW-8 CRM wing-body and HLPW-6 CRM-HL against workshop results (M10).

Results: partitioned solver (M7)
--------------------------------

Tests in ``tests/linalg/test_distributed.py``, with several partitions on one
device (simulated ranks); the same tests marked ``multigpu`` place partitions
on different GPUs.

The ``multigpu`` tests pass on a node with four A10G GPUs (user run,
2026-12-22): the partitioned Euler and RANS residuals, the Euler Jacobian with
ILU(0) additive Schwarz and FGMRES, and an Euler PTC solve.

* Partitions: every node is owned exactly once; RCB parts differ by at most a
  few nodes; nodes of level below the overlap see all their cells; local cells
  and boundary faces are global ones; send and receive lists name the same
  global nodes. METIS partitions (``pymetis``) are tested when installed.
* Halo exchange restores every halo value from its owner.
* Residual of 4 partitions vs the serial residual, on a perturbed mixed mesh
  with every boundary condition and a non-uniform state:

  .. list-table::
     :header-rows: 1

     * - Discretization
       - overlap 1
       - overlap 2
       - overlap 3
     * - Euler (shock capturing on)
       - 0
       - 0
       - 0
     * - Navier-Stokes
       - 2.4e-2
       - 3.7e-4
       - 0
     * - RANS (SA-neg)
       - 6.5e-3
       - 9.9e-5
       - 0

  (maximum difference relative to the largest residual). SA-neg-RC-QCR2000
  (the RC velocity Hessian is also fitted over two rings at boundary nodes)
  equals the serial residual with three layers as well. The viscous
  discretizations need three cell layers because of the reconstructed viscous
  flux (:doc:`../theory_manual/parallelization`); with them the residual and
  the Jacobian-vector product equal the serial ones (bitwise on the CPU).
* Distributed FGMRES without preconditioner takes the same iterations as the
  serial solver and gives the same solution to 1e-9; with one partition,
  additive Schwarz with ILU(0) is the serial ILU(0) solve.
* Additive Schwarz with ILU(0), ILUB, line Gauss-Seidel and block Jacobi
  local solvers converges on 4 partitions. GMRES iterations (tolerance 1e-8)
  for an Euler Jacobian with a pseudo-time diagonal on a mixed
  :math:`8^3` box. They were measured with :math:`L = 2` cell layers before
  the overlap was limited to :math:`k \le L - 1`, so the last column includes
  incomplete subdomain rows:

  .. list-table::
     :header-rows: 1

     * - partitions
       - overlap 0 (block Jacobi)
       - overlap 1
       - overlap 2
     * - 1
       - 8
       - 8
       - 8
     * - 2
       - 10
       - 8
       - 8
     * - 4
       - 11
       - 8
       - 8
     * - 8
       - 12
       - 8
       - 8

Partitioned PTC (``tests/solver/test_ptc_distributed.py``):

* One partition takes the serial steps (same linear iterations, CFL numbers
  and residuals to round-off), with the SER controller and with the
  Ahrabi-Mavriplis controller, ILUB, dual CFL, primitive unknowns and turbulence
  scaling.
* Euler manufactured solution (mixed :math:`5^3` box, ILU(0)):
  with :math:`k = L = 1` (3 and 6 partitions) the linear solves of the last steps hit the
  300-iteration limit (subdomain rows of the outermost level lack cells); with
  complete subdomain rows (4 partitions) the solve takes 9 steps (8 serial) with 6 to 21
  GMRES iterations per step:

  .. list-table::
     :header-rows: 1

     * - cell layers :math:`L`
       - Schwarz overlap :math:`k`
       - steps
       - GMRES iterations per step
     * - 1
       - 0
       - 9
       - 13 – 34
     * - 2
       - 1
       - 9
       - 6 – 21
     * - 3
       - 2
       - 9
       - 6 – 21

* SA-neg flat plate (198 nodes, primitive unknowns, Ahrabi-Mavriplis
  controller, ILUB with dual CFL 100, JFNK, turbulence scale 100): 22 steps
  serial and on 2 or 4 partitions; total GMRES iterations:

  .. list-table::
     :header-rows: 1

     * - partitions
       - :math:`k = 0`
       - :math:`k = 1`
       - :math:`k = 2`
     * - 1 (serial)
       - 104
       - 104
       - 104
     * - 2
       - 320
       - 149
       - 138
     * - 4
       - 461
       - 229
       - 176

  The solution, wall forces and eddy viscosity equal the serial ones to the
  convergence tolerance.
* ``rans-warp run`` with ``[parallel] partitions = 3`` on the laminar flat
  plate (line Gauss-Seidel): the same number of steps and the serial force
  coefficients to 1e-7; a partitioned run continues from a restart file.
* **DPW-8 W1 Level 1 on 1, 2 and 4 A10G** (150,292 nodes, first 30 steps,
  ``scripts/gpu_scaling.py``, one partition per GPU, ``schwarz_overlap`` = 1). Times
  are the solver times without the first step:

  .. list-table::
     :header-rows: 1

     * - Preconditioner
       - GPUs
       - Krylov vectors
       - Time [s]
       - Speedup
       - Time per vector [s]
     * - ``ilub`` (20 sweeps)
       - 1
       - 229
       - 522.1
       - 1.00
       - 2.300
     * -
       - 2
       - 365
       - 504.0
       - 1.04
       - 1.392
     * -
       - 4
       - 529
       - 500.4
       - 1.04
       - 0.951
     * - ``ilu0`` (one solve)
       - 1
       - 879
       - 434.7
       - 1.00
       - 0.496
     * -
       - 2
       - 483
       - 213.6
       - 2.04
       - 0.445
     * -
       - 4
       - 457
       - 135.6
       - 3.21
       - 0.299

  With ``ilub`` the extra Krylov vectors of the Schwarz preconditioner cancel the
  time saved per vector. With one ILU(0) solve per vector, 4 GPUs are 3.7 times
  faster than with ``ilub``. Its speedups are not parallel efficiency: the runs
  take different nonlinear paths, and the one on 1 GPU needed almost twice the
  vectors. A halo exchange takes 0.3 ms on 2 GPUs and 2 ms on 4, a small part of a
  vector. After 30 steps the runs are still in the transient (residual 0.26 to
  0.68 of the initial one), so the forces are not comparable yet, and the cost of
  ``ilu0`` at large CFL numbers is not measured on this case.
* **The same case over its 150 steps** with ``ilu0``. The forces agree on 1, 2
  and 4 GPUs to 6e-6 of :math:`C_L`, and with the earlier run on one GPU with
  ``ilub`` (:math:`C_L` 0.46682, :math:`C_D` 0.021066, :math:`C_M` −0.065321,
  residual drop 4.2e-6, 4,255 s of total wall time):

  .. list-table::
     :header-rows: 1

     * - GPUs
       - Residual drop
       - :math:`C_L`
       - :math:`C_D`
       - :math:`C_M`
       - Krylov vectors
       - Time [s]
       - Speedup
       - Fixed time per step [s]
       - Time per vector [s]
     * - 1
       - 4.0e-6
       - 0.466821
       - 0.021066
       - −0.065321
       - 11,090
       - 3463.8
       - 1.00
       - 7.75
       - 0.238
     * - 2
       - 3.1e-6
       - 0.466818
       - 0.021067
       - −0.065321
       - 11,876
       - 2397.4
       - 1.44
       - 4.66
       - 0.159
     * - 4
       - 3.2e-6
       - 0.466820
       - 0.021067
       - −0.065321
       - 12,393
       - 1799.8
       - 1.92
       - 2.70
       - 0.121

  The last two columns are fitted to the step times. The Krylov vectors grow by
  only 12 % on 4 GPUs; the work per step scales by 2.9 and the work per vector by
  2.0, and the vectors take about four fifths of the time. Combining these fits
  with the 30-step ``ilub`` runs gives an estimate, not a profile, of the cost of
  a vector: about 30 % for the ILU(0) solve, the rest for the JFNK residual
  evaluation and the orthogonalization. No run met the tolerance in
  150 steps; the residual was still falling at the last one.
* **JFNK or the assembled Jacobian** (same case, ``ilu0``, 4 GPUs, 150 steps).
  The assembled products halve the time per Krylov vector and need fewer
  vectors, but the run takes more steps: after 150 the residual is 56 times larger
  and :math:`C_L` differs by 6.5e-4 (relative):

  .. list-table::
     :header-rows: 1

     * - Operator
       - Residual drop
       - :math:`C_L`
       - :math:`C_D`
       - Krylov vectors
       - Time [s]
       - Time per vector [s]
     * - JFNK from the first step (``jfnk_below = inf``)
       - 3.2e-6
       - 0.466820
       - 0.021067
       - 12,393
       - 1799.8
       - 0.121
     * - Assembled only (``jfnk = false``)
       - 1.8e-4
       - 0.467122
       - 0.021072
       - 3,465
       - 600.6
       - 0.058

  Steps and seconds to each residual drop, with a third run that switches from the
  assembled Jacobian to JFNK at a drop of 1e-3 (``jfnk_below = 1e-3``, the default
  setting):

  .. list-table::
     :header-rows: 1

     * - Operator
       - 1e-1
       - 1e-2
       - 1e-3
       - 1e-4
       - 1e-5
       - After 150 steps
       - Rejected steps
     * - JFNK
       - 33 / 185
       - 58 / 478
       - 75 / 794
       - 94 / 1071
       - 129 / 1521
       - 3.2e-6 (1800 s)
       - 21
     * - Assembled, then JFNK
       - 40 / 126
       - 83 / 296
       - 116 / 455
       - 134 / 713
       - —
       - 3.4e-5 (917 s)
       - 9
     * - Assembled
       - 40 / 126
       - 83 / 296
       - 116 / 456
       - —
       - —
       - 1.7e-4 (601 s)
       - 2

  JFNK needs fewer steps and more time: the switched run is 1.5 to 1.75 times faster
  to the drops both reached. In every run the smallest residual is that of the last
  or last but one step, so the 150-step runs were cut off by the step limit, not stalled. In
  the JFNK run 49 JFNK linear solves were not accepted (up to 100 vectors each);
  in 21 of these steps the assembled retry also failed, in the line search, and the
  controller cut the CFL number (292 at the last step).

  Continued from their restart files, the switched run reached 1e-5 at step 174
  (1234 s), 1e-6 at step 203 (1689 s) and 1.6e-8 at step 300 (3333 s); the
  assembled run needed 355 steps (1384 s) for 1e-5 and was at 4.2e-6 after 450
  steps (1746 s). The switch is worth its cost below a drop of about 1e-5 and
  makes no difference above, so it is the default of the W1 case. In its 300
  steps 106 JFNK linear solves were not accepted; 26 of these steps were rejected.

  The failed attempts used 10,539 of the run's 23,650 Krylov vectors (45 %), all at
  CFL numbers of 657 and above, 94 of the 106 at 985 or 657. Their true linear residuals are
  0.5 to 2.2, although some of the solves stopped before the 100 vectors allowed,
  which GMRES does only when its own estimate meets the tolerance of 1e-3: the
  finite-difference products were not those of one linear operator. The final coefficients are
  :math:`C_L` = 0.466816, :math:`C_D` = 0.021067, :math:`C_M` = -0.065321 for the
  switched run and 0.466820, 0.021067, -0.065321 for the assembled one.

.. _sec-results-jfnk-step:

* **Finite-difference step of the JFNK products.** ``scripts/jfnk_step_check.py``
  repeated one step at CFL 985 from the last state of the switched run (step 300,
  4 GPUs, at most 100 vectors, tolerance 1e-3):

  .. list-table::
     :header-rows: 1

     * - ``jfnk_epsilon``
       - Vectors
       - True linear residual
       - Step taken with
       - Relaxation
     * - 1.5e-9
       - 92
       - 25
       - assembled Jacobian
       - 0.207
     * - 1.5e-8 (default)
       - 86
       - 1.86
       - assembled Jacobian
       - 0.207
     * - 1.5e-7
       - 100
       - 0.131
       - JFNK
       - 1
     * - 1.5e-6
       - 100
       - 0.0158
       - JFNK
       - 1
     * - 1.5e-5
       - 100
       - 0.831
       - assembled Jacobian
       - 0.207

  Up to 1.5e-6 the error falls by about a factor of ten for each factor of ten in the
  step, as round-off does; at 1.5e-5 the error of the difference formula dominates. The W1 case uses
  1.5e-6.

  The full Level 1 run with 1.5e-6, against the same run with the default step (300
  steps, 4 GPUs; steps / seconds):

  .. list-table::
     :header-rows: 1

     * - ``jfnk_epsilon``
       - 1e-4
       - 1e-5
       - 1e-6
       - 1e-8
       - Smallest drop
       - Failed JFNK attempts
       - Vectors (in failed attempts)
     * - 1.5e-8
       - 134 / 713
       - 174 / 1234
       - 203 / 1689
       - —
       - 1.6e-8 (step 300, 3333 s)
       - 106
       - 23,650 (10,539)
     * - 1.5e-6
       - 137 / 743
       - 149 / 932
       - 167 / 1223
       - 191 / 1655
       - 1.1e-9 (step 255)
       - 41
       - 16,454 (4,808)

  After about step 230 the second run stays at a residual norm of 3.2e-9 to 3.9e-9,
  a drop of about 1.1e-9. There both operators give
  well-solved updates (relative linear residual below 1e-3, CFL 11 to 38) along which
  the residual rises at every sampled relaxation, so the CFL number is cut to 3.4 and
  no further progress is made. Whether this floor is round-off in the residual or a
  term that is not smooth is not known. The solver's default stays at 1.5e-8: other
  cases have not been compared.

* **Level 2 with these settings** (4 GPUs) does not converge well. At steps 277 to 290 the CFL number is
  292 and the residual falls by about 0.7 % per step. The assembled linear
  solves converge in 27 vectors, so ILU(0) is not the limit; every JFNK solve stops
  after about 50 vectors on the GMRES estimate with a true relative residual of 1.7
  to 2.8, and the assembled retry is relaxed to about 0.25, which holds the CFL number.
  The earlier run with ILUB, JFNK from the first step and the default
  ``jfnk_epsilon`` reached 1.9e-9 in 150 steps on this grid. The step
  1.5e-6 was the cause: one step repeated from the last state (step 300, CFL 292,
  tolerance 1e-3) gives

  .. list-table::
     :header-rows: 1

     * - ``jfnk_norm``
       - ``jfnk_epsilon``
       - Vectors
       - True linear residual
       - Step taken with
       - Relaxation
     * - ``state``
       - 1.5e-9
       - 69
       - 0.581
       - assembled Jacobian
       - 0.258
     * - ``state``
       - 1.5e-8
       - 61
       - 0.0549
       - JFNK
       - 1
     * - ``state``
       - 1.5e-7
       - 61
       - 0.108
       - JFNK
       - 1
     * - ``state``
       - 1.5e-6
       - 51
       - 2.88
       - assembled Jacobian
       - 0.258
     * - ``state``
       - 1.5e-5
       - 100
       - 1.67
       - assembled Jacobian
       - 0.258
     * - ``scaled``
       - 1.5e-9
       - 45
       - 2.29
       - assembled Jacobian
       - 0.258
     * - ``scaled``
       - 1.5e-8
       - 69
       - 0.0678
       - JFNK
       - 1
     * - ``scaled``
       - 1.5e-7
       - 64
       - 6.1e-3
       - JFNK
       - 1
     * - ``scaled``
       - 1.5e-6
       - 53
       - 9.5e-4
       - JFNK
       - 1
     * - ``scaled``
       - 1.5e-5
       - 45
       - 2.65
       - assembled Jacobian
       - 0.258

  With the norms of the state no value meets the tolerance, and the value that suits
  the late Level 1 state fails here. With the norms of the scaled unknowns, where the
  turbulence unknown does not set the step of the mean flow, 1.5e-8 to 1.5e-6 all give
  a full Newton step and 1.5e-6 meets the tolerance. ``jfnk_norm = "scaled"`` is to be
  checked on the Level 1 state and in full runs before it becomes the default.

  Continued from step 300 after this check, the Level 2 run converged in 39 more steps
  (1679 s, 4 GPUs) to a residual norm of 1.7e-8, with CFL numbers up to 7500 accepted. Its
  coefficients are those of the earlier 1-GPU run with ILUB:

  .. list-table::
     :header-rows: 1

     * - Level 2
       - :math:`C_L`
       - :math:`C_D`
       - :math:`C_M`
     * - 1 GPU, ILUB
       - 0.47263
       - 0.020541
       - -0.066311
     * - 4 GPUs, ILU(0)
       - 0.472635
       - 0.020541
       - -0.066311

  In the last steps, above a CFL number of about 2000, the JFNK solves use all 100 vectors
  and end at relative residuals of 0.1 to 1; three steps were rejected there. The
  time from the free stream is still to be measured, because the first 300 steps
  used the step size that fails on this grid.

.. _sec-results-linearized:

Results: linear solves without the time term (M11)
--------------------------------------------------

:math:`J x = b` and :math:`J^T y = c` with the exact assembled Jacobian at a converged state, to a
relative residual of 1e-8 (:class:`~rans_warp.solver.linearized.LinearizedSolver`), on a CPU.

* **Turbulent flat plate** (5,978 nodes). Krylov vectors, restart 200:

  .. list-table::
     :header-rows: 1

     * - Preconditioner
       - Factors / matrix
       - :math:`J x = b`
       - :math:`J^T y = c`
     * - ILU(0)
       - 1
       - not converged in 800
       - not converged in 800
     * - ILU(1)
       - 1.42
       - 85
       - 81
     * - ILU(2)
       - 1.84
       - 67
       - 61
     * - ILU(3)
       - —
       - 53
       - 48
     * - ILU(4)
       - —
       - 45
       - 40

* **ONERA M6 wing, turbulent** (46,417 nodes, ``cases/onera_m6/turb_hexa.toml``). The state was
  converged to a residual norm of 3.6e-13 (:math:`C_L` 0.271668, :math:`C_D` 0.0182939): 54
  pseudo-transient steps with the exact matrix and ILU(1), then Newton steps without the time term by
  the same solver (8.3e-5 to 1.1e-10 in three steps). Right-hand sides: the response to the angle of attack and the
  pressure lift (``scripts/linear_solve_check.py``):

  .. list-table::
     :header-rows: 1

     * - Preconditioner
       - Partitions
       - Restart
       - Vectors, :math:`J` / :math:`J^T`
       - Time [s], :math:`J` / :math:`J^T`
       - Difference of the slopes
     * - ILU(0)
       - 1
       - 200
       - 674 / 744
       - 214 / 242
       - 3.0e-9
     * - ILU(1)
       - 1
       - 200
       - 366 / 398
       - 135 / 148
       - 3.2e-9
     * - ILU(1)
       - 1
       - 500 (none)
       - 316 / 340
       - 140 / 162
       - 1.9e-8
     * - ILU(2)
       - 1
       - 200
       - 263 / 294
       - 126 / 150
       - 6.1e-9
     * - ILU(1), overlap 1
       - 4
       - 200
       - 821 / 895
       - 408 / 457
       - 3.2e-9
     * - ILU(1), overlap 1
       - 4
       - 500
       - 688 / 770
       - 469 / 522
       - 1.5e-8
     * - ILU(1), overlap 2
       - 4
       - 200
       - 679 / 725
       - 393 / 392
       - 1.5e-8

  Up to three such runs shared the machine, so the times are indicative.

  The same on L40S GPUs (user run, 2026-12-26; four on one node). The steady flow was converged there too, in 61 steps and 690 s, to the same
  :math:`C_L` 0.271668 and :math:`C_D` 0.0182939. Every solve takes the same number of vectors as on the CPU, and the slopes agree with
  each other to 1e-8:

  .. list-table::
     :header-rows: 1

     * - Preconditioner
       - GPUs
       - Vectors, :math:`J` / :math:`J^T`
       - Time [s], :math:`J` / :math:`J^T`
       - Time per vector [ms]
       - Difference of the slopes
     * - ILU(0)
       - 1
       - 674 / 744
       - 22.1 / 25.0
       - 33 / 34
       - 3.0e-9
     * - ILU(1)
       - 1
       - 366 / 398
       - 38.8 / 42.1
       - 106 / 106
       - 3.2e-9
     * - ILU(2)
       - 1
       - 263 / 294
       - 78.4 / 86.8
       - 298 / 295
       - 6.1e-9
     * - ILU(1), overlap 1
       - 4
       - 821 / 895
       - 88.0 / 97.8
       - 107 / 109
       - 3.2e-9

  The order of the preconditioners is the reverse of that on the CPU: ILU(0) needs the most vectors but is the fastest, because the factors with fill have 2.4 and 4.6
  times as many levels (:ref:`sec-iluk`), which a GPU works off one after the other. ILU(1) remains the default, because ILU(0) fails on the flat plate above.
  Four GPUs take more than twice as long as one on this small grid: the time per vector does not fall, and the Schwarz preconditioner needs 2.2 times the vectors.

  **Factors in single precision** (:ref:`sec-single-factors`; user run on an L40S, 2026-12-28). The steady flow converges in 61 steps to 4.6e-12 of the first
  residual with either precision, with 1504 (double) and 1519 (single) Krylov vectors in 596 and 544 s (without the first step), to the same :math:`C_L` 0.271668
  and :math:`C_D` 0.0182939. The solves above take the same number of vectors with either precision, and the slopes agree to 10 digits:

  .. list-table::
     :header-rows: 1

     * - Preconditioner
       - Time [s], :math:`J` / :math:`J^T`, double
       - single
       - Set-up [s], double
       - single
     * - ILU(0)
       - 21.8 / 24.6
       - 20.2 / 23.0
       - 0.6
       - 0.8
     * - ILU(1)
       - 38.7 / 42.2
       - 35.9 / 39.0
       - 2.8
       - 4.1
     * - ILU(2)
       - 78.9 / 87.2
       - 72.2 / 79.3
       - 28.7
       - 43.1

  All solves give a pressure lift slope of 0.0925181 per degree. Converged runs at
  :math:`\alpha \pm 0.002` degrees give the same number to 4.5e-7 (central difference, fixed force
  directions). With :math:`\pm 0.02` degrees the difference is 5.4e-4: the pressure
  switch of the shock capturing is not smooth, so finite differences need small steps here.

  One solve of :math:`J x = b` (440 vectors to 1e-9) gives the slopes of every coefficient with
  :func:`~rans_warp.post.forces.force_derivatives`, at fixed force directions:

  .. list-table::
     :header-rows: 1

     * - Slope per degree
       - Linear solve
       - Converged runs, :math:`\pm 0.002` degrees
       - Relative difference
     * - :math:`C_L`
       - 0.092662032
       - 0.092662074
       - 4.5e-7
     * - :math:`C_D`
       - 0.0029440894
       - 0.0029440932
       - 1.3e-6
     * - :math:`C_M`
       - −0.032685533
       - −0.032685563
       - 9.3e-7
     * - :math:`C_L`, viscous
       - 1.4391780e-4
       - 1.4391847e-4
       - 4.7e-6
     * - :math:`C_D`, viscous
       - −2.0430069e-5
       - −2.0429105e-5
       - 4.7e-5

  The converged state is harder than an intermediate one: at step 26 of the same run ILU(1) needed
  91 / 88 vectors. Four partitions take 2.2 times the vectors of one. A larger
  Krylov space or a second level of overlap recovers part of that.

* **Force derivatives** (``tests/post/test_force_derivatives.py``): on a 33-node mixed mesh the
  derivatives of all coefficients, pressure and viscous parts, equal central differences to 1.4e-8 or better
  for Euler, Navier-Stokes and RANS, with every shock-capturing option, RC, QCR2000 and the
  reconstructed viscous flux (best of three step sizes); four partitions give the serial values to
  round-off.

DPW-8 W1 and GPUs are still to be measured.

.. _sec-results-adjoint:

Results: steady adjoint (M12)
-----------------------------

Gradients of ``rans-warp adjoint`` against central differences of converged runs at :math:`D \pm h`
(``scripts/adjoint_check.py``). The Taylor remainder :math:`|C(D + h) - C(D) - h\,dC/dD|` must fall by 4 when the
step is halved.

* **Small cases** (``tests/solver/test_adjoint.py``: an Euler bump with conservative unknowns, a laminar
  and a turbulent plate with primitive unknowns, the last with the pressure switch, states converged to
  1e-12 of the initial residual). Steps: :math:`\alpha` 0.1 degrees (turbulent: 0.02), Mach number
  0.002 (0.0004), Reynolds number 4:

  .. list-table::
     :header-rows: 1

     * - Case
       - Derivative
       - Adjoint
       - Relative difference, :math:`h` / :math:`h/2`
       - Ratio of the remainders
     * - Euler, bump
       - :math:`C_L` / :math:`\alpha`
       - 0.0330074848
       - 2.8e-06 / 7.0e-07
       - 3.98
     * -
       - :math:`C_D` / :math:`\alpha`
       - 0.00117146823
       - 1.5e-05 / 3.7e-06
       - 4.00
     * -
       - :math:`C_M` / :math:`\alpha`
       - 0.00711371791
       - 5.3e-06 / 1.3e-06
       - 3.99
     * -
       - :math:`C_L` / :math:`M_\infty`
       - −0.0678633665
       - 2.5e-05 / 6.3e-06
       - 3.99
     * -
       - :math:`C_D` / :math:`M_\infty`
       - −0.00140936562
       - 3.0e-05 / 7.6e-06
       - 3.99
     * -
       - :math:`C_M` / :math:`M_\infty`
       - −0.00479328166
       - 1.7e-06 / 3.5e-07
       - 4.00
     * - laminar plate
       - :math:`C_L` / :math:`\alpha`
       - 0.0186458061
       - 1.7e-06 / 4.2e-07
       - 4.01
     * -
       - :math:`C_D` / :math:`\alpha`
       - 0.0014729537
       - 7.7e-06 / 1.9e-06
       - 4.00
     * -
       - :math:`C_M` / :math:`\alpha`
       - −0.00905457106
       - 4.1e-07 / 1.0e-07
       - 4.01
     * -
       - :math:`C_L` / :math:`M_\infty`
       - −0.150141996
       - 3.5e-05 / 8.8e-06
       - 3.98
     * -
       - :math:`C_D` / :math:`M_\infty`
       - −0.0240677845
       - 2.8e-05 / 7.0e-06
       - 3.99
     * -
       - :math:`C_M` / :math:`M_\infty`
       - 0.0740619219
       - 3.5e-05 / 8.6e-06
       - 3.98
     * -
       - :math:`C_L` / :math:`Re`
       - −2.52171191e-05
       - 2.0e-05 / 5.0e-06
       - 3.98
     * -
       - :math:`C_D` / :math:`Re`
       - −3.42512056e-05
       - 4.5e-05 / 1.1e-05
       - 3.99
     * -
       - :math:`C_M` / :math:`Re`
       - 1.87310434e-05
       - 2.3e-05 / 5.6e-06
       - 3.99
     * - turbulent plate
       - :math:`C_L` / :math:`\alpha`
       - 0.0720779877
       - 4.3e-08 / 1.1e-08
       - 4.02
     * -
       - :math:`C_D` / :math:`\alpha`
       - 0.00245396539
       - 1.7e-06 / 4.3e-07
       - 4.00
     * -
       - :math:`C_M` / :math:`\alpha`
       - −0.0671871993
       - 1.2e-07 / 3.1e-08
       - 4.05
     * -
       - :math:`C_L` / :math:`M_\infty`
       - −0.217058326
       - 1.7e-06 / 4.1e-07
       - 4.01
     * -
       - :math:`C_D` / :math:`M_\infty`
       - −0.00423388028
       - 1.7e-06 / 4.6e-07
       - 4.01
     * -
       - :math:`C_M` / :math:`M_\infty`
       - 0.224377883
       - 1.6e-06 / 4.0e-07
       - 4.00

  The difference also falls by 4, as it is the error of the finite differences. The same file checks the
  sideslip angle, three partitions against one device, the adjoint with the reconstructed viscous flux, the
  estimate :math:`-\lambda^T R` against the actual change of the coefficients (0.5 %), and the
  wall values of the fields.

* **ONERA M6 wing, turbulent** (46,417 nodes, ``cases/onera_m6/turb_hexa.toml``), the exit gate of M12. All
  states were converged below 1e-10 of the initial residual with Newton steps:

  .. list-table::
     :header-rows: 1

     * - Derivative
       - Step :math:`h`
       - Adjoint
       - Converged runs, :math:`h/2`
       - Relative difference, :math:`h` / :math:`h/2`
       - Ratio of the remainders
     * - :math:`C_L` / :math:`\alpha` (degrees)
       - 0.002
       - 0.0923427426
       - 0.0923427551
       - 4.5e-07 / 1.4e-07
       - 4.15
     * - :math:`C_D` / :math:`\alpha` (degrees)
       - 0.002
       - 0.00768559691
       - 0.00768559797
       - 5.0e-07 / 1.4e-07
       - 4.01
     * - :math:`C_M` / :math:`\alpha` (degrees)
       - 0.002
       - −0.0326855327
       - −0.0326855417
       - 9.3e-07 / 2.8e-07
       - 4.05
     * - :math:`C_L` / :math:`M_\infty`
       - 1e-4
       - 0.710020951
       - 0.710017712
       - 1.5e-05 / 4.6e-06
       - 4.00
     * - :math:`C_D` / :math:`M_\infty`
       - 1e-4
       - 0.154985173
       - 0.154984682
       - 9.5e-06 / 3.2e-06
       - 4.00
     * - :math:`C_M` / :math:`M_\infty`
       - 1e-4
       - −0.564106116
       - −0.564102917
       - 1.7e-05 / 5.7e-06
       - 4.00

  The adjoints of lift, drag and moment took 402, 381 and 424 Krylov vectors to 1e-8 (ILU(1), one partition,
  about 3 minutes each on one CPU core). With :math:`\pm 0.02` degrees the finite differences are off by 5e-4
  to 1e-3 (:ref:`sec-results-linearized`): the range in which the coefficients are smooth is small on this
  transonic case.

  On an L40S GPU (user run, 2026-12-26) the gradients equal those of the CPU in all nine printed digits, and the adjoint of lift takes the same
  402 vectors, in 43 s. With the Mach steps of the table the converged runs give the same differences as on the CPU, at most 5.7e-6 at the smaller step, and the check passes. With
  steps of 4e-4 and 2e-4 the remainders still fall by 4, but the central differences are off by 1.1e-5 to 2.1e-5, just above the limit of 1e-5 of the script.

* **RAE 2822 airfoil, turbulent** (27,874 nodes, ``cases/rae2822``, undeformed), all flows converged to round-off. Steps of 1e-3 and 3e-4 degrees
  and of 5e-6 and 2e-6 in the Mach number:

  .. list-table::
     :header-rows: 1

     * - Derivative
       - Adjoint
       - Relative difference, larger / smaller step
     * - :math:`C_L` / :math:`\alpha` (degrees)
       - 0.191658259
       - 1.5e-06 / 1.3e-07
     * - :math:`C_D` / :math:`\alpha` (degrees)
       - 0.00691231875
       - 2.9e-06 / 2.6e-07
     * - :math:`C_M` / :math:`\alpha` (degrees)
       - −0.00258291545
       - 3.1e-05 / 2.8e-06
     * - :math:`C_L` / :math:`M_\infty`
       - 1.27586821
       - 2.1e-05 / 3.3e-06
     * - :math:`C_D` / :math:`M_\infty`
       - 0.348499282
       - 3.1e-06 / 5.0e-07
     * - :math:`C_M` / :math:`M_\infty`
       - −0.692033026
       - 8.2e-06 / 1.3e-06

  Larger Mach steps do not work on this airfoil: the differences are 5e-5 to 3.3e-3 with steps between 1e-4 and 2e-5 and do not fall steadily, because
  switches change branch within the step (see the limits in :doc:`/theory_manual/adjoint`). From 1e-5 downwards they fall with the square of the step.

* **DPW-8 W1, Level 1, turbulent** (150,292 nodes, ``cases/DPW8-W1``, user run, 2026-12-26). The check **did not pass** and has to be
  repeated:

  .. list-table::
     :header-rows: 1

     * - Derivative
       - Steps
       - Adjoint
       - Relative difference, larger / smaller step
     * - :math:`C_L` / :math:`\alpha` (degrees)
       - 0.002, 0.001
       - 0.128368496
       - 7.2e-05 / 1.5e-05
     * - :math:`C_D` / :math:`\alpha` (degrees)
       - 0.002, 0.001
       - 0.00730118471
       - 5.6e-05 / 1.4e-05
     * - :math:`C_M` / :math:`\alpha` (degrees)
       - 0.002, 0.001
       - 0.00190500977
       - 1.5e-03 / 2.7e-04
     * - :math:`C_L` / :math:`M_\infty`
       - 1e-4, 5e-5
       - 0.982429887
       - 5.0e-03 / 1.6e-03
     * - :math:`C_D` / :math:`M_\infty`
       - 1e-4, 5e-5
       - 0.106497722
       - 1.6e-03 / 5.5e-04
     * - :math:`C_M` / :math:`M_\infty`
       - 1e-4, 5e-5
       - −0.19346173
       - 9.5e-03 / 3.1e-03

  The differences fall with the step, by 3 to 5.5 when it is halved, so most of them is the error of the finite differences, and the steps are too large for
  the limit of 1e-5. The script also reported the flows as not converged. Their residuals had stopped falling at 5e-9. This fits two faults that RAE 2822 showed at
  the same time and that are corrected since: the script measured the turbulence equation without ``turbulence_scale``, a factor of 1000 more strictly than the
  flow solver, and it did not recognize round-off.

.. _sec-results-shape:

Results: mesh derivatives, shape gradients and mesh motion (M13)
----------------------------------------------------------------

* **Derivatives of the residual in the node positions** (``tests/discretization/test_mesh_derivatives.py``, a 33-node mixed mesh
  with random displacements, one equation at a time). Reference: differences of discretizations built again on moved meshes,
  with a new search of the closest wall points. For 13 combinations of equations, stabilization, shock capturing and
  turbulence options the transposed product agrees to 1e-8 and the forward product to 1e-7, which is the error of the
  reference (it falls with the first power of the step, as the wall bends). The two products agree with each other to
  3e-12. Holding only the wall distance, only the cell widths or only the open-boundary gradients fixed changes
  the result by 130 %, 0.7 % and 9 %.
* **Shape gradients on small cases** (``tests/solver/test_adjoint.py``): a bulge of the wall for the Euler bump, the laminar and
  the turbulent plate, and twist for the laminar one, against converged runs on moved meshes. Largest relative difference at
  the smaller step 2.3e-5, 1.7e-5 and 3.2e-6; the Taylor remainder falls by 4 when the step is halved.
* **ONERA M6 wing, turbulent** (46,417 nodes, 1,453 on the wing). Twist: linear along the span. Bump: a Gaussian
  bulge on the upper side with a radius of half a chord. The mesh follows the wall, the wall distance is computed again, and
  all states are converged below 1e-10 of the initial residual:

  .. list-table::
     :header-rows: 1

     * - Derivative
       - Step :math:`h`
       - Adjoint
       - Converged runs, :math:`h/2`
       - Relative difference, :math:`h` / :math:`h/2`
       - Ratio of the remainders
     * - :math:`C_L` / twist (degrees)
       - 0.002
       - 0.0379672256
       - 0.0379672124
       - 8.6e-07 / 3.5e-07
       - 4.30
     * - :math:`C_D` / twist (degrees)
       - 0.002
       - 0.00355873053
       - 0.00355872954
       - 6.8e-07 / 2.8e-07
       - 4.01
     * - :math:`C_M` / twist (degrees)
       - 0.002
       - −0.0166640079
       - −0.0166639977
       - 1.5e-06 / 6.1e-07
       - 4.04
     * - :math:`C_L` / bump (chords)
       - 4e-6
       - 2.924166
       - 2.92416591
       - 1.2e-07 / 3.1e-08
       - 4.01
     * - :math:`C_D` / bump (chords)
       - 4e-6
       - 0.306026647
       - 0.30602664
       - 8.6e-08 / 2.3e-08
       - 3.99
     * - :math:`C_M` / bump (chords)
       - 4e-6
       - −2.28716099
       - −2.28716092
       - 1.1e-07 / 2.9e-08
       - 4.01

  All twist and bump gradients of the three coefficients take one sweep each, 30 s in total. A first run with bumps of
  :math:`\pm 10^{-5}` chords had one shape whose residual stalled at 4e-6 of the initial one, on the
  :ref:`jump of the SA model without ft2 <sec-sa-slope-jump>`; the smaller steps of the table do not meet it.

  On an L40S GPU (user run, 2026-12-26) the six gradients equal those of the CPU in all printed digits. With the steps of the table the check passes, and the converged runs differ
  from the gradients as on the CPU, by at most 6.1e-7 at the smaller step. A bump of -1e-5 chords stalled as it had on the CPU.
* **Mesh motion on the ONERA M6 grid** (first cells 8e-6 high): no inverted cells in any case, and the distance of the
  first nodes from the wall changes by

  .. list-table::
     :header-rows: 1

     * - Motion of the wing
       - Smallest / largest ratio
     * - twist 5 degrees at the tip
       - 0.998 / 1.006
     * - twist 15 degrees at the tip
       - 0.991 / 1.042
     * - bending, tip up by 10 % of the span
       - 0.994 / 1.019
     * - bending, tip up by 25 % of the span
       - 0.995 / 1.111
     * - thickness +30 %
       - 0.995 / 1.074

  One motion takes 0.8 s and its transpose 1.9 s on one CPU core.

DPW-8 W1 and GPUs are still to be measured.

.. _sec-results-design:

Results: shape design (M14)
---------------------------

* **Optimizer** (``tests/design/test_sqp.py``): the known solutions of Hock-Schittkowski problems 35 and 71, of the
  Rosenbrock function and of a curved equality constraint (Maratos effect) in 10, 13, 40 and 14 evaluations. Random quadratic
  problems satisfy the optimality conditions to 2e-13. IPOPT (cyipopt 1.8.0) gives the same solution through the same interface.
* **Geometry** (``tests/design/test_ffd_geometry.py``): the volume of a lens-shaped body from its walls equals the sum of its cells to 1e-12
  before and after a deformation, and the embedded thickness points follow the walls.
* **Total gradients** (``tests/design/test_design.py``): an Euler and a laminar airfoil at a deformed shape against converged flows of nearby
  designs.

**NACA 0012, inviscid**, :math:`M = 0.8`, :math:`\alpha = 1.25^\circ` (``cases/naca0012``: 10,466 nodes, 16 control points and the angle of attack;
lift constant, volume not smaller).

Gradients at an optimized design with displacements up to 1.6 % of the chord (``scripts/design_check.py``, scaled variables, flows converged to 1e-10):

.. list-table::
   :header-rows: 1

   * - Derivative
     - Direction
     - Adjoint
     - Converged flows, :math:`h = 10^{-5}`
     - Relative difference
     - Ratio of the remainders
   * - :math:`C_D`
     - angle of attack
     - 0.0106928001
     - 0.0106927996
     - 4.5e-08
     - 4.00
   * - :math:`C_L`
     - angle of attack
     - 0.89609287
     - 0.89609289
     - 2.2e-08
     - 4.03
   * - :math:`C_D`
     - control point 4, upper side
     - 5.86350101e-4
     - 5.86351489e-4
     - 2.4e-06
     - 4.01
   * - :math:`C_L`
     - control point 4, upper side
     - 0.0584713416
     - 0.0584714569
     - 2.0e-06
     - 4.01
   * - :math:`C_D`
     - random, all variables
     - 1.03308381e-3
     - 1.03310437e-3
     - 2.0e-05
     - 3.99
   * - :math:`C_L`
     - random, all variables
     - 0.324300414
     - 0.324302792
     - 7.3e-06
     - 3.98

With larger steps the central differences disagree, for :math:`h = 2\times10^{-5}` by up to 4e-3 and for :math:`4\times10^{-4}` by up to 7 %, because cells
switch the branch of the piecewise smooth residual. The largest jump at :math:`h = -10^{-4}` is in a cell below the airfoil at 43 % of the
chord. For the angle of attack and the control point the side without a switch follows the adjoint slope up to
:math:`4\times10^{-4}`: the remainder falls by 4 per halved step.

The optimization converges after 24 flow and 40 adjoint solutions, 21 minutes on one CPU core:

.. list-table::
   :header-rows: 1

   * -
     - :math:`C_D`
     - :math:`C_L`
     - :math:`C_M`
     - :math:`\alpha`
     - Volume
   * - start
     - 0.022708
     - 0.328316
     - −0.03464
     - 1.250°
     - 1
   * - design
     - 0.002719
     - 0.328318
     - −0.10711
     - −0.232°
     - 1.0000

.. image:: figures/naca0012_design_light.png
   :class: only-light
   :alt: Pressure coefficient and section of the NACA 0012 before and after the optimization; the strong shock at 62 % of the
         upper side disappears and the lift moves to the rear.

.. image:: figures/naca0012_design_dark.png
   :class: only-dark
   :alt: Pressure coefficient and section of the NACA 0012 before and after the optimization; the strong shock at 62 % of the
         upper side disappears and the lift moves to the rear.

IPOPT, stopped after 18 designs before it had converged, was in the same region: 26.9 counts at :math:`C_L = 0.3290` and 27.3 counts at 0.3284. The valley
is flat along some combinations of the variables, and both optimizers slow down there.

Drag falls by 88 %. The strong shock on the upper side is gone, and the lift has moved to the rear, which triples the pitching moment, as
nothing constrains it here. Part of the remaining 27 counts is discretization error of this grid.
Produced by ``rans-warp design cases/naca0012/case.toml`` and
``python scripts/plot_airfoil_design.py cases/naca0012/output naca0012``.

**ONERA M6, turbulent**, :math:`M = 0.8395` (46,417 nodes; 48 control points, 3 twist angles and the angle of attack). Gradients at a
random deformed wing (up to 5 % of the limits of the variables: 0.05 % of the chord and 0.15 degrees), along a
random direction in all 52 variables, flows converged to 1e-10:

.. list-table::
   :header-rows: 1

   * - Derivative
     - Adjoint
     - Converged flows, :math:`h = 10^{-4}`
     - Relative difference, :math:`2h` / :math:`h`
     - Ratio of the remainders
   * - :math:`C_D`
     - 0.0175559303
     - 0.0175559302
     - 1.2e-08 / 4.4e-09
     - 4.00
   * - :math:`C_L`
     - 0.206791051
     - 0.206791052
     - 1.7e-08 / 4.5e-09
     - 4.02

A flow of a design takes 4 to 6 Newton steps of about 160 Krylov vectors, two to three minutes per step on one CPU core.

The optimization of ``cases/onera_m6/turb_hexa.toml`` (drag at constant lift, volume not smaller, thickness at least 95 % at twelve points) was run on an L40S GPU (user run,
2026-12-26). It converged after 17 flow and 34 adjoint solutions in 48 minutes:

.. list-table::
   :header-rows: 1

   * -
     - :math:`C_D`
     - :math:`C_L`
     - :math:`C_M`
     - :math:`\alpha`
     - Volume
     - Thickness ratios
   * - start
     - 0.0182939
     - 0.271668
     - −0.0905684
     - 3.060°
     - 1
     - 1
   * - design
     - 0.0149015
     - 0.271666
     - −0.117284
     - 2.487°
     - 1
     - 0.962 to 1.033

Drag falls by 34 counts (18.5 %). The volume stays at its limit, no thickness limit is active: the wing gets thinner inboard, most at mid-chord, and thicker near the tip. The pitching
moment, which nothing constrains here, becomes 30 % more negative, so part of the gain would be lost in trim.

The gradients at this design agree with converged flows along two random directions in all 52 variables:

.. list-table::
   :header-rows: 1

   * - Derivative
     - Direction
     - Adjoint
     - Converged flows, :math:`h = 5\times10^{-6}`
     - Relative difference, :math:`2h` / :math:`h`
     - Ratio of the remainders
   * - :math:`C_D`
     - 1
     - 0.00618862657
     - 0.00618862658
     - 1.9e-09 / 1.1e-09
     - 3.99
   * - :math:`C_L`
     - 1
     - 0.123182488
     - 0.123182488
     - 4.5e-09 / 1.4e-09
     - 4.40
   * - :math:`C_D`
     - 2
     - 0.0100163836
     - 0.0100163837
     - 8.6e-09 / 9.3e-09
     - 4.00
   * - :math:`C_L`
     - 2
     - 0.204314987
     - 0.204314988
     - 2.7e-09 / 6.6e-09
     - 3.83

The optimizer stopped because its quadratic model promised less than 1e-4 of the first drag (0.02 counts) for the next step. The two steps before had gained 0.12 and 0.19 counts, and the
optimality measure was 1.5e-2, so a small further reduction is possible. Such a stop can be checked with ``--start``, which continues from the design with a new model. For the
NACA 0012 above, which stopped in the same way at an optimality of 0.14, three trial designs were then rejected and the fourth gained 0.02 counts.

**RAE 2822, turbulent**, :math:`M = 0.729`, :math:`\alpha = 2.31^\circ`, :math:`Re = 6.5\times10^6` (``cases/rae2822``; 16 control points and the angle of attack;
lift constant, pitching moment not more negative, volume not smaller, thickness at five stations at least 90 %). On one CPU core the optimization was stopped
by its time limit before it had converged. On an L40S GPU (user run, 2026-12-26) it converged after 24 flow and 60 adjoint solutions in 18 minutes:

.. list-table::
   :header-rows: 1

   * -
     - :math:`C_D`
     - Pressure part
     - Viscous part
     - :math:`C_L`
     - :math:`C_M`
     - :math:`\alpha`
     - Smallest thickness ratio
   * - start
     - 0.013571
     - 0.007900
     - 0.005670
     - 0.756230
     - −0.09933
     - 2.310°
     - 1
   * - CPU, not converged
     - 0.010273
     - 0.004525
     - 0.005748
     - 0.756191
     - −0.09934
     - 2.262°
     - 0.985
   * - GPU, converged
     - 0.010193
     -
     -
     - 0.756203
     - −0.09748
     - 2.268°
     - 0.988

Drag falls by 33.8 counts (24.9 %). The volume stays at its limit, the limits of the moment and of the thickness are not active. The last four steps gained 0.09, 0.07, 0.04 and 0.02 counts,
and the optimality measure fell to 2.8e-2. A flow took 13 to 16 s in these steps, the three adjoints 13 s.

The figure and the rest of this paragraph are about the CPU design, which is 0.8 counts from the converged one.

.. image:: figures/rae2822_design_light.png
   :class: only-light
   :alt: Pressure coefficient and section of the RAE 2822 before and after the optimization; the shock at 53 % of the
         upper side gives way to a gradual recompression.

.. image:: figures/rae2822_design_dark.png
   :class: only-dark
   :alt: Pressure coefficient and section of the RAE 2822 before and after the optimization; the shock at 53 % of the
         upper side gives way to a gradual recompression.

Drag falls by 24 %, all of it pressure drag: the shock on the upper side gives way to a gradual recompression. A second run from the undeformed flow to
this shape gives the same coefficients to 1e-10. The constraints are met to 6e-5. The optimality measure was still 0.14. The cost is in the flows: a small change of the shape can move the shock by several cells, Newton's method then goes through intermediate designs or
falls back to pseudo-time stepping, and one flow takes between 3 and 46 minutes on one CPU core.

The gradients at the CPU design agree with converged flows (``scripts/design_check.py``, two random directions in all 17 scaled variables, steps of 1e-5 and 5e-6,
flows converged to round-off):

.. list-table::
   :header-rows: 1

   * - Derivative
     - Direction
     - Adjoint
     - Converged flows, smaller step
     - Relative difference, larger / smaller step
   * - :math:`C_D`
     - 1
     - −0.000937967193
     - −0.000937966715
     - 5.8e-07 / 5.1e-07
   * - :math:`C_L`
     - 1
     - −0.0940917962
     - −0.0940918193
     - 3.3e-08 / 2.4e-07
   * - :math:`C_M`
     - 1
     - 0.0268020999
     - 0.0268021002
     - 7.0e-08 / 1.3e-08
   * - :math:`C_D`
     - 2
     - −9.60221166e-05
     - −9.6022312e-05
     - 5.0e-06 / 2.0e-06
   * - :math:`C_L`
     - 2
     - −0.00340892954
     - −0.00340890531
     - 2.7e-06 / 7.1e-06
   * - :math:`C_M`
     - 2
     - −0.0214436871
     - −0.0214436898
     - 3.1e-09 / 1.3e-07

These differences are round-off of the coefficients. With flows converged to only 1e-9 of the first residual the check failed: the drag derivative in the second direction was
off by 0.65 % at every step size, although the adjoint was the same.

.. _sec-results-lfd:

Results: linearized frequency domain (M15)
------------------------------------------

**The residual on moving meshes** (``tests/discretization/test_unsteady.py``; Euler, Navier-Stokes and RANS, all cell types):

* A uniform flow has zero residual for random node velocities, and stays uniform over BDF2 steps through a mesh that turns and deforms (1e-12).
* For an observer moving at constant velocity the residual is that of the steady flow, transformed, to round-off.
* The mass matrix equals finite differences of the residual, and partitioned products equal serial ones.
* A density wave in a uniform flow, an exact unsteady solution, on a mesh of mixed cells with a non-uniform velocity: the residual falls by 3.7 when
  the mesh size is halved. Without the terms of the mesh velocity, or without the time derivative, it is about 100 times larger.

**Linear solves** (``tests/solver/test_lfd.py``): equal to a dense solution to 1e-8 for real, imaginary and complex :math:`s`.

**The gate** (``scripts/lfd_check.py``). At zero frequency, pitch of the whole mesh against the slope in the angle of attack, which does not use the mesh derivatives:

.. list-table::
   :header-rows: 1

   * - Case
     - :math:`C_L`
     - :math:`C_D`
     - :math:`C_M`
   * - bump, Euler; plates, laminar and turbulent (small tests)
     - ≤ 6e-11
     - ≤ 7e-11
     - ≤ 6e-11
   * - NACA 0012, Euler, :math:`M = 0.8`
     - 5.9e-07
     - 4.9e-07
     - 1.1e-06
   * - ONERA M6, turbulent
     - 4.6e-09
     - 1.9e-08
     - 5.4e-09

The small tests against BDF2 over three periods (10 steps each, :math:`k = 0.3`, pitch and plunge, amplitude 1e-4) agree in amplitude and
phase to 1e-7 or better.

**NACA 0012, Euler**, :math:`M = 0.8`, :math:`\alpha = 1.25^\circ`, :math:`k = 0.1` (10,466 nodes, shocks on both sides). Magnitude, and phase in degrees ahead of the
motion, per radian of pitch about the quarter chord and per chord of plunge:

.. list-table::
   :header-rows: 1

   * - Mode
     - Coefficient
     - LFD
     - LFD with the factor of BDF2, 12 steps per period
     - Largest difference in 12 BDF2 steps from the predicted states
     - Difference after 9 periods from the steady flow
   * - pitch
     - :math:`C_L`
     - 7.68402, −33.150
     - 7.26620, −32.268
     - 2.6e-04
     - 1.3e-04
   * - pitch
     - :math:`C_D`
     - 0.686962, −27.432
     - 0.661087, −26.859
     - 1.6e-04
     - 9.3e-05
   * - pitch
     - :math:`C_M`
     - 0.961660, 134.376
     - 0.879002, 135.657
     - 8.5e-04
     - 2.0e-04
   * - plunge
     - :math:`C_L`
     - 1.54367, −128.004
     - 1.57745, −129.382
     - 5.8e-05
     -
   * - plunge
     - :math:`C_D`
     - 0.0848483, −141.053
     - 0.0860855, −143.407
     - 5.8e-05
     -
   * - plunge
     - :math:`C_M`
     - 0.209461, 37.631
     - 0.209508, 35.930
     - 1.7e-04
     -

* Differences are relative to the magnitude; the amplitude was 1e-5. The first check starts the integration from the states that LFD predicts, the
  second from the steady flow, without any use of the LFD solution. There the harmonic still changed by 2e-4 to 5e-4 over the last period, more than
  its difference from LFD. After three periods (24 steps each) the transient still left 2e-3 to 1.4e-2.
* The LFD columns differ by up to 9 %: the temporal error of BDF2 with 12 steps per period.
* The nine periods took 11 minutes, one LFD solution 25 seconds on the same CPU core.
* At zero frequency the lift slope is 15.9, twice the magnitude at :math:`k = 0.1`: transonic loads depend strongly on the frequency.

**ONERA M6, turbulent**, :math:`M = 0.8395`, :math:`\alpha = 3.06^\circ`, :math:`k = 0.1` (46,417 nodes, one partition). Pitch about the moment center, three BDF2 steps
of a twelfth of a period from the predicted states, amplitude 1e-5. No integration from the steady flow was made here, because full periods
take hours on a CPU:

.. list-table::
   :header-rows: 1

   * - Mode
     - Coefficient
     - LFD
     - LFD with the factor of BDF2
     - Largest difference in 3 BDF2 steps
   * - pitch
     - :math:`C_L`
     - 5.10813, −1.916
     - 5.05819, −1.928
     - 3.4e-05
   * - pitch
     - :math:`C_D`
     - 0.471412, 7.012
     - 0.476371, 6.983
     - 9.3e-05
   * - pitch
     - :math:`C_M`
     - 1.89454, −172.581
     - 1.89869, −172.202
     - 5.2e-05
   * - plunge
     - :math:`C_L`
     - 1.01855, −100.694
     - 1.08443, −103.174
     - 7.0e-07
   * - plunge
     - :math:`C_D`
     - 0.0400699, −85.771
     - 0.0438976, −88.433
     - 9.3e-06
   * - plunge
     - :math:`C_M`
     - 0.373607, 84.818
     - 0.400973, 82.493
     - 2.5e-06

The complex solves at :math:`i\omega` take 394 (pitch) and 352 (plunge) Krylov vectors, 7.5 and 9 minutes on one CPU core; the real one at zero
frequency 448 vectors and 7 minutes.

On an L40S GPU (user run, 2026-12-26) pitch gives the same numbers in all printed digits, here and at zero frequency, with the same Krylov vectors: 93 s at :math:`i\omega`, 49 s at zero
frequency. The check was run there over six BDF2 steps, half a period, and the largest differences are those of the table. A time step took 31 s (three iterations on average, one
factorization for all steps), so nine periods from the steady flow should take one to one and a half hours; they are still to be run.

A run over the whole period stopped at step 12, whose residual stalled at 3.3e-10, 2.5e-5 of its first value. The loads of all twelve steps still follow LFD to 1.5e-4 of their
amplitude, as far as the eight printed digits tell. The case has no :math:`f_{t2}` term, and the :ref:`jump of the SA model without ft2 <sec-sa-slope-jump>` is the cause:

* At an amplitude of 1e-5 radians :math:`\tilde\nu` passes zero at the centers of two cells. In one of them, 4 cm behind the trailing edge at 70 % of the span, it does so at a phase of 358 degrees, and the residual
  jumps by 3.27e-10 there. Step 12 ends at 360 degrees. On the CPU it stalls at the same height, with the whole residual at the eight nodes of that cell.
* The other cell jumps by 3.2e-9, 2.5e-4 of the first residual of a step.
* Below an amplitude of 2.7e-6 no cell changes sign.

With an amplitude of 1e-6 all twelve steps converge in two or three iterations (CPU; two runs of six steps, each from the predicted states), and the loads differ from LFD by at most
8.5e-6 of their amplitude, about ten times less than with 1e-5: what is left is the nonlinearity of the flow. ``scripts/lfd_check.py`` now also accepts stalled
time steps and reports them (:ref:`sec-bdf2-reference`).

**Comparison with thin-airfoil theory.** Lift of NACA profiles in inviscid flow at :math:`M = 0.2`, divided by the steady slope, against the incompressible solution of
:cite:t:`theodorsen1935` for a flat plate (pitch about the quarter chord):

.. list-table::
   :header-rows: 1

   * - :math:`k`
     - Theory
     - NACA 0012
     - 4 % thick
   * - 0.1
     - 0.848, −2.6°
     - 0.809, −6.1°
     - 0.826, −4.1°
   * - 0.3
     - 0.717, 13.7°
     - 0.655, 8.3°
     - 0.696, 11.3°
   * - 0.8
     - 0.875, 56.2°
     - 0.755, 51.0°
     - 0.839, 53.1°

The profile of 4 % is the same mesh with its thickness reduced to a third. It is within 5 % and 3 degrees of the theory, about half
the difference of the 12 % profile. Compressibility, which the theory leaves out, and the grid are part of the rest; they were not separated.

**Preconditioner.** Krylov vectors to 1e-8 for pitch of the NACA 0012 at :math:`M = 0.8`, ILU(1) of :math:`J+\theta\omega M`:

.. list-table::
   :header-rows: 1

   * - :math:`k`
     - :math:`\theta = 0`
     - 0.25
     - 0.5
     - 1
   * - 0.1
     - 102
     - 104
     - 108
     - 124
   * - 0.8
     - 771
     - 241
     - 159
     - 135

**Memory.** The matrices and the stored Krylov vectors take most of it: two matrices, the factors (:ref:`sec-staged`), and two nodal arrays per vector (:ref:`sec-one-basis`). The first three columns are for pitch
of the turbulent ONERA M6 at :math:`k = 0.05` to 1e-5, on four partitions (CPU). The last one is computed for the grid of the Benchmark Supercritical Wing (2,968,550 nodes, 57.7 million blocks,
16.8 GB per matrix; ILU(1) has 2.23 times the entries of the matrix, from a sample of 4,000 rows), without the discretization and the overlap of the partitions, which add an estimated 10 %:

.. list-table::
   :header-rows: 1

   * - ILU fill
     - Vectors kept (``linear_restart``)
     - Krylov vectors
     - Matrices and vectors on the Benchmark Supercritical Wing
   * - 1
     - 200
     - 522
     - 128 GB
   * - 1
     - 80
     - 608
     - 94 GB
   * - 1
     - 60
     - 680
     - 88 GB
   * - 0
     - 80
     - 1072
     - 73 GB

The derivatives of lift, drag and moment agree between the four runs to 2e-5 of their magnitude. With ``ilu_precision = "single"`` in ``[lfd]``
(:ref:`sec-single-factors`) the memory falls by another 19 GB with ILU(1) and 8 GB with ILU(0).

.. _sec-results-aeroelastic:

Results: aeroelasticity (M16)
-----------------------------

**Parts with known solutions** (``tests/aeroelastic``):

* Typical section with the aerodynamics of :cite:t:`theodorsen1935` (R. T. Jones' approximation of the lag function), three ratios of the natural
  frequencies: flutter speed, frequency and density agree with a separate V-g solution to 4e-5 or better, for fixed density and for fixed velocity.
* Forces that do not depend on the frequency: every root equals that of the polynomial eigenvalue problem to 1e-9. Divergence is found at its exact dynamic pressure.
* Splines: virtual work, total force and total moment are conserved to round-off, and rigid motions are reproduced, for tilted planes too.
* Generalized forces: plunge and pitch rows equal the lift, drag and moment of ``rans-warp lfd`` for Euler, laminar and RANS flow at :math:`s=0` and
  :math:`0.7i`. At :math:`k=0` the matrix equals differences of converged flows on displaced meshes to 2e-6.
* The same result from rigid motions and from motions at points, in different units, and on two partitions.

**AGARD wing 445.6** (``scripts/agard_445_6.py``, ``cases/agard445``). Weakened model 3 in air :cite:p:`yates1987`: swept, tapered, 4 % thick, zero incidence,
five modes with the measured frequencies, no structural damping, inviscid flow. The density is that of each test point. Speed index
:math:`V/(b_s\omega_\alpha\sqrt\mu)` of the flutter point in the first bending mode, the mode of the test, and its frequency over that of the first
torsion mode. The coarse grid has 14,872 nodes, the default one 54,429:

.. list-table::
   :header-rows: 1

   * - :math:`M`
     - Speed index, test
     - Coarse grid
     - Default grid
     - Frequency ratio, test
     - Coarse grid
   * - 0.499
     - 0.4459
     - 0.4455 (−0.1 %)
     - 0.4468 (+0.2 %)
     - 0.535
     - 0.581
   * - 0.678
     - 0.4174
     - 0.4225 (+1.2 %)
     - 0.4225 (+1.2 %)
     - 0.472
     - 0.524
   * - 0.901
     - 0.3700
     - 0.3461 (−6.5 %)
     - 0.3432 (−7.2 %)
     - 0.423
     - 0.405
   * - 0.954
     - 0.3059
     - 0.2966 (−3.0 %)
     - 0.2705 (−11.6 %)
     - 0.381
     - 0.357
   * - 0.957
     - 0.3095
     - 0.2927 (−5.4 %)
     - 0.2626 (−15.2 %)
     - 0.367
     - 0.353
   * - 0.960
     - 0.3076
     - 0.2875 (−6.5 %)
     - 0.2542 (−17.4 %)
     - 0.365
     - 0.349
   * - 1.072
     - 0.3201
     - 0.4765 (+49 %)
     - 0.4645 (+45 %)
     - 0.362
     - 0.550
   * - 1.141
     - 0.4031
     - 0.7256 (+80 %)
     - 0.6737 (+67 %)
     - 0.459
     - 0.838

Up to :math:`M = 0.901` the grids differ by less than 1 %, and the results are within 7.2 % of the test. In the transonic dip the result depends on the
grid: at :math:`M = 0.954`, 0.957 and 0.960 the finer one lowers the speed index by 9 %, 10 % and 12 %, away from the test, so the smaller differences on the
coarse grid are not evidence of accuracy, and the values on the default grid are not shown to be converged either. At supersonic speed the results do not
agree with the test:

* First bending flutters at a much higher speed than in the test.
* The second bending mode loses its damping first, at a speed index of 0.350 (:math:`M = 1.072`; 0.407 on the default grid) and 0.367 (1.141; 0.347 on the
  default grid), with a frequency ratio of 1.39 to 1.42. Where these speeds are close to the test it is by coincidence: it is another mode at more than three times
  the frequency. At :math:`M = 1.072` structural damping of 0.5 % of the critical one moves this point above first bending on the coarse grid, 0.2 % on the default one;
  at 1.141 it takes between 1 and 2 % on the coarse grid, between 0.5 and 1 % on the default one.

:cite:t:`silva2014` also report an unstable third mode (second bending) in Euler solutions at supersonic speed, which viscous flow stabilizes. The RANS
trials below agree with that.

RANS trials (``--viscous``, SA-neg, fully turbulent, ``case_rans.toml``) on two grids with a boundary layer that are much coarser than the default one of 703,405 nodes, which
has not been run: 8,262 nodes with a wall spacing of 1e-3 chords, and 42,687 nodes with 1e-4 chords (default: 2.5e-5). Speed index:

.. list-table::
   :header-rows: 1

   * - :math:`M`
     - Test
     - 8,262 nodes
     - 42,687 nodes
   * - 0.960
     - 0.3076
     - 0.3501 (+13.8 %)
     - 0.3264 (+6.1 %)
   * - 1.072
     - 0.3201
     - 0.3472 (+8.5 %)
     - 0.3393 (+6.0 %)
   * - 1.141
     - 0.4031
     - 0.4286 (+6.3 %)
     - 0.5196 (+28.9 %)

With four partitions on 8,262 nodes the speed indices differ by at most 1.3e-5. First bending is the only mode that flutters in these trials, without structural damping: second bending keeps its damping, unlike in the inviscid flows. The speed
indices are not grid-converged (at :math:`M = 1.141` the finer grid moves away from the test), so they say nothing yet about accuracy. The trials set
three choices of the case file:

* ILU(1). With ILU(0) at :math:`M = 0.96` on 42,687 nodes, the linear solves stopped at relative residuals of 0.1 to 0.9 after 100 Krylov vectors, and most matrix-free solves failed.
* Matrix-free products from the first step. With the assembled Jacobian at the start, the flow at :math:`M = 1.072` on 8,262 nodes took 207 steps, mostly with partial updates, instead of 37.
* A steady residual of 1e-6 of the initial one. With 1e-8 the speed index on 8,262 nodes changes by less than 1e-9, and on 42,687 nodes at :math:`M = 1.072` the matrix-free solves
  began to fail below 1e-5.

In inviscid flow on the coarse grid below :math:`M = 1`, structural damping of 1 % raises the speed index by at most 5.4 %, the calculated instead of the
measured frequencies by at most 0.4 %, and two or four modes instead of five change it by at most 1.7 %.

Two errors were found on the way. The supersonic steady flows stalled with SER and the assembled Jacobian (a cycle of growing
CFL number and halved steps at CFL 10) and converge in 25 steps with ``controller = "ahrabi"`` and matrix-free products from the start. With forces only up to twice the
reduced frequency of the test, second bending seemed unstable from zero speed, because the forces of the last computed frequency are used above it.

On the default grid the steady flows at :math:`M = 0.499` and 1.072 do not reach the tolerance of the case, 1e-8 of the initial residual. Newton's method stalls
between 1e-5 and 1e-6 with both controllers tried at 0.499, and the residual then grows again as the CFL number is cut. At 1.072, three nodes in the thin cells just behind the
trailing-edge corner of the tip hold half of the square of the residual. These two flows were therefore run with ``--rel-tol 2e-5``. At :math:`M = 0.499`
the forces about this flow and about one at 1.7e-6 agree to 1e-4 at :math:`k = 0` and 0.207, and the speed index to 5e-6; the same check was not made at 1.072.

**Benchmark Supercritical Wing** (``cases/bscw``, 2,968,550 nodes) :cite:p:`heeg2015`. A first run of the steady flow on GPUs (user run, 2026-12-27) did not reach the tolerance
of the case. In the steps seen, 167 to 174, the residual norm stays between 3.4e-6 and 3.6e-6, 1.8e-6 of the first one (1.9707), and the coefficients are constant to six digits: :math:`C_L` = 0.184306,
:math:`C_D` = 0.0138443, :math:`C_M` = −0.0410781. The CFL number goes up to 1.9e5. Every JFNK solve uses its 100 vectors and ends at a true linear residual between 0.6 and 23, so the
steps are taken with the assembled Jacobian. They reduce the pseudo-transient residual by a factor of 2 to 10 and leave the steady one unchanged. The JFNK solves of W1 Level 2 failed
in the same way with :ref:`the same finite-difference step <sec-results-jfnk-step>`, and ``jfnk_norm = "scaled"`` cured it there. The case file now has this setting and a largest CFL number of 1e4; the run with
both is to be done.

With strip theory in place of the flow solver, the structure and the
settings of the case give flutter at 154 lbf/ft² (incompressible) and 206 lbf/ft² (aspect ratio 4, Prandtl-Glauert), both at 4.17 Hz; the test
gave 168.8 lbf/ft² and 4.30 Hz. The test gas was R-12 with :math:`\gamma = 1.136`; the code has :math:`\gamma = 1.4`.

.. _sec-results-adaptation:

Results: adapted tetrahedral grids (M17)
----------------------------------------

``scripts/adaptation_check.py`` repeats solve, metric from the Mach number, remeshing with Tucanos 0.5.0 (commit 18a817f) and interpolation, with the
settings of :ref:`sec-adapted-grids`. All runs on the CPU device.

**Turbulent flat plate**, the case of the NASA Turbulence Modeling Resource :cite:p:`tmr` above, in a box 0.05 thick. The first grid has no
boundary-layer resolution at all. The skin friction is the mean over 0.80 < x < 1.14; the reference at :math:`x = 0.97` is about 0.00271. Residuals are relative to
the free stream on the same grid:

.. list-table::
   :header-rows: 1

   * - Nodes
     - Steps
     - Residual
     - :math:`y^+` of the first node
     - :math:`C_f`
     - :math:`C_D`
   * - 510
     - 27
     - 3.2e-10
     - 133
     - 0.005677
     - 0.006333
   * - 2,463
     - 26
     - 1.0e-10
     - 30
     - 0.004226
     - 0.004495
   * - 3,733
     - 24
     - 3.7e-11
     - 7.1
     - 0.002716
     - 0.002932
   * - 6,085
     - 19
     - 6.4e-10
     - 2.5
     - 0.002711
     - 0.002862
   * - 9,319
     - 20
     - 5.2e-10
     - 1.8
     - 0.002708
     - 0.002869

The skin friction reaches the reference on the grid of 6,085 nodes, within the rounding of the reference, and stays there on the last one. Most of the time goes to the assembly of the Jacobian on this device. The structured hexahedral grid above gives 0.002669 with 5978 nodes.

**Supersonic wedge**, 10 degrees at Mach 2.5, inviscid, with ``sc_method = "pressure"``. The exact pressure ratio is 1.8639:

.. list-table::
   :header-rows: 1

   * - Nodes
     - Steps
     - Residual
     - :math:`p_2/p_1`
     - Largest :math:`p/p_1`
   * - 650
     - 15
     - 9.9e-12
     - 1.8615
     - 2.093
   * - 2,795
     - 14
     - 9.3e-12
     - 1.8629
     - 2.107
   * - 4,904
     - 14
     - 3.1e-11
     - 1.8634
     - 2.191

The overshoot at the shock does not shrink with the cells.

**What the settings do.** Two harder grids of the plate, with 4,948 and 4,725 nodes, came from one prescribed metric (wall spacing :math:`2\times10^{-6}` growing
by a quarter of the wall distance, 0.02 to 0.14 along the plate) instead of the solution, one from Tucanos and one from refine:

* With ILU(0), GMRES(80) and at most 160 vectors, close to the settings of the structured plate, the residual still stood at 2e-3 to 7e-3 of the initial one after 130 steps (conservative unknowns on both grids,
  primitive ones on the Tucanos grid). With primitive unknowns the linear solves reached the vector limit near CFL 5000, the CFL number was cut, and the run did not get through the growth of the turbulent
  boundary layer.
* With ILU(1) and up to 400 vectors they converge from the free stream to 1e-9 in 67 (Tucanos) and 69 steps (refine). ILU(0) with 400 vectors also gets through the transient on the Tucanos grid, but was at 3e-5 when the
  run was stopped after 72 steps.
* At the converged state of the refine grid, without the time term, a smooth right-hand side takes 223, 119 and 69 vectors to 1e-6 with ILU(1), (2) and (3), 293 with ``ilub`` (but 12 times the time of ILU(1) on the CPU) and 259 with ILU(1) on four
  partitions. ILU(0) is not there after 800, and ``line_gs`` not after 400.
* Tetrahedra with angles close to 180 degrees are not the reason: a triangle grid of the same metric, extruded by one cell, converges with ILU(0).
* Converged does not mean accurate. On these two grids the leading edge is not resolved, the flow slows down far ahead of the plate, and the drag is 0.0044 and 0.0041 instead of 0.0029.

For the wedge the start matters. On the third grid of an earlier run (4,925 nodes), from the interpolated solution of the second, the first CFL number 10 gives convergence in 13 steps; with 100 the run stalls near 1e-4. From the free stream,
on another adapted grid with 3,074 nodes, the pressure switch with matrix-free products from the first step takes 52 steps, and YZ\ :math:`\beta` had not converged after 80.

.. _sec-results-adaptation-loop:

Results: the adaptation loop (M18)
----------------------------------

``rans-warp adapt`` (:ref:`sec-adapt`) on the two cases above, with Tucanos 0.5.0 (commit 18a817f) and refine (commit 1563f71). Every flow converged at the first attempt. CPU device.

**Wedge**, Tucanos. The drag of the ramp from the oblique-shock relation is 0.0078341:

.. list-table::
   :header-rows: 1

   * - Cells asked for
     - Cells
     - Nodes
     - Steps
     - :math:`C_D`
     - Error
   * - first mesh
     - 1,728
     - 650
     - 15
     - 0.007651
     - -2.3 %
   * - 10,200
     - 9,756
     - 2,916
     - 13
     - 0.007775
     - -0.75 %
   * - 20,400
     - 20,559
     - 4,976
     - 13
     - 0.007803
     - -0.40 %
   * - 40,800
     - 42,400
     - 9,043
     - 14
     - 0.007816
     - -0.23 %

refine gives 0.007768 (-0.85 %) with 5,344 cells after one adaptation.

**Turbulent plate** from the grid without a boundary layer, with both remeshers. They share no code:

.. list-table::
   :header-rows: 1

   * - Remesher
     - Cells asked for
     - Cells
     - Nodes
     - Steps
     - :math:`C_D`
   * -
     - first mesh
     - 1,344
     - 510
     - 27
     - 0.006333
   * - Tucanos
     - 10,200
     - 9,264
     - 2,465
     - 25
     - 0.004504
   * -
     - 15,300
     - 15,813
     - 3,769
     - 24
     - 0.002912
   * -
     - 23,800
     - 25,709
     - 6,059
     - 18
     - 0.002863
   * - refine
     - 6,000
     - 5,044
     - 1,462
     - 25
     - 0.004591
   * -
     - 9,000
     - 8,521
     - 2,219
     - 23
     - 0.002994
   * -
     - 14,000
     - 14,146
     - 3,602
     - 20
     - 0.002861

The last drags agree to 0.1 %, and with the 0.00286 to 0.00287 of the finer grids of the prototype. The first four sizes of Tucanos above are those of the prototype, but the
second grid differs from its by 2 nodes and 0.2 % in drag: round-off in the flow solution changes the remeshing.

**The metric alone.** A Mach number with a layer of thickness 0.05 (a hyperbolic tangent) in the unit cube, starting from cells of 0.125. The :math:`L^4` norm of the interpolation
error at the cell centers:

.. list-table::
   :header-rows: 1

   * - Mesh
     - Cells
     - Error
   * - Uniform
     - 7,986
     - 1.2e-2
   * - Tucanos, after 1, 2, 3 adaptations
     - 6,327, 6,810, 6,200
     - 4.9e-3, 4.6e-4, 1.9e-4
   * - refine, after 1, 2, 3 adaptations
     - 3,303, 3,699, 3,354
     - 4.1e-3, 2.3e-4, 5.2e-5

The first adaptation gains a factor of 2 to 3 and the second 10 to 18, which is why a size should be repeated in ``cells``.

**Resume.** A loop on the wedge killed during the second flow and continued with ``--resume`` gave the same third mesh and the same initial state on it, byte for byte, as an uninterrupted one.

.. _sec-results-adapted-m6:

Results: adapted ONERA M6 (M19)
-------------------------------

``cases/onera_m6/adapted.toml``: the turbulent case 2308 of the Turbulence Modeling Resource (:math:`M=0.84`, :math:`\alpha=3.06^\circ`, :math:`Re=14.6\times10^6` on the root
chord, SA-neg), with the wing from the CAD file with a sharp trailing edge. The first mesh has cells of 0.08 root chords and no boundary layer. Tucanos 0.5.0, CPU device, one core. All lengths are
in root chords.

.. list-table::
   :header-rows: 1

   * - Cells asked for
     - Cells
     - Nodes
     - Steps
     - :math:`C_L`
     - :math:`C_D`
     - :math:`C_M`
     - Median :math:`y^+`
     - Faces to surface
   * - first mesh
     - 45,694
     - 10,419
     - 25
     - 0.2402
     - 0.11507
     - -0.1893
     - 76,010
     - 1.4e-3
   * - 100,000
     - 43,471
     - 8,900
     - 20
     - 0.2354
     - 0.06627
     - -0.1754
     - 9,661
     - 7.4e-4
   * - 200,000
     - 141,937
     - 26,450
     - 55
     - 0.2326
     - 0.04139
     - -0.1635
     - 683
     - 2.4e-4
   * - 200,000
     - 188,979
     - 35,120
     - 37
     - 0.2470
     - 0.03050
     - -0.1731
     - 96.1
     - 1.4e-4
   * - 400,000
     - 358,913
     - 66,742
     - 50
     - 0.2593
     - 0.02268
     - -0.1820
     - 25.6
     - 7.8e-5
   * - 400,000
     - 403,389
     - 76,220
     - 57
     - 0.2682
     - 0.01895
     - -0.1896
     - 14.1
     - 5.5e-5
   * - 400,000
     - 403,903
     - 77,368
     - 43
     - 0.2683
     - 0.01849
     - -0.1896
     - 11.7
     - 4.7e-5
   * - 800,000
     - 738,863
     - 140,654
     - 52
     - 0.2683
     - 0.01770
     - -0.1892
     - 5.96
     - 4.2e-5
   * - 800,000
     - 802,107
     - 153,801
     - 43
     - 0.2685
     - 0.01775
     - -0.1894
     - 4.59
     - 4.4e-5
   * - 800,000
     - 817,729
     - 157,877
     - 52
     - 0.2691
     - 0.01780
     - -0.1901
     - 4.29
     - 5.0e-5

Every flow converged at the first attempt.

**Geometry.** The fine surface mesh is within 9e-5 of the CAD surface. The wall nodes lie on it to round-off from the fourth mesh on; before, some are left from the first mesh, whose
nodes lie on the CAD surface itself, at most 2e-5 away. The centers of the wall faces are within the prescribed tolerance of 3e-4 from the third mesh on. Without ``surface_tol`` they were 0.015 away after three adaptations.

**Forces.** The meshes were computed up to the size of the table; the case file goes on to 3,200,000 cells. The finest fixed grids of FUN3D and CFL3D (7.6 to 69 million nodes) give
:math:`C_L` 0.2693 to 0.2712, :math:`C_D` 0.01695 to 0.01705 and :math:`C_M` -0.1919 to -0.1898. The adapted meshes of FUN3D :cite:p:`balan2020`, with the same equations, a similar
discretization and the same metric, give 0.2665, 0.0178 and -0.190 on 78,000 nodes and 0.272, 0.0178 and -0.194 on 135,000 (read off a figure). The fixed grids give
:math:`C_L` 0.259 to 0.263 and :math:`C_D` 0.0183 to 0.0201 on 122,000 to 135,000 nodes. On 77,000 nodes the lift and the moment here are as close to the finest grids as those of the adapted
FUN3D run, and the drag is 4 % higher. On 158,000 nodes the drag is the same as there, 4 to 5 % above the finest grids; the lift is 0.1 to 0.8 % below them and the moment within their range. The drag of the three meshes of
800,000 cells differs by 0.6 %, so more meshes of this size do not close the gap in drag; that larger ones do is not shown.

.. image:: figures/onera_m6_adapted_forces_light.png
   :class: only-light
   :alt: Lift, drag and moment coefficients of the adapted meshes against the number of nodes, next to the adapted meshes of FUN3D and the fixed grids of FUN3D and CFL3D.

.. image:: figures/onera_m6_adapted_forces_dark.png
   :class: only-dark
   :alt: Lift, drag and moment coefficients of the adapted meshes against the number of nodes, next to the adapted meshes of FUN3D and the fixed grids of FUN3D and CFL3D.

**Height of the first cells.** Three runs with 400,000 cells. The first follows the metric of the Mach number alone, the second is the same run with ``wall_spacing = 3e-6`` from its third mesh of this size on,
the last is the case above, which has the option from the first mesh on and other meshes throughout:

.. list-table::
   :header-rows: 1

   * - 400,000 cells
     - Nodes
     - :math:`C_L`
     - :math:`C_D`
     - :math:`C_M`
     - Median :math:`y^+`
   * - without ``wall_spacing``, mesh 2
     - 71,659
     - 0.2483
     - 0.02457
     - -0.1723
     - 80
   * - mesh 3
     - 69,451
     - 0.2548
     - 0.02259
     - -0.1778
     - 54
   * - mesh 4
     - 69,391
     - 0.2581
     - 0.02074
     - -0.1804
     - 37
   * - from mesh 2 on with ``wall_spacing``, mesh 3
     - 76,599
     - 0.2606
     - 0.01935
     - -0.1822
     - 10.6
   * - mesh 4
     - 81,129
     - 0.2680
     - 0.01858
     - -0.1893
     - 10.8
   * - mesh 5
     - 78,727
     - 0.2681
     - 0.01846
     - -0.1891
     - 10.8
   * - mesh 6
     - 76,801
     - 0.2679
     - 0.01845
     - -0.1889
     - 10.7
   * - the case above, mesh 2
     - 76,220
     - 0.2682
     - 0.01895
     - -0.1896
     - 14.1
   * - mesh 3
     - 77,368
     - 0.2683
     - 0.01849
     - -0.1896
     - 11.7

The metric alone still changes the drag by 8 % from one mesh to the next when :math:`y^+` is 40, while with the option the result settles within two or three meshes and hardly depends on the start: the last
meshes of the two runs differ by 0.15 % in lift, 0.2 % in drag and 0.35 % in moment, and the third ones of 800,000 cells after them by 0.5 %, 0.4 % and 0.6 %. The option raises the height to keep half of the cells for the flow, so :math:`y^+` is 11 at this size and 4 at twice
the size, not 1 to 2.

**Surface pressure** next to CFL3D on its finest grid and the experiment:

.. image:: figures/onera_m6_adapted_cp_light.png
   :class: only-light
   :alt: Pressure coefficient at six span stations of the last adapted mesh, CFL3D on 69 million nodes and the experiment.

.. image:: figures/onera_m6_adapted_cp_dark.png
   :class: only-dark
   :alt: Pressure coefficient at six span stations of the last adapted mesh, CFL3D on 69 million nodes and the experiment.

The levels between the shocks and the position of the shocks agree, but the shocks at the inner stations are smeared along the wall: on 158,000 nodes the faces there are 4 to 8 % of the chord long,
against 2 % at :math:`y/b=0.90`, where the shocks have merged. Above the boundary layer the cells across the same shocks measure 1.5 to 2 % of the chord. Repeating the size helps: on the first mesh of 800,000 cells the faces
were still 8 to 13 % long. The metric of the Mach number does not see
a shock on the wall itself, where the Mach number is zero, and three quarters of all cells lie within 0.001 root chords of the wall.

The figures and the references come from ``scripts/plot_onera_m6_adapted.py`` and ``scripts/onera_m6_compare.py``.

.. _sec-results-adapted-tc1:

Results: adapted HLPW-6 test case 1 (M20)
-----------------------------------------

``cases/HLPW6-TC1/adapted.toml``: the high-lift wing CRM-HLS with slat, flap and slat brackets of the 6th High Lift Prediction Workshop (:math:`M=0.2`, :math:`Re=3.55\times10^6` on the mean aerodynamic chord of
30 inches, SA-neg). The geometry is a surface mesh of 2.2 million triangles made from the workshop's CAD file, whose centers are within 1.4e-3 inches of it. The first mesh follows the noses with 10 edges per circle and has no boundary
layer. The meshes so far come from a CPU and are too small for this flow: they show that the loop works on this geometry, not the forces. The larger sizes are for GPUs.

:math:`\alpha=10^\circ`, lengths in inches:

.. list-table::
   :header-rows: 1

   * - Cells asked for
     - Cells
     - Nodes
     - Steps
     - :math:`C_L`
     - :math:`C_D`
     - :math:`C_M`
     - Median :math:`y^+`
     - Faces to surface
   * - first mesh
     - 332,177
     - 77,333
     - 81
     - 0.7457
     - 0.21018
     - -0.0149
     - 9,045
     - 7.0e-2
   * - 400,000
     - 337,185
     - 64,856
     - 61
     - 0.7974
     - 0.16060
     - -0.0109
     - 2,475
     - 2.3e-2
   * - 400,000
     - 380,616
     - 71,203
     - 100
     - 0.8751
     - 0.15444
     - -0.0288
     - 1,080
     - 2.3e-2
   * - 400,000
     - 395,320
     - 73,737
     - 106
     - 0.9108
     - 0.15071
     - -0.0375
     - 669
     - 2.3e-2
   * - 800,000
     - 724,955
     - 134,407
     - 135
     - 0.9980
     - 0.14512
     - -0.0530
     - 212
     - 2.3e-2
   * - 800,000
     - 775,994
     - 144,099
     - 119
     - 1.0287
     - 0.14451
     - -0.0589
     - 136
     - 2.2e-2
   * - 800,000
     - 769,794
     - 143,380
     - 113
     - 1.0500
     - 0.14506
     - -0.0617
     - 121
     - 2.0e-2

Every flow converged at the first attempt. The finest submissions to the workshop give :math:`C_L` 1.241 to 1.244, :math:`C_D` 0.1554 to 0.1560 and :math:`C_M` -0.1123 to -0.1115; the lift of the last mesh is 15 % below that and still
changed by 2 % from the mesh before. HEMLAB, adapted to the Mach number as here, has 1.052, 0.1449 and -0.0635 on 517,000 nodes, 3.6 times as many. The lift and drag of the last mesh are within 0.2 % of these and the moment within 3 %.
On 2.2 million nodes HEMLAB has 1.226, 0.1530 and -0.1064. With an adjoint, CODA has 1.236, 0.1556 and -0.1081 with 620,000 unknowns. Whether the meshes here stay ahead of HEMLAB's at larger sizes is not shown yet. :math:`y^+` falls slowly on the last meshes,
because the first cells are kept as high as needed for the walls to take no more than half of the cells asked for.

.. image:: figures/hlpw6_tc1_adapted_forces_light.png
   :class: only-light
   :alt: Lift, drag and moment coefficients of the adapted meshes against the number of nodes, next to HEMLAB, CODA and FUN3D.

.. image:: figures/hlpw6_tc1_adapted_forces_dark.png
   :class: only-dark
   :alt: Lift, drag and moment coefficients of the adapted meshes against the number of nodes, next to HEMLAB, CODA and FUN3D.

**First mesh.** A first mesh of 28,000 nodes had triangles 1.5 inches long that cut across the noses of the wing (radius 0.13 to 0.4 inches) and the coves. Up to 0.43 inches off the surface, they were still there after two adaptations, because the
remesher moves nodes to the surface but cannot divide such a face without inverting cells. On the mesh used now the largest distance is 0.07 inches, and 0.023 after one adaptation, 1.5 times the tolerance, at a few faces.

**Next angle.** :math:`\alpha=15^\circ` started with ``--start`` from the solution at 10 degrees on 64,856 nodes and converged in 64 steps to :math:`C_L` 0.951 and :math:`C_D` 0.2398. With the default growth of the CFL number the limiter cut the sixth step to
1e-4, and the run was 26 steps behind; hence ``cfl_growth_max = 1.5`` in the case.
The next mesh of 400,000 cells, 70,944 nodes, converged in 144 steps to 1.072 and 0.2166.

``scripts/hlpw6_tc1_compare.py`` prints the forces next to the submissions at the angle of the run, ``scripts/plot_hlpw6_tc1_adapted.py`` draws those at 10 degrees.
