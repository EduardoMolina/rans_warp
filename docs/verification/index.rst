Verification and validation
===========================

.. admonition:: Status

   M1, M2 and M3 verification complete (see below); later items are planned.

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
  (varying preconditioner) systems; agreement with Warp's GMRES.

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
residual and does not spoil the accuracy of smooth solutions.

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
With the default shock capturing (average of :math:`\beta = 1` and 2) the
bump solve stalls after a reduction of about :math:`4\times10^{-4}` (see the
known limitation in :doc:`../theory_manual/spatial_discretization`); with
:math:`\beta = 2` alone it converges.

ONERA M6 wing (inviscid)
^^^^^^^^^^^^^^^^^^^^^^^^

:math:`M_\infty = 0.8395`, :math:`\alpha = 3.06^\circ`, on the inviscid grid of
the SU2 tutorials (108,396 nodes, 582,752 tetrahedra; slip walls on the wing
and the symmetry plane, far field elsewhere), with shock capturing and the
case file ``cases/onera_m6/case.toml``.

* **Convergence**: :math:`\|R\|` drops from :math:`5.4\times10^{-3}` to
  :math:`1.1\times10^{-11}` (8.7 orders) in 33 PTC steps, all with the full
  update (:math:`\omega = 1`). It takes 18 minutes on the CPU device of the
  development machine (Apple M4). For the first 13 steps the residual rises during the
  start-up transient while the CFL number ramps from 5 by 1.2 per step
  (``cfl_growth_min``). Then the residual falls, superlinearly once the CFL
  number exceeds :math:`10^3`. The last five steps use JFNK. Plain SER cut
  the CFL number during the transient (from 5 to 2.5 in 24 steps) and made
  no progress; this led to the clean-step CFL floor
  (:doc:`../theory_manual/temporal_nonlinear`).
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
