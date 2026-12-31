Running a case
==============

.. admonition:: Status

   Steady inviscid (Euler, M3), laminar (Navier-Stokes, M5) and SA-neg RANS
   (M6) cases run with ``rans-warp run``, their adjoint gradients with
   ``rans-warp adjoint`` (M12), shape optimization with ``rans-warp design`` (M14) and the response to small oscillations with
   ``rans-warp lfd`` (M15), flutter with ``rans-warp gaf`` and ``rans-warp flutter`` (M16), and mesh adaptation with ``rans-warp adapt`` (M18). Inputs for time-accurate runs and the SA
   options (QCR2000, rotation and compressibility corrections) come in later
   milestones; unknown keys in a case file are reported as errors, so a case
   written for a later version fails clearly instead of being half-understood.

Quick start: ONERA M6
---------------------

The inviscid ONERA M6 wing (:math:`M_\infty = 0.8395`,
:math:`\alpha = 3.06^\circ`) uses the grid of the SU2 tutorials (tetrahedra,
108,396 nodes). The grid is not stored in the repository; download it once:

.. code-block:: bash

   python scripts/download_onera_m6.py          # -> cases/onera_m6/mesh_ONERAM6_inv_ffd.su2
   rans-warp run cases/onera_m6/case.toml       # default device
   rans-warp --device cuda:0 run cases/onera_m6/case.toml

Each step prints one line: the residual norm after the step, the CFL number
used, the relaxation :math:`\omega` (1 = full Newton update, 0 = rejected
step), the GMRES iterations and final linear residual, and, when the case
has walls, the force coefficients (see ``force_interval`` below):

.. code-block:: text

    iter     residual        cfl  omega lin its   lin res
       0   5.4090e-03
       1   3.1773e-03  5.000e+00  0.938       7  2.76e-05
     ...

When a step, or one of its attempts, is not taken (a JFNK solve retried with
the assembled Jacobian, or a rejected step), one line per attempt follows:
the operator, the reason (``linear``: linear residual above
``linear_accept_tol``; ``limiter``: the density/temperature limiter bounds the
relaxation below ``omega_min``; ``line search``: the residual along the update
gives no acceptable relaxation; ``inadmissible``: every trial state was
inadmissible), the GMRES iterations and relative linear residual, the
limiter bound with the node and variable that set it, the line-search samples
:math:`\omega{:}\,\|R\|` (pseudo-transient norm with ``controller =
"ahrabi"``) and the chosen relaxation:

.. code-block:: text

     42   3.1415e-06  1.139e+03  0.000     100  1.02e-01  dual
             jfnk: line search  lin  100 its 1.02e-01 | limit 1 | R(w) 0:3.14e-06 0.25:3.3e-06 ... | omega 0.0312
        assembled: line search  lin  100 its 1.10e-01 | limit 0.61 T@73484 (12.65, -18.51, -0.1603) | ...

The command exits with status 0 if the residual reached the tolerance and 1
otherwise.

HLPW-6 test case 1
------------------

``cases/HLPW6-TC1/case.toml`` is the CRM-HLS wing of the 6th High Lift Prediction
Workshop (:math:`M_\infty = 0.2`, :math:`Re = 3.55\times10^6` on the mean
aerodynamic chord, SA-neg) on the coarsest HeldenMesh grid of the adapted family
R.1.TC1.02 (UGRID, 1.1 million nodes):

.. code-block:: bash

   python scripts/download_hlpw6_tc1.py         # level a -> cases/HLPW6-TC1/
   rans-warp mesh-info cases/HLPW6-TC1/h6c1_rans_4a_1.b8.ugrid
   rans-warp run cases/HLPW6-TC1/case.toml      # 4 partitions, on all GPUs

The file is set to :math:`\alpha = 10^\circ`; the workshop also asks for 15, 20,
25, 30 and 35 degrees (change ``alpha`` and ``[output] name``).

``cases/HLPW6-TC1/adapted.toml`` starts on a mesh of 77,000 nodes without boundary layer instead and adapts it to the solution (:ref:`sec-adapt`), up to 25.6 million cells or about 4.3 million nodes:

.. code-block:: bash

   python scripts/hlpw6_tc1_meshes.py               # meshes from the workshop's CAD file, 2 minutes
   rans-warp adapt cases/HLPW6-TC1/adapted.toml     # 8 partitions, on all GPUs
   python scripts/hlpw6_tc1_compare.py              # forces next to the submissions to the workshop

The first script needs gmsh. It downloads the CAD file, unless ``--step FILE`` names a copy. The loop can be stopped and continued with ``--resume``, also with other ``partitions``.

A higher angle starts from the solution at the angle before. Copy the case, change ``alpha``, ``cells`` and the two entries of ``[output]``, and name the loop before:

.. code-block:: bash

   sed -e 's/^alpha = 10.0/alpha = 15.0/' -e 's/tc1_a10/tc1_a15/' -e 's|output/adapted|output/a15|' \
       cases/HLPW6-TC1/adapted.toml > cases/HLPW6-TC1/a15.toml      # then shorten cells to the last sizes
   rans-warp adapt cases/HLPW6-TC1/a15.toml --start cases/HLPW6-TC1/output/adapted/tc1_a10_adaptation.json
   python scripts/hlpw6_tc1_compare.py cases/HLPW6-TC1/output/a15/tc1_a15_adaptation.csv

At 25 degrees two flows appear in the submissions to the workshop: a lift coefficient of 1.91 with HEMLAB, adapted to the Mach number, up to 40 million nodes, and of 1.81 to 1.91 on some coarse fixed grids; 2.13 to 2.14 on the finest grids of
FUN3D and USM3D and with CODA, which raised the angle in steps from the solution before.

Output files
------------

``rans-warp run`` writes to the ``[output]`` directory:

``<name>.vtu``
   Volume solution (PyVista/VTK unstructured grid): conservative state and
   density, velocity, pressure, Mach number, pressure coefficient
   :math:`C_p = (p - p_\infty)/q_\infty` and entropy :math:`p/\rho^\gamma`
   (:func:`rans_warp.post.fields.flow_fields`).
``<name>_walls.vtp``
   The slip-wall surfaces with the same fields, for surface :math:`C_p` plots.
``<name>_history.csv``
   Convergence history (one row per step: residual, CFL, relaxation,
   linear iterations and residual, wall time, Krylov operator of the last
   attempt, limiter bound, a summary of the attempts that were not taken
   (``rejections``, e.g. ``jfnk: line search (lin 1.0e-01/100, limit 1,
   omega 0.0312)``), and ``CL``, ``CD``, ``CM`` when recorded).
``<name>_restart.h5``
   Restart file: the final state, the step count, the CFL number of the next
   step and the history so far (see `Restarting a run`_). Written at the end
   of every run, and every ``restart_interval`` steps when that is set.
``<name>_summary.json``
   Final state: convergence flag, steps of this run, total steps
   (``iteration``), the restart file it started from (``restarted_from``),
   initial and final residual norms,
   wall time, node count, equations, whether the reconstructed viscous flux
   was used, and the force coefficients (total, pressure and viscous parts;
   :class:`~rans_warp.post.forces.ForceCoefficients`).

RANS runs add the volume fields ``nut`` (:math:`\tilde\nu` in units of
:math:`\nu_\infty`), ``eddy_viscosity`` (:math:`\mu_t/\mu_\infty`) and
``wall_distance``.

Case file
---------

A case is a TOML file (:mod:`rans_warp.config.case`). Relative paths are
resolved from the case file's directory. Every section except ``[mesh]`` is
optional.

.. code-block:: toml

   [mesh]
   file = "mesh_ONERAM6_inv_ffd.su2"   # CGNS (.cgns), SU2 (.su2), UGRID (.ugrid) or VTK
   fix = true                          # repair cell orientation, orient boundary faces
   reorder = "rcm"                     # optional node renumbering ("none" by default)

   [flow]
   equations = "euler"
   mach = 0.8395
   alpha = 3.06                        # angle of attack, degrees
   beta = 0.0                          # sideslip, degrees

   [boundaries]                        # marker = condition
   LOWER_SIDE = "slip_wall"
   UPPER_SIDE = "slip_wall"
   TIP = "slip_wall"
   SYMMETRY_FACE = "slip_wall"
   XNORMAL_FACES = "farfield"
   YNORMAL_FACE = "farfield"
   ZNORMAL_FACES = "farfield"

   [discretization]                    # EulerSettings
   shock_capturing = true

   [solver]                            # PTCSettings
   cfl_initial = 5.0
   cfl_growth_min = 1.2
   max_iterations = 300
   rel_tol = 1e-8
   linear_tol = 1e-2

   [output]
   directory = "output"
   name = "onera_m6"

   [runtime]
   device = "cuda:0"                   # overridden by rans-warp --device

A laminar viscous case changes ``[flow]`` and the wall conditions, for example
the flat plate of the validation suite:

.. code-block:: toml

   [flow]
   equations = "navier_stokes"
   mach = 0.2
   reynolds = 1.0e4                    # per grid unit
   viscosity_law = "sutherland"

   [boundaries]
   plate = "no_slip_adiabatic"         # or "no_slip_isothermal"
   symmetry = "slip_wall"
   side = "slip_wall"
   inflow = "farfield"
   outflow = "pressure_outlet"
   top = "pressure_outlet"

   [walls.plate]                       # optional
   temperature = 1.0                   # T_w / T_inf, isothermal walls only
   velocity = [0.0, 0.0, 0.0]          # moving walls, units of a_inf

   [discretization]
   shock_capturing = false

   [solver]
   preconditioner = "line_gs"

A RANS case (SA-neg) sets ``equations = "rans"``, the free-stream turbulence
and, for force coefficients, the reference values. The OAT15A airfoil of
DPW-8 (``cases/Oat15a``; the grid is in millimetres):

.. code-block:: toml

   [flow]
   equations = "rans"
   mach = 0.73
   alpha = 1.5
   reynolds = 13043.478                # 3e6 per 230 mm chord
   reference_temperature = 271.0
   sutherland_temperature = 110.333

   [turbulence]
   model = "sa-neg"                    # or "sa-neg-rc", "sa-neg-qcr2000", "sa-neg-rc-qcr2000"
   chi_inf = 3.0                       # nu_tilde_inf / nu_inf
   prandtl_turbulent = 0.9
   ft2 = true

   [reference]
   area = 5290.0                       # chord x span
   length = 230.0
   moment_center = [57.5, 0.0, 0.0]

   [discretization]
   variables = "primitive"             # (p, u, T, nu_tilde) unknowns
   shock_capturing = false

   [solver]
   cfl_growth_min = 1.2
   cfl_floor_above = 1e-8
   turbulence_scale = 1000.0           # nu_tilde = 1000 eta (as in FUN3D)

Sections
^^^^^^^^

``[flow]``
   ``equations`` (``"euler"``, ``"navier_stokes"`` or ``"rans"``), free-stream Mach number
   and flow angles. States are nondimensional (:math:`\rho_\infty = 1`,
   :math:`p_\infty = 1/\gamma`, see
   :doc:`../theory_manual/governing_equations`). Laminar Navier-Stokes runs
   also need ``reynolds``, the Reynolds number *per grid unit* based on the
   free-stream speed, and accept ``prandtl`` (0.72), ``viscosity_law``
   (``"sutherland"``, the default, or ``"constant"``),
   ``reference_temperature`` (:math:`T_\infty`, 288.15 K) and
   ``sutherland_temperature`` (110.4 K). RANS runs need the same keys.
``[mesh] reorder``
   ``"rcm"`` renumbers the nodes by reverse Cuthill-McKee before the run.
   ILU(0) depends on the node order, and grid files are often numbered plane
   by plane, which puts strongly coupled neighbors far apart. The output
   files use the new numbering.
``[turbulence]``
   RANS runs only (:class:`~rans_warp.physics.sa_neg.SAModel`): ``model``
   (default ``"sa-neg"``), ``chi_inf`` (free-stream :math:`\tilde\nu/\nu`,
   default 3), ``prandtl_turbulent`` (0.9), ``ft2`` (keep the :math:`f_{t2}`
   term, default true), ``rc`` (rotation/curvature correction, default false)
   and ``qcr2000`` (quadratic constitutive relation, default false). The model
   name may carry the corrections instead, in any order and spelling:
   ``"sa-neg-rc"``, ``"sarc"``, ``"saqcr"``, ``"sa-rc-qcr"``,
   ``"SA-neg-RC-QCR2000"``, ``"sa-noft2-rc"``; a key that contradicts the name
   is an error. See :doc:`../theory_manual/turbulence_model`.
``[reference]``
   Reference ``area``, ``length`` and ``moment_center`` of the force and
   moment coefficients (:class:`~rans_warp.post.forces.ReferenceValues`,
   defaults 1, 1 and the origin), in grid units. Lift is normal to the free
   stream in the :math:`x`-:math:`z` plane, drag along it, and ``CM`` is the
   pitching moment about :math:`y`. Forces are integrated over the
   ``markers`` listed here; by default over the no-slip walls, or over the
   slip walls when there is no no-slip wall (Euler runs). Symmetry planes
   (slip walls of a viscous half model) are therefore left out, as their
   pressure would otherwise enter the side force ``CY``.
``[boundaries]``
   One entry per mesh marker: ``farfield``, ``slip_wall`` (also symmetry
   planes), ``supersonic_inflow``, ``supersonic_outflow`` or
   ``pressure_outlet`` (subsonic outflow at the free-stream static pressure,
   recommended where boundary layers or wakes leave the domain); in viscous runs
   also ``no_slip_adiabatic``, ``no_slip_isothermal`` and ``dirichlet`` (all
   variables fixed to the boundary state, for verification). Markers not
   listed take their condition from the CGNS ``BCType_t``
   (:data:`~rans_warp.discretization.euler.CGNS_BC_KINDS`; in viscous runs
   :data:`~rans_warp.discretization.navier_stokes.NS_CGNS_BC_KINDS`, where the
   ``BCWall*`` types are no-slip walls). UGRID markers take
   it from the FUN3D number in the ``.mapbc`` file. SU2 markers have no type, so
   they must all be listed. ``rans-warp mesh-info`` lists the markers of a grid.
``[walls.<marker>]``
   Optional values of a no-slip marker (viscous runs): ``temperature``
   (:math:`T_w/T_\infty`, used by isothermal walls, default 1) and
   ``velocity`` (three components in units of :math:`a_\infty`, default at
   rest).
``[discretization]``
   Any field of :class:`~rans_warp.discretization.euler.EulerSettings`:
   ``shock_capturing``, ``sc_method`` (``"yzbeta"``, default,
   ``"larsson"``, the dilatation-vorticity sensor that stays off in boundary
   layers, or ``"pressure"``, the streamline pressure switch of Ahrabi and
   Mavriplis (2020), which acts on compressions only and diffuses total
   enthalpy; tune it with ``sc_pressure_kappa``, default 0.5, and
   ``sc_pressure_ramp``, default ``[0.05, 0.2]``), ``sc_coefficient`` (:math:`C`), ``sc_beta`` (1, 2,
   or omitted for the average), ``sc_smoothing`` (regularization
   :math:`\kappa` of the :math:`\beta = 1` term, default 0.01; 0 for the
   original term), ``entropy_fix``, ``degree``, and for viscous runs
   ``viscous_strong_residual`` (include the divergence of the reconstructed
   viscous flux in the SUPG strong residual, default true; false gives the
   cheaper but less accurate inconsistent scheme, see
   :doc:`../theory_manual/spatial_discretization`), ``wall_energy``
   (energy equation at adiabatic walls: ``"full"``, the default, or
   ``"diffusive"``, heat conduction and friction work only; use it if the
   log shows the limiter at the temperature of one wall node over many steps,
   see :ref:`sec-cold-wall-nodes`; steady flow only), and ``variables``:
   ``"conservative"`` (default) or ``"primitive"`` (pressure, velocity,
   temperature and :math:`\tilde\nu` are the nodal unknowns). Use
   ``"primitive"`` for RANS runs on airfoils and wings: with conservative
   unknowns the density of wall nodes is only weakly determined, and on the
   OAT15A airfoil the wall cooled and a wall node collapsed (see
   :doc:`../verification/index`). Do not use the YZ\ :math:`\beta`
   shock capturing in viscous runs: its viscosity is not small in boundary
   layers, and on the OAT15A airfoil it nearly doubled the drag. The
   ``"larsson"`` sensor stays off in boundary layers and removes shock
   oscillations, but the nonlinear solver does not yet converge with it on
   the OAT15A grids.
``[solver]``
   Any field of :class:`~rans_warp.solver.ptc.PTCSettings`. The ones most often
   changed:

   .. list-table::
      :header-rows: 1
      :widths: 25 12 63

      * - Key
        - Default
        - Meaning
      * - ``cfl_initial``
        - 10
        - First CFL number. Lower it (1–5) for strong start-up transients.
      * - ``initial_layer``
        - 0
        - RANS: the initial velocity and :math:`\tilde\nu` are the free stream times
          :math:`\tanh(d/\delta)`, with the wall distance :math:`d` and this thickness
          :math:`\delta` in grid units (0: the uniform free stream). Use it when the first steps
          are limited, at an ever lower density, next to a blunt trailing edge
          (``cases/DPW8-CRM``). The converged solution does not depend on it; a restart ignores it.
      * - ``cfl_growth_min``
        - 1
        - CFL factor after a clean step even if the residual rose. ``1``
          holds the CFL number during transients; 1.1–1.5 ramps it (used for
          ONERA M6). RANS runs need the ramp (1.2 with ``cfl_floor_above``
          1e-7 or lower): the residual rises while the turbulent boundary
          layer develops, and holding the CFL number there stalls the run.
      * - ``cfl_floor_above``
        - 1e-2
        - ``cfl_growth_min`` applies only while the residual is above this
          fraction of the initial one (start-up transient).
      * - ``cfl_max``
        - 1e8
        - Upper bound (Newton limit).
      * - ``max_iterations``
        - 200
        - Nonlinear steps.
      * - ``rel_tol``, ``abs_tol``
        - 1e-10, 1e-13
        - Stop when :math:`\|R\| \le \max(\text{rel\_tol}\,\|R_0\|, \text{abs\_tol})`.
      * - ``linear_tol``
        - 1e-3
        - Relative GMRES tolerance per step (1e-2 is usually enough).
      * - ``linear_restart``, ``linear_maxiter``
        - 30, 300
        - GMRES restart length and iteration limit. Each of the ``linear_restart``
          vectors takes 48 bytes per node, twice that with ``ilub``.
      * - ``max_change``
        - 0.2
        - Largest relative change of density and pressure per step.
      * - ``cfl_omega_keep``
        - 1
        - A limited or backtracked step with relaxation at least this value
          holds the CFL number instead of multiplying it by the relaxation
          (0.1–0.25 suggested; 1 keeps the old rule).
      * - ``line_search_residual``
        - ``"steady"``
        - ``"unsteady"`` tests line-search steps on the pseudo-transient
          residual, which may let the steady residual rise in a transient.
          This option and ``cfl_omega_keep`` are a simplified version of
          Ahrabi and Mavriplis (2020), see
          :ref:`sec-ptc-ahrabi`. Experimental, off by default.
      * - ``jfnk``, ``jfnk_below``
        - true, 1e-3
        - Switch to Jacobian-free Newton below this relative residual.
          ``inf`` uses JFNK from the first step (the exact action of the full
          residual, with the assembled matrix only in the preconditioner).
      * - ``jfnk_epsilon``
        - 1.49e-8
        - Relative finite-difference step of the JFNK products.
          ``scripts/jfnk_step_check.py`` tests values on a restart file.
      * - ``jfnk_norm``
        - ``"state"``
        - ``"scaled"`` measures that step in the unknowns scaled by
          ``turbulence_scale``. Experimental.
      * - ``controller``
        - ``"ser"``
        - ``"ahrabi"``: the PTC controller of Ahrabi and Mavriplis (2020),
          see :ref:`sec-ptc-ahrabi`. Cubic line search on the
          pseudo-transient residual, CFL multiplied by ``cfl_beta`` (1.5)
          after a full step, held after a partial one, divided by
          ``cfl_beta``\ :sup:`3` with the step rejected when the relaxation
          is below ``omega_min`` (0.1) or the linear residual above
          ``linear_accept_tol`` (0.5). ``max_change`` then bounds the
          relative change of density and temperature. Start it at
          ``cfl_initial = 1`` and give GMRES enough vectors without restarts
          (``linear_restart = linear_maxiter``, 50–100).
      * - ``cfl_cap``
        - ``inf``
        - Dual CFL: the preconditioner is built with the pseudo-time term at
          :math:`\min(\sigma, \text{cfl\_cap})` (500–1000 in the paper).
      * - ``irs_coefficient``
        - 0
        - Implicit residual smoothing :math:`c` (1–10): an artificial
          transient diffusion in the Jacobian and the pseudo-transient
          residual only; the steady solution does not change.
      * - ``turbulence_scale``
        - 1
        - RANS: scale :math:`C` of the turbulence unknown; its residual counts
          :math:`1/C` times in every norm (FUN3D uses 100–1000). Reported
          residuals are the scaled norms.
      * - ``preconditioner``
        - ``"ilu0"``
        - ``"ilu0"`` (block ILU(0), exact level-scheduled), ``"ilu0_iterative"``
          (fine-grained ILU for GPUs; tune ``ilu_sweeps``,
          ``ilu_trisolve_sweeps``), ``"line_gs"`` (multicolor line
          Gauss-Seidel; ``line_aspect`` sets the anisotropy that starts a
          line, default 4, ``line_sweeps`` the symmetric sweeps, default 1),
          ``"line"`` (line Jacobi), ``"block_jacobi_direct"`` (the M3
          default), ``"ilub"`` (``ilub_sweeps`` damped Richardson
          iterations, default 20, with relaxation ``ilub_relaxation``, 0.4, on
          the ILU(0) of the dual-CFL matrix: the ILUB preconditioner of Ahrabi
          and Mavriplis with a single block), ``"iluk"`` (block ILU(k) with
          ``ilu_fill`` levels of fill, default 1: fewer iterations at high CFL
          for about twice the memory of the factors on hexahedra; on GPUs try
          ``ilu_ordering = "multicolor"``, a few dozen levels instead of
          thousands for more iterations, see :ref:`sec-iluk`),
          ``"diag"`` or ``"none"``. ILU(0) is the strongest on
          the inviscid cases; on the laminar flat plate (stretched
          boundary-layer cells) ``"line_gs"`` converged where ILU(0) did not.
      * - ``ilu_precision``
        - ``"double"``
        - Precision in which the factors of ``"ilu0"``, ``"iluk"``, ``"ilub"`` and
          ``"ilu0_iterative"`` are stored. ``"single"`` halves their memory; the
          matrix, the vectors and all arithmetic stay double, so the solution and the
          attainable residual are the same, but the number of Krylov vectors
          can change (:ref:`sec-single-factors`). An error for the other preconditioners.
      * - ``schwarz_overlap``
        - 1
        - Partitioned runs (``[parallel]``): node levels of overlap of the
          additive-Schwarz preconditioner around ``preconditioner``; 0 is block
          Jacobi over the partitions.

   See :doc:`../theory_manual/temporal_nonlinear` for what they control.
``[output]``
   Output directory (created if needed) and base name of the files. The
   wall surface file holds, in viscous runs, the field ``skin_friction``:
   the viscous traction on the wall divided by :math:`q_\infty`.
   ``force_interval`` (default 1) records the force coefficients in the
   history every this many steps (0: only at the end).
   ``restart_interval`` (default 0) also writes the restart file every this
   many steps, so that a run that is stopped (or killed) can be continued.
``[runtime]``
   ``device``: a Warp device alias (``"cpu"``, ``"cuda:0"``).
``[parallel]``
   Runs on several devices (see below): ``partitions`` (default 1, the serial
   solver), ``method`` (``"rcb"`` or ``"metis"``), ``devices`` (``"auto"``:
   every GPU, else the CPU; a number of GPUs; or a list of aliases) and
   ``overlap`` (cell layers per partition; default: chosen automatically).

Restarting a run
----------------

Every run writes ``<name>_restart.h5`` (:mod:`rans_warp.io.restart`). A later
run continues from it when the case names it, or with ``--restart``:

.. code-block:: toml

   [solver]
   restart = "output/w1_L1_restart.h5"   # relative to the case file
   restart_cfl = 500.0                   # optional: CFL number of the first step

.. code-block:: bash

   rans-warp run cases/DPW8-W1/case.toml --restart cases/DPW8-W1/output/w1_L1_restart.h5
   rans-warp run cases/DPW8-W1/case.toml --restart cases/DPW8-W1/output/w1_L1_restart.h5 --restart-cfl 500

``--restart`` and ``--restart-cfl`` override ``[solver] restart`` and
``restart_cfl``; the ``--restart`` path is relative to the current directory,
the ``[solver] restart`` one to the case file. The restarted run

* starts from the saved state; the steps are numbered after the saved step
  count, and ``max_iterations`` counts the steps of the new run;
* starts with the saved CFL number (the one the controller would have used
  for the next step), unless ``restart_cfl`` is given; ``cfl_initial`` is not
  used;
* measures ``rel_tol`` (and ``jfnk_below``, ``cfl_floor_above``) against the
  initial residual of the first run, so the target does not move;
* writes a history file that holds the earlier steps as well, and its own
  restart file (which may overwrite the one it started from: it is written
  to a temporary file and renamed).

The mesh must be the same grid with the same node numbering (the same
``[mesh] reorder``), and the equations the same; the run stops with an error
otherwise. Everything else (discretization, solver settings, the output name,
the device) may change, which is what a restart is for, e.g. to continue a
stalled run with other controller settings. A restart between
``variables = "conservative"`` and ``"primitive"`` converts the state; with
the same variables (and settings, on the same device) the restarted run
repeats the steps of an uninterrupted one exactly.

.. _sec-adapted-grids:

Adapted tetrahedral grids
-------------------------

The grids of a metric-based remesher (Tucanos, refine) are tetrahedra throughout, with edge ratios of thousands in the
boundary layer and no layers to order them. The steady solver converges on them, but the defaults are not strong enough. Use

.. code-block:: toml

   [mesh]
   reorder = "rcm"

   [discretization]
   variables = "primitive"
   viscous_strong_residual = false
   shock_capturing = false              # below transonic speeds; otherwise true with sc_method = "pressure"

   [solver]
   preconditioner = "iluk"
   ilu_fill = 1
   abs_tol = 1e-16                      # see below
   linear_tol = 1e-2
   linear_restart = 200
   linear_maxiter = 400
   line_search_residual = "unsteady"
   cfl_growth_min = 1.3
   cfl_floor_above = 1e-9
   cfl_omega_keep = 0.1
   turbulence_scale = 1000.0            # RANS

* **Preconditioner.** At large CFL numbers ILU(0) needs many more Krylov vectors than ILU(1): in one check 800 were not enough
  where ILU(1) took 223. If it reaches
  ``linear_maxiter``, the CFL number is cut and the run gets through the start-up of the boundary layer slowly or not at all: it looks
  like a stall of the nonlinear solver. On tetrahedra ILU(1) stores about twice the blocks of the matrix, 4 KB per
  node more than ILU(0).
* **Shocks.** Use ``sc_method = "pressure"`` with ``jfnk_below = inf``. On an adapted grid of a supersonic
  wedge this converged in 52 steps from the free stream, while the default ``"yzbeta"`` had not after 80.
* **A shock on an adapted grid** can keep the forces moving at large CFL numbers: on the ONERA M6 wing (15,873 nodes) the lift and drag coefficients wandered by 5e-5
  above a CFL number of about 4000 and the residual stopped falling. With ``cfl_max = 1000`` the same run took the same steps up to the limit and then converged.
* **Starting from the solution on another grid** with a shock, begin at a CFL number of about 10. From 100 the run can stall, because the
  interpolated shock does not fit the new cells.

* **Tolerance.** The residual norm falls with the size of the cells, so that ``abs_tol`` (default 1e-13) can end a run before ``rel_tol`` does. On an
  adapted plate with 2,465 nodes the free stream has a residual of 1.7e-6 and the run stopped at 6e-9 of it instead of 1e-9.

Measurements: :ref:`sec-results-adaptation`.

.. _sec-adapt:

Adapting the mesh to the solution
---------------------------------

.. code-block:: bash

   rans-warp adapt CASE.toml
   rans-warp adapt CASE.toml --resume
   rans-warp adapt CASE.toml --start OTHER/<name>_adaptation.json

starts on the mesh of the case and repeats: converge the flow, remesh for the Mach number of the solution, interpolate, for each size in the section
``[adaptation]``. The settings of the solver should be those of :ref:`sec-adapted-grids`.

.. code-block:: toml

   [adaptation]
   cells = [100000, 200000, 200000, 400000]   # wanted after each remeshing; five or six cells per node in a volume
   remesher = "tucanos"                 # or "refine"
   norm = 4                             # p of the L^p norm of the interpolation error; smaller: more cells for weak features
   h_min = 1e-6                         # smallest and largest edge, in the unit of the mesh (Tucanos only)
   h_max = 10.0
   gradation = 2.0                      # largest ratio of the sizes of neighbouring edges
   surface = "wing_surface.meshb"       # optional: fine surface mesh, the geometry of curved walls (Tucanos only)
   surface_tol = 3e-4                   # optional: distance wanted between wall faces and geometry (Tucanos only)
   wall_spacing = 3e-6                  # optional: height wanted for the cells at no-slip walls (Tucanos only)
   remesh_parts = 1                     # parts of the mesh remeshed at the same time, each on one CPU core (Tucanos only)
   restart_cfl = 10.0                   # first CFL number on every mesh but the first
   retries = 1                          # attempts with a tenth of the CFL number if a run does not converge
   require_convergence = true           # stop at a mesh whose flow does not converge
   force_tol = 1e-5                     # optional: end a run when CL, CD and CM each stay within this range ...
   force_window = 10                    # ... over so many steps ...
   force_residual = 1e-4                # ... and the residual is below this part of the free stream's

Only ``cells`` is required. Expect up to 20 % more or fewer cells than asked for, and half of it after the first mesh.

**How many meshes.** Repeat a size: the mesh of a given size improves over the adaptations, because the first one is based on
a solution that had not resolved the features. The published runs on the ONERA M6 wing adapt 5 to 10 times per size :cite:p:`balan2020`. Each adaptation makes the first cells at a wall
2 to 2.5 times lower at the start, then by less and less. A mesh that is too small for the boundary layer stops at :math:`y^+` of hundreds, however often its size is repeated
(:ref:`sec-adaptation-metric`). The forces on such meshes mean nothing. ``wall_spacing`` shortens this start.

**First cells at the walls.** ``wall_spacing`` is the height wanted at no-slip walls, for example that of :math:`y^+=1`. The cells become about 6 times lower per adaptation until they reach it, or until
the cells at the walls take half of ``cells``. A curved wall needs many cells for a small height (:ref:`sec-adaptation-walls`), so on a wing only the larger sizes reach :math:`y^+` of 1 to 2. The loop
prints the height it used if it had to raise it. The column ``y+`` is the median over the first cells at all no-slip walls.

**First mesh.** It must consist of tetrahedra. It needs no boundary-layer cells, but its wall faces must follow the curved walls, with about 10 edges per full circle: a face that cuts across a nose or a cove
stays there on every mesh, because the remesher cannot divide it without inverting cells. On the high-lift wing of ``cases/HLPW6-TC1``, faces 1.5 inches long across noses with a radius of 0.16 stayed 0.4 inches
off the surface; the column ``to wall`` then does not fall. Without ``surface`` its boundary is the geometry of the whole loop: the
remesher puts new nodes on these triangles, so that curved walls keep its facets.

**Curved walls** need ``surface`` and ``surface_tol``, in the unit of the mesh:

* ``surface`` is a mesh file (``.meshb``, ``.ugrid``, ...) whose boundary triangles cover the whole boundary, far field included, much finer than the finest adapted
  mesh. Its markers have the names of those of the first mesh; for ``.meshb`` and ``.ugrid`` the names are in the ``.mapbc`` file next to it.
* Sharp edges must lie between two markers. A warning names markers that have edges of more than 40 degrees inside them. Smaller angles give no
  warning, because the facets of a coarse mesh have them too, but the remesher does not keep these edges either: it cuts the 10-degree corner of the wedge of
  :ref:`sec-results-adaptation-loop`, which is inside a marker, by 0.001 lengths. The column ``to wall`` shows it.
* Without ``surface_tol`` the wall faces grow until they cut through the body: on the ONERA M6 wing, 1.5 % of the root chord after three adaptations.
  If the tolerance needs more cells than ``cells`` allows, the loop ends with a message that says how many.
* The column ``to wall`` of the table is the largest distance measured, at the centers of the wall faces. Single faces can be two to three times above the tolerance
  where the radius of curvature changes quickly, less so after another adaptation.

``cases/onera_m6/adapted.toml`` is an example. Its two meshes come from the CAD file with ``scripts/onera_m6_meshes.py``, which needs gmsh: ``pip install gmsh``, and
on a machine without a desktop its system libraries, on Ubuntu ``apt install libglu1-mesa libxcursor1 libxinerama1 libxft2 libxrender1 libfontconfig1``.
``scripts/onera_m6_compare.py`` prints its forces next to published ones; results are in :ref:`sec-results-adapted-m6`.
``cases/HLPW6-TC1/adapted.toml`` is the high-lift wing of the 6th High Lift Prediction Workshop with the geometry of the workshop's CAD file, made in the same way by ``scripts/hlpw6_tc1_meshes.py``;
``scripts/hlpw6_tc1_compare.py`` prints its forces next to the submissions to the workshop.

**Remeshers.** Neither is on PyPI. *Tucanos* (https://github.com/tucanos/tucanos, LGPL-2.1) needs Rust: ``pip install ./pytucanos`` in a clone. *refine*
(https://github.com/nasa/refine, Apache-2.0) is the program ``ref``; ``refine_command`` gives its path if it is not on the ``PATH``.
Both run on the host.

**Remeshing on several cores.** Remeshing takes about 2 minutes per million cells on one core, more than the flow on a GPU may take. ``remesh_parts = 8`` divides the mesh into 8 parts for Tucanos,
remeshes them at the same time, and then the zones between them in the same way. This needs Tucanos built with METIS: ``apt install libmetis-dev clang``, then
``pip install -C metis=true ./pytucanos`` in the clone. Without METIS the parts are cut along the boundary layer, more than half of all nodes lie in the zones between them, and little time is
saved; the loop prints a warning. Measured on 400,000 cells of the ONERA M6 wing on 4 cores: 92 s with one part, 29 s with 8, the same quality of the cells and the same number of them.
From 0.8 to 1.5 million cells with 8 parts on 2 cores it took 220 s and at most 1.25 GB of the host's memory, 0.4 GB more per million cells. At this rate 25 million cells need about 11 GB and, on 8 cores,
15 minutes. Use as many parts as there are cores; small meshes are divided into fewer, of at least 5,000 nodes each.

**Output**, in the output directory of the case:

* ``cycle_00``, ``cycle_01``, ...: per mesh, the mesh ``<name>.lb8.ugrid`` and the files of ``rans-warp run``;
* ``<name>_adaptation.csv``: one line per mesh with nodes, cells, steps, residual, CL, CD, CM, times and the distances
  of the wall nodes and faces from the geometry;
* ``<name>_adaptation.json``: the state of the loop for ``--resume``.

**Going on with one of the meshes**, for example with a restart or the adjoint: name it in ``[mesh] file`` of a copy of the case, with
``reorder = "none"``. The meshes are stored in the order of the restart files; ``"rcm"`` would number them again, and the restart file is then refused.

**Interrupted or extended loops.** ``--resume`` repeats the run that was interrupted from its start and goes on; the result is the same as without
the interruption. It also continues a finished loop when sizes were added to the end of ``cells``, and one that ended at a flow that did not converge, with other
settings in ``[solver]``. Without ``--resume`` the loop starts again and overwrites the files.

**Next angle of attack.** ``--start FILE`` begins with the last mesh and solution of another finished or unfinished loop, given by its ``<name>_adaptation.json``, instead of the mesh of the case and the free stream. The two
cases need the same markers and different output directories. The first flow is then computed on that mesh, and the first size in ``cells`` is that of the second mesh, so start with a size near the last one of the loop before.
The first CFL number is ``restart_cfl``. Set ``cfl_growth_max = 1.5``: the residual of the new free stream at the far field disappears in a few steps, and by default the CFL number rises as much as the residual falls. From 10 to 15 degrees on
the high-lift wing (65,000 nodes) it went from 10 to 1000 in five steps, the limiter cut the sixth to nothing, and the run needed 26 steps more to reach the same forces. Starting from the angle before saves the small meshes, and near stall it can decide which flow the run finds.

The exit status is 0 if all flows converged, 1 if one did not and 2 for errors. The steps are described in :doc:`../theory_manual/adaptation`, results in
:ref:`sec-results-adaptation-loop`.

Gradients of the force coefficients
-----------------------------------

.. code-block:: bash

   rans-warp adjoint cases/onera_m6/turb_hexa.toml

solves the discrete adjoint of every coefficient in ``[adjoint]`` about the state in the case's restart
file (``--state FILE`` for another one) and prints the gradients with respect to free-stream parameters
(:doc:`../theory_manual/adjoint`):

.. code-block:: toml

   [adjoint]
   coefficients = ["CL", "CD", "CM"]    # also CY, and CL_pressure, CL_viscous, CD_pressure, CD_viscous
   parameters = ["alpha", "mach"]       # also beta, reynolds
   shape = false                        # gradients in the wall shape too
   linear_tol = 1e-8
   linear_restart = 200                 # Krylov vectors kept (one nodal array each)
   linear_maxiter = 2000
   preconditioner = "iluk"
   ilu_fill = 1
   ilu_precision = "double"             # "single": half the memory of the factors

``--coefficients CD,CL`` and ``--parameters alpha`` override the lists. Each coefficient takes one linear
solve; parameters cost two residual evaluations each. ``turbulence_scale``, ``schwarz_overlap`` and
``[parallel]`` apply as in the flow solver. The exit status is 0 if all linear solves
converged, 1 if not and 2 for an invalid case or state. Output:

``<name>_adjoint.vtu``, ``<name>_adjoint_walls.vtp``
   The adjoint fields ``adjoint_<C>_mass``, ``_momentum``, ``_energy`` and ``_sa`` (RANS): the change of
   coefficient ``C`` per unit source in that equation.
   With ``shape = true`` or ``--shape`` the wall file also holds the gradients in the wall shape
   (:doc:`../theory_manual/mesh_derivatives`). ``sensitivity_<C>`` is the one to plot: the change of the coefficient per
   unit of wall area moved into the flow by a unit length. ``shape_<C>`` is the derivative in the
   displacement vector of each wall node. The free-stream parameters and the reference area and length are held fixed.
``<name>_adjoint.json``
   Coefficients, gradients (angles per degree, the Reynolds number in the unit of ``[flow] reynolds``), the
   estimated change up to convergence and the linear iterations.

Converge the flow deeply first. The column "to convergence" estimates how much each
coefficient would still change. If a linear solve does not converge, try ``ilu_fill = 2``, a larger
``linear_restart`` or, on partitions, ``schwarz_overlap = 2``.

Response to small oscillations
------------------------------

.. code-block:: bash

   rans-warp lfd cases/onera_m6/turb_hexa.toml --modes pitch --frequencies 0,0.05,0.1

computes the unsteady loads in small harmonic motion about the converged state in the case's restart file (``--state FILE`` for another one)
from complex linear solves (:doc:`../theory_manual/lfd`). The section ``[lfd]``:

.. code-block:: toml

   [lfd]
   modes = ["pitch", "plunge"]
   reduced_frequencies = [0.0, 0.1, 0.2]    # k = omega c / (2 U), c = [reference] length; 0: steady derivatives
   coefficients = ["CL", "CD", "CM"]        # as in [adjoint]
   pitch_center = [0.25, 0.0, 0.0]          # default: [reference] moment_center
   mesh_motion = "rigid"                    # the whole mesh moves; "deforming": the far field stays at rest
   shift = 1.0                              # the preconditioner factorizes J + shift omega M
   linear_tol = 1e-8                        # linear_restart, linear_maxiter, preconditioner, ilu_fill, ilu_precision as in [adjoint]

``pitch`` turns the body about the :math:`y` axis, nose up, and gives loads per radian. ``plunge`` moves it along :math:`+z`, per
reference length. A coefficient :math:`\hat C` means :math:`C(t)=C_0+\operatorname{Re}(\hat C\,a\,e^{i\omega t})` for the motion
:math:`\operatorname{Re}(a\,e^{i\omega t})`: the real part is in phase with the displacement, and a positive imaginary part is ahead of it. The moment center moves with
the body.

The case needs the exact assembled Jacobian (``viscous_strong_residual = false``) and no rotation correction. Converge the flow deeply first. One
linear solve per mode and frequency keeps ``linear_restart`` complex vectors; list the frequencies in order, because each solve starts from the
previous one. The exit status is 0 if all linear solves converged, 1 if not and 2 for an invalid case or state. Output:

``<name>_lfd.json``
   Steady coefficients, the complex responses as ``[real, imaginary]`` and the linear iterations.
``<name>_lfd_walls.vtp``
   The complex pressure coefficient at the walls, ``cp_<mode>_<number of the frequency>_re`` and ``_im``, per unit amplitude and at the moving nodes.

For the modes of a structure see the next section. For other motions use :class:`~rans_warp.solver.lfd.HarmonicFlow` with a
:class:`~rans_warp.solver.lfd.Mode` from any displacement of the nodes.

Flutter
-------

.. code-block:: bash

   rans-warp run cases/agard445/case.toml       # steady flow
   rans-warp gaf cases/agard445/case.toml       # generalized aerodynamic forces of the structural modes
   rans-warp flutter cases/agard445/case.toml   # p-k solution, seconds on a CPU

The method is described in :doc:`../theory_manual/aeroelasticity`. The structure is a JSON file with the motions and their masses and frequencies; the
format is in :mod:`rans_warp.aeroelastic.structure`, and ``cases/agard445/structure.json`` (mode shapes at points) and
``cases/bscw/structure.json`` (rigid wing on springs) are examples. The case file gets two sections:

.. code-block:: toml

   [aeroelastic]
   structure = "structure.json"             # inch, pound-force, second: any consistent units
   grid_unit = 21.96                        # length units of the structure per grid unit
   origin = [0.0, 0.0, 0.0]                 # grid coordinates of the origin of the structure
   transfer = "plate"                       # points in one plane; "volume": points that are not
   reduced_frequencies = [0.0, 0.05, 0.1, 0.15, 0.2]   # k = omega c / (2 V), c = [reference] length

   [flutter]
   density = 9.2908e-9                      # held fixed; or velocity = ...
   dynamic_pressures = [0.02, 1.5]          # range of the sweep
   points = 75                              # values in the output

The axes of the structure and the grid are parallel, and the walls that move are the markers of ``[reference]``. The structure must belong to these
walls: half of an airplane with a symmetry plane, or a section of the width of a quasi-2-D mesh. The linear solver takes its options from ``[lfd]``.

The reduced frequencies should enclose that of the flutter point, with a spacing that resolves the change of the forces; a warning says if they do not.
Above the largest one its forces are used. With the density held fixed, the reduced frequency of every mode grows without bound as the speed goes to zero, so
a mode with negative damping at the largest computed frequency appears unstable from zero dynamic pressure; add higher frequencies before believing it.
The steady flow must be converged: ``gaf`` and ``flutter`` warn if its residual is above 1e-3 of the initial one.
``gaf`` takes one linear solve per motion and frequency. ``flutter`` can be repeated with other
masses, frequencies, densities or a subset of the frequencies without a new flow solution. The exit status of ``gaf`` is 0 if all linear solves
converged and 1 if not; both commands return 2 for an invalid input. Output:

``<name>_modes.vtp``
   The motions of the walls. **Look at them first**: a wrong ``grid_unit`` or ``origin`` shows here.
``<name>_gaf.json``
   The matrices :math:`Q_{ij}(k)` per unit dynamic pressure, in the units of the structure, and the forces of the steady flow. Written after every frequency.
``<name>_flutter.csv``
   Frequency (cycles per unit time) and damping :math:`g=2\operatorname{Re}p/\operatorname{Im}p` of every root over the dynamic pressure, positive
   when unstable.
``<name>_flutter.json``
   Flutter and divergence points with their shapes, and warnings.

Optimizing a shape
------------------

.. code-block:: bash

   python scripts/download_airfoils.py                   # the SU2 tutorial grids, extruded
   rans-warp run cases/naca0012/case.toml                # the flow of the undeformed shape
   rans-warp design cases/naca0012/case.toml

changes the walls to minimize a force coefficient (:doc:`../theory_manual/design`). It starts from the converged state
in the case's restart file (``--state FILE`` for another one). The section ``[design]``:

.. code-block:: toml

   [design]
   objective = "CD"                     # coefficient to minimize
   alpha = [0.0, 5.0]                   # limits in degrees; without it the angle of attack is fixed
   markers = ["AIRFOIL"]                # walls that change (default: those of the forces); other walls stay
   optimizer = "sqp"                    # or "ipopt" (conda install -c conda-forge cyipopt)
   max_iterations = 30
   trust_radius = 0.2                   # largest change per design, relative to the limits of the variables; transonic RANS: 0.04
   flow_tol = 1e-8                      # residual of every flow, relative to the first of the starting run

   [design.ffd]
   points = [10, 1, 2]                  # control points along x, y, z; 1 along y for an airfoil
   shape_limit = 0.03                   # largest displacement of a control point, in local chords
   twist_limit = 0.0                    # above 0: twist of the span stations but the first, in degrees
   margin = 0.1                         # height of the box above and below the wall, relative to the thickness
   # root = { y = 0.0, x = [0.0, 0.81], z = [-0.05, 0.05] }     # explicit box, together with tip

   [design.constraints]                 # a number or "baseline" (the value at the start): equality
   CL = "baseline"
   CM = { min = -0.10 }                 # min, max or both
   volume = { min = 1.0 }               # relative to the start
   thickness = { min = 0.9, chord = [0.1, 0.35, 0.8], span = [0.5] }

``[adjoint]`` sets the linear solver for the Newton steps and the adjoints. Unlike ``rans-warp adjoint``, the command solves only for
the coefficients in the objective and the constraints. The exact Jacobian (``viscous_strong_residual = false``, no RC) is
strongly recommended: without it every design takes pseudo-time stepping. RANS cases should keep ``ft2 = true``
(:ref:`why <sec-sa-slope-jump>`). For a moment constraint set ``moment_center`` in ``[reference]``.

Output, the first two updated after every accepted design:

``<name>_design.json``
   Variables, coefficients, constraints and control points of the start and the design. ``rans-warp design CASE --start FILE``
   continues from the design in such a file.
``<name>_design_history.csv``
   One row per trial design.
``<name>_design.cgns``, ``<name>_design_restart.h5``
   Mesh and converged state. To run the design as a case of its own, set ``[mesh] file`` to the first with ``reorder = "none"``, take
   ``alpha`` from the JSON file and ``restart`` from the second.
``<name>_design.vtu``, ``<name>_design_walls.vtp``
   The flow, with the ``displacement`` of the nodes.

The exit status is 0 if the optimizer converged, 1 if not and 2 for an invalid case or state.

Moving the mesh with a wall
---------------------------

.. code-block:: python

   from rans_warp.mesh.motion import MeshMotion, displace_mesh

   motion = MeshMotion(mesh, moving=["WING"], symmetry=["SYMMETRY"])    # all other markers stay fixed
   x = mesh.coords[motion.nodes]                                        # the wall nodes
   u = 0.0 * x
   u[:, 2] = 0.05 * x[:, 1] ** 2                                        # their displacement: bending
   new = displace_mesh(mesh, motion.displacement(u))                    # raises ValueError if cells invert

``motion.transpose(g)`` turns a gradient in all nodes into one in the wall nodes. With a discretization,
:func:`~rans_warp.solver.shape.build_motion` chooses the markers from the boundary conditions, and
:func:`~rans_warp.solver.shape.shape_gradients` gives the gradients of the coefficients from their adjoints.

Running from Python
-------------------

.. code-block:: python

   from rans_warp.config.case import load_case
   from rans_warp.solver.driver import run_case

   result = run_case(load_case("cases/onera_m6/case.toml"))
   print(result.solution.converged, result.files)

:func:`~rans_warp.solver.driver.run_case` accepts an already loaded mesh
(``mesh=...``) to skip reading the grid. Lower-level use goes through
:class:`~rans_warp.discretization.euler.EulerDiscretization` (or
:class:`~rans_warp.discretization.navier_stokes.NavierStokesDiscretization`,
:class:`~rans_warp.discretization.rans.RANSDiscretization`)
and :func:`~rans_warp.solver.ptc.solve_ptc` directly (see the tests in
``tests/validation`` for examples).

Choosing devices
----------------

.. code-block:: python

   from rans_warp import select_devices

   select_devices()            # all GPUs if present, else the CPU
   select_devices(2)           # the first two GPUs
   select_devices(["cuda:1"])  # a specific GPU
   select_devices("cpu")       # force the CPU

The CPU device works for small cases and tests; production cases target GPUs.

Running on several GPUs
-----------------------

``[parallel] partitions = N`` splits the mesh into ``N`` partitions, assigned
round-robin to the devices of ``[parallel] devices``
(:doc:`../theory_manual/parallelization`):

.. code-block:: toml

   [parallel]
   partitions = 8
   devices = "auto"          # every GPU of the node

   [solver]
   preconditioner = "ilub"   # applied on each partition (additive Schwarz)
   schwarz_overlap = 1       # node levels shared between neighbor partitions

The solver is the same PTC Newton-Krylov method with the same settings. Only
the preconditioner changes: it becomes additive Schwarz, the selected
preconditioner applied to each partition with ``schwarz_overlap`` levels of
overlap (0: block Jacobi over the partitions). It weakens as partitions get
smaller, so expect more GMRES iterations per step than in a serial run. With
one level of overlap the number of nonlinear steps was unchanged in the tests.
Partitions get the cell layers they need
(:func:`~rans_warp.solver.driver.partition_overlap`: 3 for viscous runs, at least
``schwarz_overlap + 1``). More partitions than devices is allowed (several
per GPU), and with ``devices = "cpu"`` the partitioned solver runs on the CPU.
Output files, forces, restart files and the history are the same as for a
serial run, on the global mesh (restart files are interchangeable between
serial and partitioned runs). ``scripts/gpu_scaling.py`` compares a case on several
GPU counts (:doc:`../developer_guide/testing`). Implicit residual smoothing
(``irs_coefficient``) is not available on partitions.

Other commands
--------------

.. code-block:: bash

   rans-warp mesh-info grid.cgns        # sizes, markers, orientation and boundary checks
   rans-warp convert grid.su2 grid.cgns # convert between CGNS, SU2, UGRID and VTK
   rans-warp devices                    # list Warp devices

See :doc:`input_output` for the mesh formats.
