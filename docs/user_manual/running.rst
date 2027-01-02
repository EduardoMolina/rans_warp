Running a case
==============

.. admonition:: Status

   Steady inviscid (Euler, M3), laminar (Navier-Stokes, M5) and SA-neg RANS
   (M6) cases run with ``rans-warp run``, their adjoint gradients with
   ``rans-warp adjoint`` (M12), shape optimization with ``rans-warp design`` (M14) and the response to small oscillations with
   ``rans-warp lfd`` (M15), and flutter with ``rans-warp gaf`` and ``rans-warp flutter`` (M16). Inputs for time-accurate runs and the SA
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
25, 30 and 35 degrees. `Angle-of-attack sweeps`_ and `Reports`_ do the rest:

.. code-block:: bash

   python scripts/alpha_sweep.py cases/HLPW6-TC1/case.toml --alphas 10:35:5
   python scripts/report.py cases/HLPW6-TC1/case_a*.toml --y 10 20 32 45 60

Angle-of-attack sweeps
----------------------

``scripts/alpha_sweep.py`` runs a case at several angles of attack, one after the
other. ``--alphas`` takes angles (``10 15 20``) and ranges with both ends
(``10:35:5``); write ``--alphas=-4:10:2`` if the first one is negative.

.. code-block:: bash

   python scripts/alpha_sweep.py case.toml --alphas 0:12:2 --dry-run    # what would run, and from where
   python scripts/alpha_sweep.py case.toml --alphas 0:12:2

* Each angle gets a case file next to the given one, ``case_a2.toml``, and the
  output name ``<name>_a2`` (``a2p5`` for 2.5 and ``am4`` for -4 degrees; an angle
  that already ends the name of the case is replaced).
* Every angle starts from the final state of the angle before, at the CFL number
  ``cfl_initial`` (``--restart-cfl`` changes it), with a history of its own. The
  residual target stays relative to the first residual of the first angle. With
  ``--from-freestream`` every angle starts from the free stream.
* An angle that does not reach ``rel_tol`` is marked ``NOT CONVERGED`` and the
  sweep goes on. It stops only if a run fails (error, invalid numbers); the message
  names the log file.
* Started again with the same command, it keeps the finished angles and continues an
  interrupted one from its last restart file (set ``restart_interval``). ``--redo``
  runs all angles again.

After every angle it prints CL, CD and CM of all angles, how much each still moved
over the last 50 steps (at most the last quarter of the run), and the fall of the
residual. The same numbers are in ``<name>_sweep.csv``; each angle has a log file
``<name>_a2.log``. The exit status is 0 if all angles ran, converged or not.

Reports
-------

``scripts/report.py`` writes one HTML file per finished run, ``<name>_report.html``
in the output directory. It holds everything it needs, so it can be copied, sent or
printed to PDF from the browser.

.. code-block:: bash

   python scripts/report.py case.toml                                # one run
   python scripts/report.py case.toml --y 10 20 32                   # with Cp against x at three span stations
   python scripts/report.py case_a*.toml --y 10 20 32                # a sweep: one report per angle and a summary

A report has the conditions, settings and boundaries of the case; residuals, Krylov
vectors and CFL number over the steps; CL, CD and CM over the steps and their last
values with pressure and viscous parts; and :math:`C_p`, :math:`C_f` (magnitude) and
:math:`y^+` of the first node on the viscous walls (no-slip and wall functions), seen from above and below.
Symmetry planes, slip walls and the far field are left out. Pointing at a plot shows
its values, dragging over it zooms, and "Data" below it gives the numbers as a table
or a CSV file.

``--y`` cuts these walls at span stations, in grid units, and plots
:math:`C_p` against x as lines that follow the surface from the trailing edge around
each element (:func:`~rans_warp.post.sections.element_sections`). Slat, main wing and
flap get their own lines, told apart by the marker names (``SLAT_UPPER``,
``FLAP_COVE``, ...; a cove belongs to the element in front of it) or, if the names say
nothing, by their position from front to back. ``--element MARKER=slat`` (``main``,
``flap``, ``other``) sets the element of a marker by hand. Brackets are gray and hidden
at first.

Several cases at different angles also give ``<name>_sweep_report.html``: CL, CD and
CM against :math:`\alpha`, the drag polar, a table that links to the reports, and
:math:`C_p` of all angles together at every station. Points that did not reach the
residual target are hollow.

Only output files are read, no GPU or display is needed. Runs from before ``y_plus``
was written need their volume file ``<name>.vtu`` for it.

Output files
------------

``rans-warp run`` writes to the ``[output]`` directory:

``<name>.vtu``
   Volume solution (PyVista/VTK unstructured grid): conservative state and
   density, velocity, pressure, Mach number, pressure coefficient
   :math:`C_p = (p - p_\infty)/q_\infty` and entropy :math:`p/\rho^\gamma`
   (:func:`rans_warp.post.fields.flow_fields`).
``<name>_walls.vtp``
   All wall boundaries (slip and no slip) and symmetry planes with the same fields, for
   surface plots; the cell field ``marker`` and ``marker_names`` tell them apart.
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
   wall time, node and cell counts, Mach number, angles and Reynolds number, equations, whether the reconstructed viscous flux
   was used, and the force coefficients (total, pressure and viscous parts;
   :class:`~rans_warp.post.forces.ForceCoefficients`).

RANS runs add the volume fields ``nut`` (:math:`\tilde\nu` in units of
:math:`\nu_\infty`), ``eddy_viscosity`` (:math:`\mu_t/\mu_\infty`),
``wall_distance`` and ``y_plus``, the wall distance of the first node above each
node of a no-slip wall or wall function in wall units (zero away from the walls;
:func:`rans_warp.post.wall.wall_y_plus`, with wall functions the :math:`y^+` of the law of the wall).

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

.. _sec-using-wall-functions:

Wall functions
^^^^^^^^^^^^^^

On a grid whose first cells are thicker than the viscous sublayer, give the walls the condition ``wall_function``
instead of a no-slip condition:

.. code-block:: toml

   [boundaries]
   wing = "wall_function"              # adiabatic; RANS, steady flow
   fuselage = "wall_function"

The friction then comes from the law of the wall of the SA model at the first nodes off the wall, for any :math:`y^+`
from the sublayer to about 300 (:ref:`sec-wall-function`). Markers may be mixed; at shared nodes a no-slip wall wins.
At the end of a run the log shows the range of :math:`y^+`,

.. code-block:: text

   wall function y+: min 12.3  median 87.4  max 164

and the output files hold ``y_plus`` next to ``skin_friction`` on the walls. If the largest values exceed about 300,
refine the grid near the wall. Restart files and all solver settings work as with no-slip walls, and so do ``rans-warp adjoint`` and
``rans-warp design``. ``rans-warp lfd``, ``gaf`` and ``flutter`` do not accept wall functions.

``scripts/onera_m6_rans.py`` is an example with its own grids: the ONERA M6 wing at the conditions of the NASA Turbulence
Modeling Resource (``cases/onera_m6/wall_function.toml``). It generates hexahedral grids for any nominal :math:`y^+`, runs them
with the wall function or, below :math:`y^+ = 5`, with a no-slip wall, and prints the forces next to those of other codes:

.. code-block:: bash

   python scripts/onera_m6_rans.py --size coarse --y-plus 50              # 0.09 million nodes
   python scripts/onera_m6_rans.py --size medium --y-plus 1 50 100 --device cuda:0
   python scripts/onera_m6_rans.py --size coarse --y-plus 50 --grid-only  # the grid of the case file

The nominal :math:`y^+` assumes a friction coefficient of 0.003 at the root chord. The median found in the flow is about half
of it (9 to 56, median 25, for a nominal 50 on the ``coarse`` grid), so ask for 100 to get about 50.

Results on the ``coarse`` grids are in :ref:`sec-results-m6-wall-function`. The ``medium`` grids have 0.59 (:math:`y^+ = 50`) and 0.79 million nodes (:math:`y^+ = 1`). Finished runs are kept in
``cases/onera_m6/output`` and not repeated. The tip is rounded (``tip="round"`` of :func:`~rans_warp.mesh.wing.viscous_wing_mesh`),
as on the wing of the experiment; with a flat tip, the ``coarse`` cases at :math:`y^+ = 50` did not converge.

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
   ``markers`` listed here; by default over the viscous walls (no-slip and wall functions), or over the
   slip walls when there are none (Euler runs). Symmetry planes
   (slip walls of a viscous half model) are therefore left out, as their
   pressure would otherwise enter the side force ``CY``.
``[boundaries]``
   One entry per mesh marker: ``farfield``, ``slip_wall`` (also symmetry
   planes), ``supersonic_inflow``, ``supersonic_outflow`` or
   ``pressure_outlet`` (subsonic outflow at the free-stream static pressure,
   recommended where boundary layers or wakes leave the domain); in viscous runs
   also ``no_slip_adiabatic``, ``no_slip_isothermal`` and ``dirichlet`` (all
   variables fixed to the boundary state, for verification), and in steady RANS runs
   ``wall_function`` (see :ref:`sec-using-wall-functions`). Markers not
   listed take their condition from the CGNS ``BCType_t``
   (:data:`~rans_warp.discretization.euler.CGNS_BC_KINDS`; in viscous runs
   :data:`~rans_warp.discretization.navier_stokes.NS_CGNS_BC_KINDS`, where the
   ``BCWall*`` types are no-slip walls). UGRID markers take
   it from the FUN3D number in the ``.mapbc`` file. SU2 markers have no type, so
   they must all be listed. ``rans-warp mesh-info`` lists the markers of a grid.
``[walls.<marker>]``
   Optional values of a viscous wall: ``temperature``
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
          for about twice the memory of the factors on hexahedra),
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
