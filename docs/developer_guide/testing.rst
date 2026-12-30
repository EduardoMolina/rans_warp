Testing
=======

Every implementation comes with tests. The suite uses ``pytest`` and lives in
``tests/``, mirroring the package layout.

Running
-------

.. code-block:: bash

   make test                 # everything that can run here (GPU tests auto-skip)
   make test-fast            # excludes tests marked slow/validation
   make test-gpu             # only tests marked gpu or multigpu (on a GPU machine)
   python -m pytest tests/test_runtime.py -k peer -v

Markers
-------

``gpu``
   Needs at least one CUDA device; skipped automatically otherwise.
``multigpu``
   Needs at least two CUDA devices; skipped automatically otherwise.
``slow``
   Long-running (grid-convergence studies, large meshes).
``validation``
   Comparison with reference data (TMR, workshop data); run on demand.

Fixtures
--------

``device``
   Parametrized over the CPU and every CUDA device present, so kernel tests
   run on every available device.
``cpu_device``
   The Warp CPU device, or the device named by ``RANS_WARP_TEST_DEVICE``.

Kinds of tests
--------------

* **Unit tests** for each function and class.
* **Exactness tests**: shape functions, quadrature rules and discrete
  operators reproduce what they should exactly (polynomials, volumes).
* **Linearization tests**: every hand-derived Jacobian is compared with
  finite differences, and every residual kernel differentiated by Warp's
  reverse mode is compared with the assembled Jacobian and with finite
  differences (``tests/discretization/test_linearization.py``; see
  :ref:`sec-warp-reverse-mode` for why this is required).
* **Cross-checks with warp.fem** on pure tetrahedral and hexahedral meshes.
* **Order of accuracy**: method of manufactured solutions, expecting
  :math:`O(h^2)` in space and :math:`O(\Delta t^2)` in time.
* **Partition consistency**: a partitioned run (several partitions on one
  device) equals the serial run to round-off.
* **Documentation completeness**: ``tests/test_docstrings.py`` fails when a
  public module, class, function or method has no docstring.

Verification scripts
--------------------

Studies too long for the test suite live in ``scripts/`` and write their
results into ``docs/verification`` (data and figures), from which the
documentation is built. The tests check each study on two small meshes
(and, under the ``slow`` marker, on three).

.. code-block:: bash

   python scripts/verify_scalar_supg.py              # M2 MMS study, writes CSV and figures
   python scripts/verify_scalar_supg.py --plot-only  # redraw figures from the CSV
   python scripts/verify_euler_mms.py                # M3 Euler MMS study (with and without shock capturing)
   python scripts/plot_onera_m6.py                   # ONERA M6 Cp sections (after rans-warp run)
   python scripts/adaptation_check.py plate          # M17, M18 adaptation loop: plate or wedge (needs Tucanos or refine)

Plotting needs ``matplotlib`` (``pip install -e ".[docs]"``).

The tests of the remeshers (``tests/adaptation``) are skipped where Tucanos or refine is not installed. refine is found as ``ref`` on the ``PATH`` or
at the path in the environment variable ``RANS_WARP_REF``.

GPU machines
------------

The development machine (macOS) runs Warp on the CPU only. GPU and multi-GPU
tests run on a separate Linux GPU machine (AWS) with the same command; tests
marked ``gpu``/``multigpu`` then execute instead of being skipped.

CUDA reports an illegal memory access (error 700) late, and it breaks the
device for the rest of the process: only the *first* failing test counts, and
later "failed to allocate" errors are consequences. Rerun that test alone with
``CUDA_LAUNCH_BLOCKING=1`` to see the call at fault.

Most discretization and solver tests use the ``cpu_device`` fixture. Set
``RANS_WARP_TEST_DEVICE`` to run them on a GPU instead:

.. code-block:: bash

   RANS_WARP_TEST_DEVICE=cuda:0 python -m pytest -m "not slow"

``scripts/gpu_check.py`` compares a GPU with the CPU device and times it. It
writes ``results/gpu_check/gpu_check.json``; every item records its own
error, so one failure does not stop the run. Its stages (``--stages``):

* ``info`` and ``bench``: Warp, CUDA and device properties; FP64 and FP32
  throughput and memory bandwidth (the FP64/FP32 ratio is 1/64 on an L40S).
* ``consistency``: coefficients, residual, Jacobian, time scale and wall
  distance of every discretization (both variable sets, both shock-capturing
  methods, every cell type) against the CPU, and the run-to-run spread of
  the atomic sums on the GPU.
* ``linalg``: setup time, GMRES iterations and time of every preconditioner
  on one RANS Newton system.
* ``ptc``: complete Euler and RANS manufactured-solution solves on both
  devices.
* ``cases``: the DPW-8 OAT15A (Levels 1-3) and W1 cases on the GPU, with the
  time per phase (coefficients, residual, Jacobian, preconditioner setup,
  GMRES) and the force coefficients against the CPU reference values
  (``--cpu-baseline`` repeats them on the CPU). The grids are not in git.

.. code-block:: bash

   python scripts/gpu_check.py --quick --stages info,bench,consistency   # minutes
   python scripts/gpu_check.py                                            # everything

``scripts/bench_kernels.py`` times the building blocks of a Newton-Krylov step (residual,
matrix-free product, Jacobian, orthogonalization, ILU) on boxes of one cell type.
With ``--json`` two versions of the code can be compared:

.. code-block:: bash

   python scripts/bench_kernels.py --device cuda:0 --nodes 150000 --json after.json
   PYTHONPATH=../other_version/src python scripts/bench_kernels.py --device cuda:0 --nodes 150000 --json before.json

Multi-GPU scaling
^^^^^^^^^^^^^^^^^

``scripts/gpu_scaling.py`` runs one case on 1, 2, 4, ... GPUs (one partition
per GPU, each run in its own process) and tabulates the force coefficients
against the first run, the steps and Krylov vectors, the speedup of the solver
time, and the speedup per Krylov vector. The first step of each run, which
loads kernels and captures graphs, is not timed.

.. code-block:: bash

   python scripts/gpu_scaling.py --steps 30          # DPW-8 W1 Level 1 on 1, 2, 4 GPUs, timing only
   python scripts/gpu_scaling.py                     # all its steps: forces and timing
   python scripts/gpu_scaling.py --mesh cases/DPW8-W1/L2.cgns --steps 30
   python scripts/download_onera_m6.py --turbulent   # a small case that converges fully
   python scripts/gpu_scaling.py cases/onera_m6/turb_hexa.toml

The two speedups separate the two losses: more Krylov vectors, because the
preconditioner is weaker on more partitions, and less time saved per vector,
because of halos, communication and small partitions. Forces are judged (relative
difference 1e-4, ``--force-tol``) between runs that converged or reduced the
residual by four orders (``--judge-drop``). The W1 grids (150k nodes on Level 1,
603k on Level 2) are not in git. The ONERA M6 grid (46,417 nodes) is too small to
judge speed: the ILU triangular solves launch hundreds of small kernels per
application, whose cost hardly depends on the partition size.
Results go to ``results/gpu_scaling/<case>/`` (``scaling.md``, ``scaling.json`` and
the log of every run).

``scripts/compare_histories.py`` reads the convergence histories of finished runs and
tabulates the steps and seconds to reach each residual drop and why steps were
rejected (``--failures``: against the CFL number). Use it to compare solver settings:

.. code-block:: bash

   python scripts/compare_histories.py results/gpu_scaling/*/p4

``scripts/memory_check.py`` measures the peak memory of a case on every GPU with two nonlinear steps, one with the
assembled Jacobian and one with matrix-free products, instead of a full run:

.. code-block:: bash

   python scripts/memory_check.py cases/HLPW6-TC1/case.toml                            # the partitions of the case
   python scripts/memory_check.py cases/HLPW6-TC1/case.toml --ilu-precision single
   PYTHONPATH=../other_version/src python scripts/memory_check.py cases/HLPW6-TC1/case.toml   # another version of the code

It prints the largest use of Warp's memory pool and, for the whole card, what is in use at the end. On the CPU the turbulent ONERA M6 case
(46,417 nodes, ``ilub``, 100 stored vectors) peaks at 1.325 GB, and at 1.146 GB with ``ilu_precision = "single"``.
The HLPW-6 case above (1.1 million nodes, ``ilu0``, 100 vectors) peaks at 6.76 GB on the fullest of four L40S and at 24.4 GB on one,
and at 5.97 and 21.5 GB with single-precision factors; the whole card shows about 1 GB more (user run, 2026-12-28).

``scripts/jfnk_step_check.py`` repeats one step from a restart file with several
finite-difference steps of the JFNK products (``jfnk_epsilon``) and tabulates the true
linear residuals. Use it when JFNK linear solves fail:

.. code-block:: bash

   python scripts/jfnk_step_check.py case.toml --restart results/case_restart.h5 --cfl 985

``scripts/linear_solve_check.py`` solves :math:`J x = b` and :math:`J^T y = c` without the time
term about a converged run (exit gate of M11), for the response to the angle of attack
and for a force coefficient (``--coefficient``, default the pressure lift). Both solves give its slope;
the script prints iterations, times and the difference of the two slopes, and returns 1 if a solve
missed the tolerance:

.. code-block:: bash

   python scripts/linear_solve_check.py case.toml --restart results/case_restart.h5 --fill 0,1,2

``scripts/adjoint_check.py`` is the exit gate of M12 and of the shape gradients of M13. It compares adjoint gradients with converged runs at
nearby conditions or shapes (``twist`` in degrees, ``bump`` in reference lengths) (Newton steps without the time term from the finished run) and prints the Taylor
remainder, which must fall with the square of the step:

.. code-block:: bash

   python scripts/adjoint_check.py case.toml --state results/case_restart.h5 --steps alpha=0.002,0.001 mach=1e-4,5e-5
   python scripts/adjoint_check.py case.toml --state results/case_restart.h5 --steps twist=0.002,0.001 bump=4e-6,2e-6

``scripts/design_check.py`` is the exit gate of M14. It compares the total gradients of a ``[design]`` section, at a shape away
from the undeformed one, with central differences of converged flows, for single variables and random directions:

.. code-block:: bash

   python scripts/design_check.py cases/naca0012/case.toml --variables alpha,shape_4_0_1 --random 1
   python scripts/design_check.py CASE --design results/case_design.json --random 2

Both scripts converge the flows to round-off: their tolerance (``--drop``, ``--flow-tol``) is 1e-12 of the first residual, and
:func:`~rans_warp.solver.newton.solve_newton` accepts a residual above it if the last step did not halve it and a change of the state in its last
digit changes it by a similar amount. A looser tolerance spoils the comparison. The flows on both sides of the design then stop after the same
inexact Newton step, and their error is proportional to the step of the difference, so that smaller steps do not remove it. On RAE 2822 a
tolerance of 1e-9 left up to 1.4 % in the drag derivative of the variables whose flows stopped after one Newton step. Converged to round-off, two random
directions in all variables agree to 7e-6.

``tests/design/test_sqp.py`` compares both optimizers on a standard problem if ``cyipopt`` is installed.

``scripts/lfd_check.py`` is the exit gate of M15. It compares pitch at zero frequency with the derivative in the angle of attack, and amplitude and
phase of the loads with a BDF2 integration of the same small motion (:ref:`sec-bdf2-reference`):

.. code-block:: bash

   python scripts/lfd_check.py cases/naca0012/case.toml --frequencies 0.1 --periods 9 --steps 12      # from the steady flow
   python scripts/lfd_check.py cases/onera_m6/turb_hexa.toml --frequencies 0.1 --steps 12 --from-lfd 12   # from the predicted states

The last line says ``passed``, or ``FAILED`` with every reason. Time steps that stall on the :ref:`jump of SA without ft2 <sec-sa-slope-jump>` are accepted
below ``--stall-tol`` (1e-3) and reported.

From the steady flow the initial transient has to die out first: at a reduced frequency of 0.1, three periods are not enough (:ref:`sec-results-lfd`).

``scripts/agard_445_6.py`` is the exit gate of M16: grid, steady flow, generalized forces and flutter point of the AGARD wing 445.6 at the
Mach numbers of the experiment (:ref:`sec-results-aeroelastic`). Finished parts are used again.

.. code-block:: bash

   python scripts/agard_445_6.py --mach 0.678,0.901 --around 80 --layers 24 --span 16 --beyond 10
   python scripts/agard_445_6.py --viscous --mach 0.96,1.072,1.141 --partitions 4   # RANS, for GPUs
