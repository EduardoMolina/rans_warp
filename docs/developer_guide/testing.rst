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
   The Warp CPU device.

Kinds of tests
--------------

* **Unit tests** for each function and class.
* **Exactness tests**: shape functions, quadrature rules and discrete
  operators reproduce what they should exactly (polynomials, volumes).
* **Linearization tests**: every hand-derived Jacobian is compared with
  finite differences.
* **Cross-checks with warp.fem** on pure tetrahedral and hexahedral meshes.
* **Order of accuracy**: method of manufactured solutions, expecting
  :math:`O(h^2)` in space and :math:`O(\Delta t^2)` in time.
* **Partition consistency**: a partitioned run (several partitions on one
  device) equals the serial run to round-off.
* **Documentation completeness**: ``tests/test_docstrings.py`` fails when a
  public module, class, function or method has no docstring.

GPU machines
------------

The development machine (macOS) runs Warp on the CPU only. GPU and multi-GPU
tests run on a separate Linux GPU machine (AWS) with the same command; tests
marked ``gpu``/``multigpu`` then execute instead of being skipped.
