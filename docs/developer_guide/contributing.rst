Contributing rules
==================

Checklist for every new feature
-------------------------------

1. **Survey Warp first.** Look for an existing Warp or ``warp.fem`` facility
   (geometry, sparse, linear solvers, BVH, tiles, examples). Record the
   finding and the decision in :doc:`warp_usage`.
2. **Ask when in doubt** about requirements or method choices.
3. **Implement** in the right subpackage (see :doc:`architecture`), with
   devices passed in explicitly and float64 data.
4. **Test**: add tests in ``tests/`` (see :doc:`testing`). No feature is
   complete without them. New residual terms need a derivative test in
   ``tests/discretization/test_linearization.py``.
5. **Document**:

   * NumPy-style docstrings for every public module, class, function and
     method (enforced by ``tests/test_docstrings.py``); they appear in the
     :doc:`../api/index`.
   * Update the theory manual for new equations or methods and the user
     manual for new inputs or outputs.
   * Update the :doc:`roadmap` status.

6. **Check**: ``make test`` and ``make docs`` (warnings are errors) pass.

Docstring style
---------------

.. code-block:: python

   def select_devices(spec=None):
       """Choose the compute devices for a run.

       Parameters
       ----------
       spec : str, int, sequence of str or None
           Which devices to use ...

       Returns
       -------
       list of warp.context.Device
           The selected devices.

       Raises
       ------
       ValueError
           If ...
       """

Warp kernels and ``@wp.func`` functions are documented the same way.
Equations go in the theory manual and are referenced from docstrings rather
than duplicated.
