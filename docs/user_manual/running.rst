Running a case
==============

.. admonition:: Status

   Planned. The command-line interface and case file arrive with the first
   flow solver (milestone M3). This page describes the intended usage and
   will be updated as features land.

Choosing devices
----------------

Device selection is already available through
:func:`rans_warp.runtime.select_devices`:

.. code-block:: python

   from rans_warp import select_devices

   select_devices()            # all GPUs if present, else the CPU
   select_devices(2)           # the first two GPUs
   select_devices(["cuda:1"])  # a specific GPU
   select_devices("cpu")       # force the CPU

Command line
------------

Available now (see :doc:`input_output`):

.. code-block:: bash

   rans-warp mesh-info grid.cgns        # sizes, markers, orientation and boundary checks
   rans-warp convert grid.su2 grid.cgns # convert between CGNS, SU2 and VTK
   rans-warp devices                    # list Warp devices

Planned:

.. code-block:: bash

   rans-warp run case.toml              # run a case

Planned case file
-----------------

Cases will be described in a TOML file, for example:

.. code-block:: toml

   [mesh]
   file = "crm_wb_medium.cgns"
   length_unit = "inch"

   [freestream]
   mach = 0.85
   reynolds = 5.0e6          # per reference length
   reference_length = 275.8
   alpha = 2.5
   temperature = 310.93      # K

   [model]
   turbulence = "SA-neg-QCR2000"

   [boundary_conditions]
   wing = "no_slip_adiabatic"
   fuselage = "no_slip_adiabatic"
   symmetry = "symmetry"
   farfield = "farfield"

   [solver]
   cfl_min = 10.0
   cfl_max = 1.0e6
   max_iterations = 500

   [devices]
   use = "auto"

   [output]
   directory = "results"
