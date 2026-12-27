Installation
============

Requirements
------------

* Python 3.11 or newer (developed with 3.14).
* `NVIDIA Warp <https://nvidia.github.io/warp/>`_ 1.19 or newer
  (``warp-lang`` package).
* NumPy, SciPy, h5py, PyVista (with VTK).
* For GPU runs: Linux with one or more NVIDIA GPUs and a recent driver.
  On macOS Warp runs on the CPU only, which is enough for development and
  for the test suite but not for production cases.

Optional:

* ``pytest`` to run the tests.
* ``sphinx``, ``pydata-sphinx-theme`` and ``sphinxcontrib-bibtex`` to build
  this documentation.
* ``pymetis`` for graph-based mesh partitioning on several GPUs.
* ``cyipopt`` for ``optimizer = "ipopt"`` in shape design: ``conda install -c conda-forge cyipopt`` (PyPI has no wheels).
  The default optimizer needs nothing extra.
* The CGNS library tools (``adf2hdf``) to read CGNS files stored in the older
  ADF format, e.g. ``conda install -c conda-forge cgns``.

Installing in a conda environment
---------------------------------

.. code-block:: bash

   conda activate pyvista            # or any environment with the requirements
   cd rans_warp
   pip install -e ".[test,docs]"     # editable install with test and docs extras

Checking the installation
-------------------------

.. code-block:: python

   import rans_warp
   print(rans_warp.__version__)
   print(rans_warp.runtime_info().summary())

This prints the Warp version and every device Warp can use, for example
on a 4-GPU node::

   Warp 1.19.0 (CUDA available: True)
     cpu      x86_64
     cuda:0   NVIDIA A100-SXM4-80GB  sm_80  108 SMs  79.2 GiB
     ...
     peer access (row can access column):
       cuda:0  Y Y Y Y
       ...

Then run the tests (GPU tests are skipped automatically on machines without
GPUs):

.. code-block:: bash

   make test
