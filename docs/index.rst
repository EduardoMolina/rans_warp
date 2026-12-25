rans_warp
=========

**rans_warp** is a compressible Reynolds-averaged Navier-Stokes (RANS) and
unsteady RANS (URANS) solver written in Python on top of
`NVIDIA Warp <https://nvidia.github.io/warp/>`_. It runs on a single node with
one or more GPUs.

.. list-table:: Method summary
   :widths: 35 65
   :header-rows: 0

   * - Discretization
     - Node-centered continuous finite elements (NCFE) on mixed meshes
       (tetrahedra, pyramids, prisms, hexahedra)
   * - Basis functions
     - Linear (P1), second-order accurate in space
   * - Stabilization
     - Streamwise Upwind Petrov-Galerkin (SUPG) + shock capturing
   * - Turbulence model
     - Spalart-Allmaras, negative variant (SA-neg) with rotation/curvature
       (RC), QCR2000 and compressibility corrections
   * - Time stepping
     - Implicit BDF2, second-order accurate in time
   * - Nonlinear solver
     - Pseudo-transient continuation (PTC) Newton-Krylov
   * - Linear solver
     - Preconditioned GMRES (block Jacobi, block ILU, line-implicit)
   * - Input / output
     - CGNS grids (HDF5; ADF via conversion) SU2 or UGRID meshes / PyVista (VTK) files

Target applications are the 8th AIAA Drag Prediction Workshop (DPW-8) and the
6th AIAA High Lift Prediction Workshop (HLPW-6).

.. note::

   The code is under active development. Each page states which parts are
   implemented and which are planned; see the :doc:`developer_guide/roadmap`.

.. toctree::
   :maxdepth: 2
   :caption: User manual

   user_manual/index

.. toctree::
   :maxdepth: 2
   :caption: Theory manual

   theory_manual/index

.. toctree::
   :maxdepth: 2
   :caption: Developer guide

   developer_guide/index

.. toctree::
   :maxdepth: 2
   :caption: Verification & validation

   verification/index

.. toctree::
   :maxdepth: 2
   :caption: API reference

   api/index

.. toctree::
   :maxdepth: 1
   :caption: Back matter

   bibliography
