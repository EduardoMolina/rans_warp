Architecture
============

Package layout
--------------

The package uses a ``src`` layout. Modules marked *(planned)* do not exist
yet; the milestone that adds them is given in brackets.

.. code-block:: text

   src/rans_warp/
     runtime.py            Warp initialization, device selection, peer access
     types.py              vec6d / mat66d types, variable layout
     config/               case file (TOML) -> dataclasses              (planned, M3)
     cli.py                rans-warp command (mesh-info, convert, devices)
     io/cgns/              CGNS/HDF5 reader and writer, ADF detection/conversion
     io/su2.py             SU2 native mesh reader/writer
     io/pyvista_io.py      PyVista/VTK output (.vtu, .vtp, .pvd)
     io/mesh_io.py         read_mesh / write_mesh / inspect_mesh
     mesh/elements.py      cell/face types, node ordering, local faces
     mesh/reference.py     P1 shape functions and quadrature rules
     mesh/mesh.py          UnstructuredMesh (host) and DeviceMesh
     mesh/geometry.py      Jacobians, volumes, nodal volumes, gradients (Warp kernels)
     mesh/topology.py      exterior faces, boundary checks and orientation
     mesh/connectivity.py  Jacobian sparsity pattern, element-to-block map
     mesh/merge.py         multi-zone merging
     mesh/generators.py    analytic test meshes (all cell types, mixed)
     mesh/                 partitioning, wall distance, lines            (planned, M4/M6/M7)
     physics/              gas model, inviscid/viscous fluxes, SA-neg   (planned, M3/M5/M6)
     discretization/scalar_supg.py  scalar advection-diffusion SUPG (M2 prototype)
     discretization/       flow residual and Jacobian kernels, SUPG tau,
                           shock capturing, boundary conditions         (planned, M3)
     linalg/bsr_tools.py   Dirichlet row replacement, SciPy conversion
     linalg/krylov.py      GMRES on one device (wraps warp.optim.linear)
     linalg/               preconditioners, distributed vectors/operators (planned, M4/M7)
     verification/mms.py   manufactured solutions, error norms, convergence studies
     solver/               PTC, Newton, BDF2, driver                    (planned, M3/M8)
     post/                 forces, sections, monitors                   (planned, M9)

Data flow
---------

.. code-block:: text

   CGNS file --> UnstructuredMesh --> partitions (one per device)
                                         |
                    residual / Jacobian element kernels (per element type)
                                         |
                 PTC Newton step: GMRES + preconditioner (BSR 6x6 blocks)
                                         |
                       solution --> PyVista files, forces, restart

Design rules
------------

* **Double precision** for state, residuals and Jacobians
  (:data:`rans_warp.types.vec6d`, :data:`rans_warp.types.mat66d`).
  Preconditioner factors may later be stored in single precision to save
  memory on very large grids.
* **Conservative variables** :math:`(\rho, \rho\mathbf u, \rho E, \rho\tilde\nu)`.
* **Partition-aware from the start**: all mesh-level kernels act on a
  partition (owned + halo nodes, local elements). A serial run is a single
  partition, so multi-GPU support changes the driver, not the kernels.
* **Raw Warp kernels for mixed elements**: Warp's finite-element module
  (``warp.fem``) supports only all-tetrahedral or all-hexahedral meshes, so
  the flow residual and Jacobian are custom ``wp.kernel`` element loops, one
  per element type. ``warp.fem`` is used to cross-check these kernels on
  pure tetrahedral and hexahedral meshes, and for utilities
  (see :doc:`warp_usage`).
* **Fixed sparsity**: the Jacobian sparsity pattern and the element-to-block
  map are built once; Newton steps only refill values.
* **Devices come from** :mod:`rans_warp.runtime`; no other module chooses a
  device by itself.
