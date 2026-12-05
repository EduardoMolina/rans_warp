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
     io/cgns/              CGNS/HDF5 reader, ADF conversion             (planned, M1)
     io/pyvista_writer.py  VTK output through PyVista                   (planned, M1)
     mesh/                 mixed-element mesh, reference elements,
                           geometry, connectivity, partitioning,
                           wall distance, lines                         (planned, M1/M4/M6/M7)
     physics/              gas model, inviscid/viscous fluxes, SA-neg   (planned, M3/M5/M6)
     discretization/       residual and Jacobian kernels, SUPG tau,
                           shock capturing, boundary conditions         (planned, M2/M3)
     linalg/               BSR tools, Krylov solvers, preconditioners,
                           distributed vectors/operators                (planned, M2/M4/M7)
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
