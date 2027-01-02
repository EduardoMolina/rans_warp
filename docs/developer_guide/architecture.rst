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
     config/case.py        TOML case file -> validated dataclasses
     cli.py                rans-warp command (run, mesh-info, convert, devices)
     io/cgns/              CGNS/HDF5 reader and writer, ADF detection/conversion
     io/su2.py             SU2 native mesh reader/writer
     io/ugrid.py           AFLR3/UGRID mesh and FUN3D .mapbc reader/writer
     io/pyvista_io.py      PyVista/VTK output (.vtu, .vtp, .pvd)
     io/mesh_io.py         read_mesh / write_mesh / inspect_mesh
     mesh/elements.py      cell/face types, node ordering, local faces
     mesh/reference.py     P1 shape functions and quadrature rules (cells and faces)
     mesh/mesh.py          UnstructuredMesh (host) and DeviceMesh
     mesh/geometry.py      Jacobians, volumes, nodal volumes, gradients (Warp kernels)
     mesh/topology.py      exterior faces, boundary checks and orientation
     mesh/connectivity.py  Jacobian sparsity pattern, element-to-block map
     mesh/merge.py         multi-zone merging
     mesh/generators.py    analytic test meshes (all cell types, mixed; wedge ramp, bump,
                           wall clustering, flat plate)
     mesh/lines.py         geometric lines for the line-implicit preconditioners
     mesh/wall_distance.py nodal distance to no-slip walls (wp.Mesh BVH)
     mesh/partition.py     RCB / METIS partitioning, overlapping local meshes, halo lists
     physics/gas.py        ideal gas relations, gases, ratio of specific heats of the kernels, FreeStream
     physics/inviscid.py   Euler flux, Jacobians, |A_n| (wp.func)
     physics/viscous.py    ViscousGas, viscous flux and its tangent (wp.func), NumPy reference
     physics/              SA-neg                                       (planned, M6)
     discretization/scalar_supg.py  scalar advection-diffusion SUPG (M2 prototype)
     discretization/euler.py  Euler SUPG residual/Jacobian kernels, tau, YZbeta
                           shock capturing, weak boundary conditions
     discretization/navier_stokes.py  viscous terms, reconstructed viscous strong
                           residual, strong no-slip/Dirichlet rows, wall forces
     discretization/linearization.py  exact Jacobian: transposed products (reverse mode), assembled matrix
     discretization/mesh_derivatives.py  derivatives of the residual in the node positions
     discretization/unsteady.py  residual on a moving mesh, mass matrix, mesh-velocity product
     mesh/extrude.py       one layer of cells from a plane mesh (airfoils)
     mesh/motion.py        mesh motion by inverse-distance weighting, and its transpose
     linalg/bsr_tools.py   Dirichlet row replacement, matrix transpose, SciPy conversion
     linalg/reductions.py  inner product on the arrays' device
     linalg/block_vectors.py  Krylov basis: inner products and updates of all vectors in one launch
     linalg/krylov.py      flexible GMRES on one device (and warp's GMRES)
     linalg/graph.py       replay of fixed launch sequences as (CUDA) graphs
     linalg/precond/       Preconditioner factory; block ILU(0) (level-scheduled,
                           fine-grained iterative), ILU(k); line Jacobi / line Gauss-Seidel
     linalg/distributed.py halo exchange, distributed vectors/matrices, FGMRES,
                           additive-Schwarz preconditioners
     discretization/distributed.py  one serial discretization per partition
     verification/mms.py   manufactured solutions, error norms, convergence studies
     verification/euler_mms.py  Euler manufactured solution (complex-step source)
     verification/ns_mms.py     Navier-Stokes manufactured solution, Couette flow, studies
     verification/blasius.py    Blasius solution and the laminar flat-plate case
     solver/ptc.py         PTC Newton-Krylov (SER CFL, limiter, hybrid JFNK)
     solver/backend.py     PTC vector work on one device or over partitions
     solver/linearized.py  J x = b and J^T y = c without the time term (adjoint, LFD)
     solver/adjoint.py     adjoint of force coefficients, gradients in free-stream parameters
     solver/frequency.py   (J + sM) x = b with complex s, real preconditioner
     solver/lfd.py         rans-warp lfd: response to harmonic mesh motion
     solver/bdf2.py        BDF2 on a moving mesh, the reference of the LFD solver
     aeroelastic/structure.py  structural modes, matrices and their file format
     aeroelastic/transfer.py   splines from structural points to the wall, forces back
     aeroelastic/gaf.py        rans-warp gaf and flutter: generalized aerodynamic forces, output files
     aeroelastic/flutter.py    p-k flutter and divergence solver (NumPy only)
     mesh/wing.py          hexahedral grids around trapezoidal wings
     solver/shape.py       shape gradients from adjoints, marker groups of the mesh motion
     solver/newton.py      Newton's method without the time term from a nearby state
     design/ffd.py         free-form deformation box, design variables
     design/geometry.py    volume and thickness as linear functions of the variables
     design/problem.py     flow and total gradients of a design
     design/sqp.py         trust-region SQP; design/ipopt.py: the same interface to IPOPT
     design/run.py         rans-warp design: optimization of a case, output files
     solver/driver.py      run_case: mesh -> discretization -> PTC -> output files
     post/fields.py        derived fields (pressure, Mach, Cp, entropy)
     post/forces.py        force and moment coefficients, skin friction
     post/sections.py      sectional cuts of surface solutions (Cp at span stations; slat, main wing, flap)
     post/wall.py          y+ of the first node above the walls
     post/history.py       reading convergence histories
     post/raster.py        views of a surface from above and below as arrays (used by scripts/report.py)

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

Euler solver objects
--------------------

.. code-block:: text

   CaseConfig (config.case.load_case)
      |
   run_case (solver.driver) --> read_mesh --> EulerDiscretization(mesh, FreeStream, bcs, EulerSettings)
      |                                           coefficients(U) -> CellCoefficients(tau, nu, dt)
      |                                           residual(U, coeffs), jacobian(U, coeffs)
      |
   solve_ptc(disc, U0, PTCSettings) --> fgmres(A or JFNK operator, preconditioner)
      |
   flow_fields (post.fields) --> <name>.vtu, <name>_walls.vtp, <name>_history.csv, <name>_restart.h5 (io.restart)

The nonlinear solver only needs the discretization interface
(``coefficients``, ``residual``, ``jacobian``, ``nodal_time_scale``,
``volumes``, ``pattern``, ``device``, and optionally ``pseudo_time_mask``).
:class:`~rans_warp.discretization.navier_stokes.NavierStokesDiscretization`
subclasses the Euler discretization: it replaces the kernels of the volume
integrals (``_volume_residual_kernel``, ``_volume_linearization_kernel``) by kernels
that also contain the viscous terms, adds viscous boundary terms, then
overwrites the rows of strong conditions, and it fills two hooks of the base
class: the viscous coefficients of :math:`\tau_e` and of the time-step scale,
and an extra strong-residual term per quadrature point
(``CellCoefficients.strong_source``).
:class:`~rans_warp.discretization.rans.RANSDiscretization` extends it the same
way; its volume kernels also contain the SA source. With ``wall_energy =
"diffusive"`` the base class clears the energy rows of the listed nodes
(``_diffusive_nodes``) between the boundary faces and the volume integrals, and
the volume kernels add only the viscous terms and the body source there.

Design rules
------------

* **Double precision** for state, residuals and Jacobians
  (:data:`rans_warp.types.vec6d`, :data:`rans_warp.types.mat66d`).
  Only the ILU factors can be stored in single precision, to save memory on large
  grids (:data:`rans_warp.types.mat66f`, :ref:`sec-single-factors`); the
  arithmetic on them stays double.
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
