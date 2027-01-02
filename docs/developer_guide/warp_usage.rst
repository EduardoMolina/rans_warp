Warp usage notes
================

Project rule: **before implementing a feature, examine what Warp and
``warp.fem`` already provide**, reuse it when it fits, and record the
findings here, including why a Warp feature is *not* used. Version surveyed:
Warp 1.19.0. Paths are relative to the installed ``warp`` package; the public
modules (``warp.fem``, ``warp.sparse``, ``warp.optim.linear``) re-export code
from ``warp/_src/``.

Devices and runtime (M0)
------------------------

* ``wp.get_devices()``, ``wp.get_cuda_devices()``,
  ``wp.get_cuda_device_count()``, ``wp.is_cuda_available()``.
* ``wp.is_peer_access_supported`` / ``wp.set_peer_access_enabled`` for direct
  GPU-to-GPU copies; ``wp.is_mempool_access_supported`` /
  ``wp.set_mempool_access_enabled`` for memory-pool access.
* On macOS Warp is CPU-only, with a single ``"cpu"`` device: ``"cpu:1"``
  does not exist and stream APIs raise on the CPU. Several partitions are
  therefore mapped onto the same device to test multi-device logic.
* Messages (start-up banner, "Module ... load" timings) are controlled by
  ``wp.config.log_level`` (``wp.LOG_WARNING`` silences them); the older
  ``wp.config.quiet`` flag no longer has any effect in 1.19.
* Warp 1.19 has no predefined length-6 vector or 6x6 matrix: they are built
  with ``wp.types.vector(length=6, dtype=wp.float64)`` and
  ``wp.types.matrix(shape=(6, 6), dtype=wp.float64)``
  (:mod:`rans_warp.types`), and work in kernels (tested).

Used by: :mod:`rans_warp.runtime`, :mod:`rans_warp.types`.

warp.fem: geometry and spaces
-----------------------------

* 3D volume geometries: ``Tetmesh``, ``Hexmesh``, ``Grid3D``, ``Nanogrid``,
  ``AdaptiveNanogrid``. The element enum
  (``_src/fem/geometry/element.py``) is closed: **no prism, pyramid or mixed
  meshes**. A custom geometry would also need a custom space topology, basis
  space and quadrature, all built on internal APIs.
* ``Tetmesh(tet_vertex_indices, positions)``; passing ``vec3d`` positions gives
  a float64 geometry. P1 node index equals mesh vertex index.
* ``fem.BoundarySides`` + ``fem.Subdomain(element_mask=...)`` select boundary
  face groups.
* Spaces accept any vector dtype, e.g. length 6; ``fem.grad`` of a
  length-6 field is a 6x3 matrix.
* ``fem.integrate(..., assembly="nodal")`` gives lumped (diagonal) mass
  matrices.

**Decision**: the flow residual and Jacobian on mixed meshes use our own
kernels; ``warp.fem`` is used to cross-check them on pure tetrahedral and
hexahedral meshes (M2).

warp.fem: assembly
------------------

* Bilinear forms evaluate the integrand once per (test dof, trial dof) pair,
  so 6x6 flux Jacobians and :math:`\tau` would be recomputed at least 36 times
  per quadrature point; there is no per-element matrix API.
* Reverse-mode autodiff only (``wp.Tape``); no forward mode or Jacobian-vector
  products; bilinear forms are not differentiable.
* ``fem.project_linear_system`` rebuilds the matrix pattern on every call; a
  row-masking kernel is cheaper inside Newton.

**Decision**: hand-linearized element Jacobians verified against finite
differences; FD Jacobian-vector products for the JFNK option.

Sparse matrices: warp.sparse
----------------------------

* ``BsrMatrix`` with 6x6 float64 blocks; ``bsr_mv``, ``bsr_get_diag``,
  ``bsr_axpy``.
* Pattern reuse: ``bsr_set_from_triplets(..., build_mapping=True)`` returns a
  triplet map; ``bsr_set_from_mapped_values`` then refills values without
  symbolic work.

Linear solvers: warp.optim.linear
---------------------------------

* ``gmres`` (restarted, right preconditioning), ``bicgstab``, ``cg``, ``cr``;
  ``LinearOperator`` wraps any matrix-vector routine.
* ``preconditioner(A, "block_jacobi_direct")`` inverts non-symmetric diagonal
  blocks of any size with QR.
* **Missing**: ILU, Gauss-Seidel, AMG, line solvers; ``wp.inverse`` handles
  only up to 4x4 (use ``warp.fem.linalg.inverse_qr`` for 6x6).
* All solver vectors live on one device.

**Decision**: use Warp's GMRES and block Jacobi on one device; write block
ILU, line-implicit preconditioners and a distributed GMRES ourselves.

Multi-GPU
---------

``examples/fem/example_diffusion_mgpu.py`` assembles partial matrices per GPU
(``fem.LinearGeometryPartition``) but performs all Krylov work on one GPU, and
GPUs run one after another. It is a reference for ``wp.copy`` between
devices, ``wp.ScopedDevice``, ``wp.ScopedStream``, ``wp.wait_stream`` and
``wp.ScopedMempool``, not a design to copy.

Survey for M7 (Warp 1.20.1):

* ``wp.copy(dest, src, stream=...)`` copies between any two devices. Without
  ``stream`` it uses the current stream of the destination (CUDA) device, so a
  copy must be ordered after the kernel that filled the source buffer on the
  other GPU: the halo exchange makes the receiving stream wait for the sending
  one (``Stream.wait_stream``), copies on the receiving stream, and makes the
  sending stream wait for the copy before reusing the buffer.
  ``wp.synchronize_device`` orders copies that involve the CPU device (no
  streams there).
* Kernels with ``wp.array(dtype=typing.Any)`` arguments are generic: one
  pack/unpack kernel serves ``vec6d`` and ``float64`` arrays.
* A generic kernel gets an instance for new argument types at its first launch, and
  Warp then compiles its whole module again. Kernels on stored ILU factors (single or
  double precision) are therefore instantiated with ``wp.overload`` before
  the first launch (``block_overloads`` in :mod:`rans_warp.linalg.precond.staged`).
  Launching the generic kernel also searches for the instance every time: about 40
  µs per launch instead of 15 (CPU device). The level-scheduled solves,
  with thousands of small launches, launch the instances that ``wp.overload``
  returns; with the generic kernels they took 65 % longer.
* One-dimensional slices (``a[:n]``) are views without copies, accepted by
  kernels, ``array_inner`` and our preconditioner operators: the owned values
  and the level prefixes of a local array are used in place.
* ``warp.utils.array_inner(a, b, out=...)`` writes the partial sum to a device
  array without a host synchronization, so the partial inner products of all
  partitions are launched before any is read.
* ``array_inner`` calls a native routine that runs in the *current* CUDA
  context. Warp 1.20 makes the arrays' device current first; Warp 1.19 does
  not, and an inner product of arrays on another GPU is then an illegal memory
  access (CUDA error 700, reported later by an unrelated copy or allocation).
  Always call :func:`rans_warp.linalg.reductions.inner_product`, which sets the
  device. ``warp.sparse`` sets it itself in both versions. The other native
  routines of ``warp.utils`` (``radix_sort_pairs``, ``runlength_encode``, ...),
  which we do not use, need the same care in 1.19.
* ``wp.launch`` does not check by default that its arrays are on the launch
  device (``wp.config.launch_array_access_mode`` is ``RELAXED``). The
  ``multigpu`` tests set ``STRICT``, which names the kernel and argument.
* ``warp.sparse.bsr_mv`` multiplies every row of a matrix; the distributed
  product needs only the owned rows (the first rows of the local matrix), so a
  small row-range BSR product kernel is used instead of a second matrix
  structure.
* No distributed or multi-device Krylov solver or preconditioner exists in
  Warp; ``warp.fem.LinearGeometryPartition`` partitions cells for assembly, not
  nodes with halos.

**Decision**: our own partitioner with overlapping local meshes (owner
computes), halo exchange with ``wp.copy`` between devices and stream waits, the
serial FGMRES loop on a distributed vector space, and additive Schwarz around
the existing serial preconditioners.

Mesh geometry and sparsity (M1)
-------------------------------

* **Element kernels are table driven**: shape-function values and reference
  gradients at the quadrature points of each cell type are uploaded once per
  device (:func:`rans_warp.mesh.geometry.device_reference`); one kernel with
  dynamic loops over nodes and quadrature points serves all cell types.
  ``wp.mat33d``, ``wp.outer``, ``wp.determinant`` and ``wp.inverse`` cover
  the 3x3 Jacobian algebra in double precision.
* ``warp.sparse.bsr_set_from_triplets`` with ``values=None`` and
  ``prune_numerical_zeros=False`` builds a **compact** pattern (no
  ``row_counts``) whose columns are **strictly sorted within each row**
  (checked experimentally, and tested). This allows a binary search to find
  each element slot's block (:func:`rans_warp.mesh.connectivity.find_block`).
* ``BsrTripletMap`` + ``bsr_set_from_mapped_values`` were considered for
  Jacobian refills but not used: they need a value array with one entry per
  triplet (cell x local row x local column). For 6x6 float64 blocks on
  hexahedra this is 18 KB per cell, more than the matrix itself. Our own
  element-to-block map (one ``int32`` per slot) lets element kernels add into
  ``matrix.values`` directly.
* ``bsr_copy(..., block_shape=...)`` reinterprets the scalar layout instead
  of keeping the block structure, so a 6x6 matrix with an existing pattern is
  created by calling ``bsr_set_from_triplets`` again with the pattern's
  (row, column) pairs (:meth:`rans_warp.mesh.connectivity.SparsityPattern.make_matrix`).
* ``warp.fem`` cross-checks (tests): ``Tetmesh``/``Hexmesh`` volumes and
  boundary areas (``fem.integrate`` over ``Cells``/``BoundarySides``) and
  ``boundary_side_count`` agree with our kernels. Notes: ``warp.fem``
  integrates :math:`|\det J|`, so it does not detect inverted cells, and
  integrands must be defined in a source file (``inspect.getsource``).
* Mesh topology (exterior faces, boundary matching) uses NumPy sorting on the
  host; ``warp.utils`` (``radix_sort_pairs``, ``runlength_encode``,
  ``array_scan``) can move this to the device later if host time becomes a
  bottleneck. To match the boundary faces of a file with their cells,
  ``exterior_faces(mesh, listed=True)`` sorts only the faces between boundary
  nodes, a few of a thousand on large grids.

Scalar SUPG prototype (M2)
--------------------------

* **Element matrices with raw kernels**: one thread per (cell, test node,
  trial node) entry adds its value with ``wp.atomic_add`` into
  ``matrix.values[blocks[e, a*nv + b]]`` of a matrix created by
  :meth:`~rans_warp.mesh.connectivity.SparsityPattern.make_matrix`. No
  symbolic work happens after setup.
* **warp.fem as an independent reference**: the same bilinear form written as
  a ``@fem.integrand`` with ``fem.grad``, a per-cell ``tau`` array indexed by
  ``s.element_index``, ``fem.make_polynomial_space(geo, degree=1,
  dtype=wp.float64)``, ``fem.RegularQuadrature(fem.Cells(geo), order=2)`` and
  ``fem.integrate(..., output_dtype=wp.float64)`` gives a matrix equal to ours
  to :math:`10^{-13}` (relative) on distorted tetrahedral **and** hexahedral
  meshes. This confirms that ``fem.Hexmesh`` uses the VTK vertex order and the
  same 2x2x2 Gauss rule. ``fem.position(domain, s)`` needs the
  ``domain: fem.Domain`` integrand argument.
* **Dirichlet conditions**: ``fem.project_linear_system`` rebuilds the matrix
  structure, so a small kernel replaces the constrained rows on the fixed
  pattern instead (:func:`~rans_warp.linalg.bsr_tools.apply_dirichlet_rows`).
* **GMRES** (``warp.optim.linear.gmres``) returns ``(iterations, residual,
  absolute_tolerance)``. It always performs whole restart cycles, and
  ``check_every`` is raised to at least ``restart``, so the iteration count is
  a multiple of ``restart``. ``preconditioner(A, "diag")`` is enough for the
  scalar problem.
* **CPU performance of GMRES**: the Arnoldi update and the least-squares
  solve are tile kernels (``block_dim`` = restart rounded up to a power of
  two). On the CPU device they cost about 30 ms (restart 10) to 65 ms
  (restart 30) per iteration on 5,000 unknowns, while a matrix-vector product
  takes 0.13 ms. GPUs are the target; on CPU, tests use small meshes and a
  restart of 30. Since M3 our own FGMRES is the default (see below).

Euler solver (M3)
-----------------

* **6x6 inverses**: ``wp.inverse`` handles at most 4x4 matrices.
  :func:`warp.fem.linalg.inverse_qr` works on ``mat66d`` inside our own
  kernels (not only in ``fem`` integrands). :math:`\tau_e` no longer needs it
  (:ref:`sec-warp-gpu-cost`).
* **Flux functions**: written as ``@wp.func`` in
  :mod:`rans_warp.physics.inviscid`, after the Euler flux of
  ``warp/examples/fem/example_kelvin_helmholtz.py``, extended with the
  Jacobian, the directional second derivative and the matrix absolute value.
  Warp has no forward-mode AD, so they are differentiated by hand and checked
  with complex-step derivatives in NumPy.
* **Block Jacobi**: ``preconditioner(A, "block_jacobi_direct")`` inverts the
  non-symmetric 6x6 diagonal blocks of a ``BsrMatrix`` and is used as the M3
  default.
* **Matrix-free operators**: ``LinearOperator(shape, dtype, device, matvec)``
  with ``matvec(x, y, z, alpha, beta)`` computing :math:`z = \alpha Ax + \beta y`.
  For a BSR matrix of 6x6 blocks the operator works on flat ``float64``
  vectors, so the JFNK operator must use the scalar shape ``(6n, 6n)`` and
  ``dtype=wp.float64``. ``vec6d`` arrays are passed as they are, since their
  memory layout is the same.
* **Vector updates**: :func:`warp.fem.linalg.array_axpy` (``y = alpha x + beta y``)
  and :func:`warp.utils.array_inner` (through
  :func:`rans_warp.linalg.reductions.inner_product`) cover the operations on one
  or two vectors. The Arnoldi step works on all basis vectors at once with our own
  kernels (:mod:`rans_warp.linalg.block_vectors`, :ref:`sec-warp-gpu-cost`).
* **Reductions**: ``wp.atomic_min`` works on ``float64``. The update limiter
  uses it to find the global relaxation factor in one kernel.
* **Own FGMRES instead of** ``warp.optim.linear.gmres``: on the CPU device,
  Warp's tile kernels cost about 360 ms per iteration on the M3 test
  problems, and whole restart cycles are always run. Our FGMRES
  (:func:`rans_warp.linalg.krylov.fgmres`) was about 120 times faster there,
  stops at the iteration that meets the tolerance, accepts variable
  preconditioners, and will become the distributed solver of M7.
* **warp.fem not used for the Euler residual**: besides the mixed-element
  restriction, ``fem.integrate`` evaluates a bilinear integrand once per
  (test, trial) dof pair, so the :math:`6\times6` blocks of
  :math:`A\,\tau\,A` would be recomputed 36 times per point.

Preconditioners (M4)
--------------------

Survey of Warp 1.19 before writing the block ILU:

* **No sparse factorizations or triangular solves.** ``warp.optim.linear``
  offers only (block) Jacobi preconditioners. The tile functions
  ``wp.tile_lower_solve`` / ``wp.tile_upper_solve`` / ``wp.tile_cholesky``
  solve *dense* tiles held by one thread block, so they do not apply to a
  sparse matrix with millions of block rows. Block ILU(0) is therefore
  written as raw kernels (:mod:`rans_warp.linalg.precond.ilu`).
* **6x6 inverses**: :func:`warp.fem.linalg.inverse_qr` inverts the diagonal
  blocks of :math:`U`.
* **Data-dependent loops**: ``while`` loops with loop-carried integer
  counters compile and run correctly in kernels (forward mode only). The
  ILU row update uses one to merge the sorted column lists of two rows.
  ``break`` inside ``for range`` loops also works.
* **Level scheduling**: Warp has ``array_scan``, ``radix_sort_pairs`` and
  ``runlength_encode``, but the level of a row depends on the levels of
  earlier rows, so the levels are computed by one sequential kernel
  (``dim=1``) on the CPU device, at native speed. The rows are then grouped
  with NumPy. This is done once per sparsity pattern; on a GPU, the
  schedule is copied to the device.
* **Launch granularity**: level-scheduled factorization and triangular
  solves need one launch per level: 38 levels on a distorted
  :math:`5^3` mixed box; 306 on the ONERA M6 grid of the SU2 tutorials
  (108,396 nodes, about 350 rows per level; schedule built in 0.02 s). A
  reverse Cuthill-McKee renumbering of that grid cuts the bandwidth tenfold
  but gives 688 levels; whether its better ILU quality pays for the
  longer schedule is to be measured on the GPU. The
  fine-grained variant needs one launch per sweep. A profile of a 61-step
  ONERA M6 RANS solve on an A10G (Nsight Systems, before graph capture):
  42.8 million launches, 87 % of the GPU time in the two triangular-solve
  kernels (21.3 million instances each, about 43 microseconds per level),
  6.3 microseconds of driver time per launch, and 2.2 ms per
  device-to-host copy (waiting for the queue to drain).
* **Graph capture**: :class:`rans_warp.linalg.graph.GraphRunner` runs a fixed
  launch sequence eagerly once (which loads the modules), captures it with
  ``wp.ScopedCapture(force_module_load=False)`` on the second call and then
  only calls ``wp.capture_launch``. A captured sequence must not read device
  data on the host, so the ILUB stopping tests write their norms with
  ``array_inner(..., out=...)`` and set a device flag. ``wp.copy``,
  ``array_inner`` with ``out`` and ``bsr_mv`` without aliasing are
  capturable; Warp 1.19 also captures on the CPU device, which the tests use.
  ``RANS_WARP_CAPTURE=0``/``1`` overrides the default (on for CUDA).
* **Launching on several GPUs at the same time**: the queue of a GPU holds about a
  thousand launches, so launching a graph of thousands of kernels probably keeps the calling
  thread busy until most of them ran. Called for one GPU after the other, the GPUs then work
  in turn: ``nvidia-smi`` showed one or two of eight busy on the 59-million-node grid
  (the cause is inferred from that, not profiled). Inside
  :func:`rans_warp.linalg.graph.launch_together` the graphs are collected and launched
  at the end by one thread per device, each with the CUDA context of its device. Additive
  Schwarz uses it for the factorizations and the triangular solves.
  ``RANS_WARP_LAUNCH_THREADS=0`` launches one after the other.
  The Jacobian has the same problem without a graph: 1,900 launches for 7.4 million
  nodes. Its batches are launched in turn for all GPUs
  (``jacobian_batches``), which needs no threads.
  ``RANS_WARP_TIMING=1`` shows whether the GPUs work at the same time
  (:mod:`rans_warp.solver.timing`).
* **Memory pools**: CUDA returns freed pool memory to the driver whenever the program
  waits for the device, unless the release threshold of the pool is raised.
  :func:`rans_warp.runtime.initialize` raises it to the whole memory, since every step
  frees and allocates the Krylov vectors and coefficients
  (``RANS_WARP_KEEP_MEMORY=0``: not).
* **Thread blocks**: ``wp.launch`` uses 256 threads per block by default, so
  a launch of fewer than 256 threads runs on one multiprocessor. The
  level-scheduled kernels pass ``block_dim=32``.
* **Operators called with** :math:`\beta = 0`: Krylov solvers call
  ``matvec(x, y, z, alpha, 0.0)`` with ``y`` an uninitialized buffer
  (``wp.empty``), and in one case ``z`` is the same array as ``y``.
  ``0 * nan`` is ``nan``, so an operator must not read ``y`` when
  :math:`\beta = 0`. Warp's own operators skip it. Ours (ILU, JFNK) did not
  at first, which gave sporadic ``nan`` linear solves; they now skip ``y``
  too, and :func:`~rans_warp.linalg.krylov.fgmres` allocates zeroed buffers.

Line-implicit preconditioners (M4)
----------------------------------

* **No graph algorithms in Warp.** Line growth and greedy line coloring
  depend on decisions already taken for other nodes, so each runs as one
  sequential kernel (``dim=1``) on the CPU device, once per mesh, like the
  ILU level schedule. Median edge lengths are computed with NumPy
  (``lexsort`` per CSR row).
* **Kernel parameter names must be valid C++ identifiers.** Warp copies the
  parameter names into the generated C++ argument struct unchanged; a
  parameter called ``short`` failed to compile (``'short type-name' is
  invalid``). Avoid C++ keywords (``short``, ``long``, ``new``, ``delete``,
  ``default``, ``register``, ...) as names of kernel and function arguments.
* ``wp.func`` helpers may write to arrays passed as arguments; line growth
  uses one that returns the number of nodes it appended.
* The multicolor Gauss-Seidel sweep launches one kernel per color and
  reads the current solution of neighbouring lines in place; lines of one
  color are never coupled, so there are no races.

Laminar Navier-Stokes (M5)
--------------------------

* **warp.fem has no compressible viscous operator.** The examples
  (``example_stokes.py``, ``example_navier_stokes.py``) assemble the
  incompressible viscosity form :math:`\nu\, D(u):D(v)` with ``fem.D`` and
  ``fem.div``. It serves as a cross-check: the momentum block of our viscous
  Jacobian at a fluid at rest equals
  :math:`\nu\,(2D(u):D(v) - \tfrac23 \nabla\cdot u\, \nabla\cdot v)` assembled by
  ``fem.integrate`` on a ``vec3d`` P1 space (tetrahedra and hexahedra, to
  :math:`10^{-12}`). The residual itself uses raw kernels, as in M3.
* **No forward-mode AD.** ``wp.Tape`` is reverse mode only, and a Jacobian
  block needs directional derivatives. The tangent of the viscous flux
  (:func:`rans_warp.physics.viscous.viscous_flux_tangent`) is written by hand
  and checked against complex-step derivatives of a NumPy reference.
* **Literal arithmetic is float32.** Inside a kernel, ``wp.float64(2.0 / 3.0)``
  evaluates ``2.0 / 3.0`` in single precision before the conversion (a
  relative error of :math:`10^{-8}`, which showed up as a :math:`10^{-5}`
  mismatch of the viscous flux). Write ``wp.float64(2.0) / wp.float64(3.0)``,
  or pass such constants as kernel arguments.
* **Matrix types.** ``wp.types.matrix(shape=(3, 6), dtype=wp.float64)``
  (``mat36d``) holds a flux tensor or a state gradient; ``+``, scalar
  products and element access work as for square matrices.
  ``wp.atomic_add`` works on 2-D arrays of matrices (``B[i, k]``) and on
  ``mat44d``, which the patch recovery accumulates; ``wp.inverse`` of a
  ``mat44d`` solves its normal equations.
* **Strong conditions** replace rows of the BSR matrix in place: one thread
  per constrained node loops over its row (``offsets[i]`` to
  ``offsets[i+1]``), zeroes the constrained rows of every block and writes
  the diagonal block. The launches run in order on one stream, so no
  synchronization with the assembly kernels is needed.

SA-neg RANS and wall distance (M6)
----------------------------------

* **Wall distance.** ``wp.Mesh(points, indices)`` builds a BVH over a
  triangle surface; ``wp.mesh_query_point_no_sign(id, p, max_dist)`` returns
  the closest face and barycentric coordinates (the sign queries need a
  watertight surface, which a wall with a symmetry plane is not). Warp meshes
  accept only ``wp.vec3`` (single precision) points, which cannot represent
  first-cell heights of :math:`10^{-6}` of the coordinate magnitude, so
  :func:`~rans_warp.mesh.wall_distance.wall_distance` uses the BVH only to pick
  a candidate face and re-evaluates the distance in double precision to it
  and to every face sharing one of its vertices (a vertex-to-face CSR), with
  coordinates shifted to the wall's center. Nearly degenerate triangles are
  skipped by the query; quadrilaterals are split into two triangles. The
  tests check :math:`10^{-7}` first-cell distances at coordinates of
  :math:`10^3` to round-off.
* **Kernel parameters as a struct.** The viscous coefficients
  (:math:`c_\mu`, :math:`c_q`, :math:`c_{qt}`, viscosity law, Sutherland
  constant, turbulence switches) travel in a ``@wp.struct``
  (:class:`~rans_warp.physics.viscous.ViscousParams`) built on the host, so the
  same kernels serve laminar and RANS runs; ``wp.func`` code branches on
  ``vp.turb`` at run time.
* **Forward mode by hand, again.** The SA source returns its value and its
  directional derivative as a ``wp.vec2d`` from one function
  (:func:`~rans_warp.physics.sa_neg.sa_source_tangent`), so the residual and
  Jacobian kernels share the code; the derivative of :math:`\mu(T)` is passed
  in by the caller. Branches (:math:`\tilde S` modification, the :math:`r`
  limiter, the sign of :math:`\tilde\nu`) are taken on the base state,
  matching the complex-step reference.
* A Warp kernel variable keeps the type of its first assignment: reusing a
  name (``c`` as a float, then as a loop index) is a compile error, not a
  shadowing.

.. _sec-warp-reverse-mode:

Reverse mode through the residual kernels (M11)
-----------------------------------------------

**Decision**: products with the transposed exact Jacobian come from a
``wp.Tape`` over the unchanged residual evaluation
(:class:`~rans_warp.discretization.linearization.ResidualTape`), not from
hand-written adjoint kernels. The forward code and its derivative cannot drift
apart, and :math:`\tau_e`, the shock-capturing viscosity and the reconstructed
terms need no derivation by hand.

Warp (1.19 and 1.20) differentiates some constructs **wrongly and without a
message**. The rules for code that a tape records:

* **Do not use a value accumulated in a dynamic loop nonlinearly in the same
  function.** A loop is dynamic when its length is only known at run time
  (``range(conn.shape[1])``). The backward pass recomputes forward values but
  skips such loops, so the sum has its initial value there:
  ``1 / s`` after the loop gave NaN, a product gave a plausible wrong number.
  Accumulate in a ``wp.func`` that returns the sum, and use the result in the
  caller. Accumulating and scattering a linear result
  (``wp.atomic_add(R, i, acc)``) is fine.
* The same holds for flags and cached values set in a dynamic loop and used
  in a later iteration.
* **Write each component of a local vector or matrix once**, or update it in
  place: ``A[i, i] += x`` is right, ``A[i, i] = A[i, i] + x`` is not. The
  option ``wp.config.enable_vector_component_overwrites`` also cures this, but
  it is global, off by default and lengthens compilation, so the code does not
  depend on it.
* **Linear solves and inverses get an analytic adjoint** with
  ``@wp.func_grad``. ``warp.fem.linalg.inverse_qr`` overwrites components and
  is differentiated wrongly with the default options.
* **Searches need an empty adjoint**: the reverse of the ``while`` loop in
  :func:`~rans_warp.mesh.connectivity.find_block` did not terminate.
* **``wp.grad`` needs reverse code for nested functions.** In a kernel with
  ``enable_backward=False`` (the setting that Warp recommends with
  ``wp.grad``), Warp 1.19 generates none for the functions that the
  differentiated function calls, unless another kernel with a backward pass
  uses them, and the derivative through them is zero, without a message. Give
  the module a kernel with ``enable_backward=True`` that calls the
  differentiated functions (``_reverse_code_kernel`` in
  :mod:`~rans_warp.discretization.linearization`; it is never launched).
  Warp 1.20 does not need it.
* Warp 1.19 cannot apply ``wp.grad`` to a function with array arguments; pass
  values (``_node_gradients`` in :mod:`~rans_warp.discretization.euler`).
* Gradients flow only through arrays created with ``requires_grad=True``. Work
  arrays of the discretizations get it while a ``ResidualTape`` records, and
  not otherwise. Arrays computed on the host are constants to the tape. The tables that depend
  on the node positions (cell widths, face gradients) are therefore kernels, run again inside the recording by
  :meth:`~rans_warp.discretization.euler.EulerDiscretization.geometry`; a new table of this kind must be
  added to ``_geometry_state`` and ``_update_geometry``. The closest-point search of the wall distance is not
  recorded: :class:`~rans_warp.mesh.wall_distance.WallProjection` differentiates its result.

**Decision**: the assembled exact Jacobian
(:func:`~rans_warp.discretization.linearization.exact_jacobian`) uses
``wp.grad`` inside a kernel for the scalar coefficients, whose second
derivatives (SA source stiffness in :math:`\tau_e`) would be error-prone by
hand. Element-by-element reverse sweeps with a tape would need one sweep per row
of the element matrix (24 for tetrahedra, 48 for hexahedra) and no new kernel,
but about four times the cost (estimated from the cost of one sweep on a CPU).

.. _sec-warp-gpu-cost:

Cost of the kernels on a GPU
----------------------------

On the GPUs used here (A10G, L40S) double precision runs at 1/64 of the single
precision rate, so the element kernels are limited by the number of ``float64``
operations, not by memory. The rules that follow from it:

* **One thread per cell, not per (cell, node).** Geometry, state, gradient and
  fluxes at a quadrature point are the same for all test functions. A thread
  that computes one node's contribution repeats them 4 to 8 times per cell. The
  residual kernels run one thread per cell, keep the nodal sums in a local
  matrix and add them to the residual at the end.
* **All volume terms in one kernel.** Inviscid, viscous and SA terms need the
  same quantities at the same points, so every discretization class has *one*
  volume kernel for the residual and one for its derivatives
  (``_volume_residual_kernel``, ``_volume_linearization_kernel``), built from shared
  ``wp.func`` pieces. A subclass replaces the kernel instead of launching another.
  Rows that keep only a part of the terms (``wall_energy = "diffusive"``) are
  selected inside the kernel, where the flux meets the test function
  (``_test_flux``, ``_element_matrix_kernel``). Removing the other terms from the sum afterwards is not
  possible, because the sum no longer tells them apart.
* **Do not evaluate a term in two kernels.** The strong residual needs the SA source
  at the quadrature points, where the volume kernel of the residual evaluates it
  for the weak form. If the coefficients belong to the same state, as in every
  matrix-free product, the volume kernel uses its own value
  (``CellCoefficients.sa_in_source``), and a separate kernel fills the array only
  for coefficients that are frozen and used again.
* **Jacobian: derivatives once per quadrature point, not per column.** The flux
  depends on the unknowns of a cell through 24 numbers at a point, the state and
  its gradient. A thread per column of the element matrix (24 for tetrahedra, 48
  for hexahedra) that differentiates the flux along its own direction repeats the
  same work. Two kernels share it
  (:mod:`~rans_warp.discretization.element_matrix`): one thread per (cell, point)
  stores the derivatives, one thread per column combines them. Counted in
  the machine code of the RANS kernels (SA without corrections, primitive unknowns),
  this takes 4 (tetrahedra), 5 (prisms) and 6 (hexahedra) times fewer ``float64``
  operations. An A10G is 2.0, 2.6 and 3.0 times faster: the operations are not the
  only limit of these kernels, probably because many values do not fit into the
  registers (see below). The derivatives take 3.5 KB per point, so the cells
  go through one buffer of 256 MB in batches (``BUFFER_BYTES``). It is freed after
  the assembly. The Krylov vectors do not exist at that time and take more, so it
  does not raise the peak memory above about 55,000 nodes per GPU with 100 vectors.
* **Differentiate along few directions, in the simplest variables.** The viscous
  flux is linear in the gradients of velocity, temperature and :math:`\tilde\nu`;
  viscosities and stresses at a point are the same for all directions
  (``viscous_point``). The SA source needs four directions instead of 24, density,
  :math:`\tilde\nu`, viscosity and vorticity (15 with rotation correction); the
  others follow from the chain rule (``sa_source_partials``). Terms that are linear
  in a coefficient take the quadrature weight through it, not at the end.
* **A loop with a constant length is unrolled** by Warp up to 16 iterations. This
  keeps local matrices in registers, but copies a large body as many times, and the
  compiler no longer sees what the copies share. The loop over the directions takes
  its length from the shape of an array: one copy, and what does not depend on the
  direction is computed before it.
* **Watch the stack.** Local matrices that do not fit into the registers go to
  the stack, and CUDA reserves the largest stack for *every* thread that can be
  resident (more than 100,000 on these GPUs). One thread per (cell, trial node)
  for the Jacobian took 7.9 KB of stack per thread, about 1 GB of device memory.
  The volume kernels now take at most 2.4 KB, less than the Jacobian of the viscous
  boundary terms (2.5 KB). The ELF sections of a cubin from ``warp.compile_aot_module(module,
  arch=86, use_ptx=False)`` give the registers and the stack of every kernel; no
  GPU is needed for that.
* **Divide once.** A ``float64`` division costs about ten operations. Compute the
  reciprocal of the density once and multiply. Warp does not compile with fast
  math, so the compiler never does this by itself. ``wp.pow(x, 1/6)`` is
  ``wp.cbrt(wp.sqrt(x))``.
* **Look for structure before a general inverse.** :math:`\tau_e^{-1}` is a sum of
  :math:`|A_n|`, symmetric in the variables
  :math:`(\delta p/a, \rho\,\delta\mathbf u, \delta\rho - \delta p/a^2)`. Its inverse
  is that of a symmetric 4x4 matrix and two numbers
  (:func:`~rans_warp.physics.inviscid.abs_jacobian_inverse`), not a Householder
  factorization of a 6x6 matrix, and it can be differentiated without a
  hand-written adjoint.
* **Host synchronizations.** Every inner product read on the host waits until the
  queue of the device is empty. Modified Gram-Schmidt does this once per basis
  vector. Classical Gram-Schmidt with reorthogonalization computes all inner
  products of a pass in one launch and needs two copies per iteration, whatever
  the size of the basis (:meth:`~rans_warp.linalg.krylov.VectorSpace.orthonormalize`).
  The sums run over 8192 fixed lanes, so the result does not depend on the
  order of the threads.
* **Matrices are allocated once.** Creating one sorts its triplets; the additive
  Schwarz preconditioner keeps its restricted copies.

``scripts/bench_kernels.py`` times each of these building blocks on a device
(:doc:`testing`).
