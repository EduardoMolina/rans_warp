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

Wall distance (to survey in M6)
-------------------------------

``wp.Mesh`` (BVH over a triangle surface) with ``wp.mesh_query_point*`` is
the candidate for exact wall distance.
