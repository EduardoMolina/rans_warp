Multi-GPU parallelization
=========================

.. admonition:: Status

   M7, part 1: partitioning, halo exchange, the partitioned residual and
   Jacobian, distributed FGMRES and additive-Schwarz preconditioners are
   implemented and verified against the serial solver (simulated ranks on the
   CPU). The partitioned PTC driver (``rans-warp run`` on several GPUs) and
   scaling runs come next.

Single-node model
-----------------

One Python process drives all GPUs of the node. Each GPU holds one or more
mesh partitions. Data move between GPUs with direct peer-to-peer copies when
the hardware supports them (:func:`rans_warp.runtime.enable_peer_access`);
otherwise Warp stages copies through host memory. Several partitions can share
a device (:func:`rans_warp.runtime.assign_partitions_to_devices`): the full
partitioned algorithm then runs on a CPU-only machine.

Partitioning
------------

The nodes are split into disjoint sets of **owned** nodes
(:mod:`rans_warp.mesh.partition`): recursive coordinate bisection by default
(cuts normal to the longest side of the bounding box, at the quantile that
balances any number of parts), or METIS on the node graph (optional
``pymetis``).

Each partition then stores a self-contained local mesh made of :math:`L`
**layers of cells** around its owned nodes. Layer 1 holds the cells that touch
an owned node; layer :math:`k` the cells that touch a node first reached by
layer :math:`k-1`. The **level** of a local node is the layer that first
reached it (0 for owned nodes); nodes of level :math:`\ge 1` are **halo**
nodes. A node of level :math:`d < L` sees all of its cells. Local numbering
puts the owned nodes first and then the halo nodes level by level, so the
nodes of level :math:`\le k` are a prefix of the local arrays. Within a level
the global order is kept, so an RCM ordering of the global mesh carries over to
the local ILU factorizations. Boundary faces go with their owning cell; every
partition keeps all markers.

Owner computes
--------------

Every partition evaluates the residual and the Jacobian of its whole local
mesh with the serial kernels, unchanged. The rows of its owned nodes are the
serial rows, to round-off, when the local mesh contains everything these rows
depend on:

* the Galerkin, SUPG, shock-capturing and boundary terms of a node use only
  the cells around it: :math:`L = 1`;
* the SUPG strong residual of the viscous discretizations includes the
  divergence of the viscous flux reconstructed at the nodes. The value at a
  node comes from a least-squares fit over its patch: one ring of cells, or two
  at boundary nodes. A cell around an owned node uses the reconstruction at its
  nodes (level 1). The patch of a boundary node of level 1 reaches the cells
  around its level-2 neighbors: :math:`L = 3`
  (:func:`rans_warp.discretization.distributed.required_overlap`).

Halo rows are computed with incomplete patches and are then replaced by their
owners' rows. Quantities that need the whole mesh are computed once on the
global mesh and scattered: the RANS wall distance
(:func:`rans_warp.discretization.distributed.rans_factory`).

The redundant work grows with the halo. With :math:`L = 3`, a partition of
:math:`N` nodes on a 3-D mesh has roughly :math:`3 \cdot 6 N^{2/3}` halo nodes,
which is small for the partition sizes of GPU runs (millions of nodes) but not
for the tiny meshes of the tests, where the halo covers most of the mesh.

Halo exchange
-------------

The vectors kept by the solvers are **consistent**: the halo values equal the
values at the owners. For each pair of neighbor partitions the owner packs the
values listed in its send list into a buffer, the buffer is copied to the
receiving device, and the receiver unpacks it into the halo positions of its
receive list (:class:`rans_warp.linalg.distributed.HaloExchange`). Partitions
on the same device skip the buffers (a single gather-scatter launch). On CUDA
the receiving stream first waits for the sending stream, the copy runs on the
receiving stream, and the sending stream later waits for the copy before its
buffer is reused; no host synchronization is needed.

Distributed linear algebra
--------------------------

(:mod:`rans_warp.linalg.distributed`)

* **Element-wise operations** (axpy, scaling, copies) act on whole local
  arrays: consistent inputs give consistent outputs without communication.
* **Inner products and norms**: each partition reduces its owned values on its
  device; the partial sums are added on the host.
* **Matrix-vector product**: each partition multiplies the owned rows of its
  local matrix by the (consistent) input vector; the halo of the result is
  then exchanged. The local Jacobian contains every column that the owned rows
  couple to, so no exchange is needed before the product.
* **FGMRES**: the serial Arnoldi loop
  (:func:`rans_warp.linalg.krylov.fgmres_core`) runs unchanged on distributed
  vectors. Without preconditioner it performs the same iterations as the
  serial solver (tested).

Additive-Schwarz preconditioning
--------------------------------

The serial preconditioners (block ILU(0), ILUB, line-implicit, block Jacobi)
are sequential across the whole mesh and do not distribute. Each partition
instead applies one of them to its local matrix restricted to the nodes of
level :math:`\le k`, :math:`A_k`, and keeps the owned part of the result
(restricted additive Schwarz, :cite:t:`cai1999`):

.. math::

   M^{-1} r = \sum_p R_p^{\,0\,T} \tilde A_{p,k}^{-1} R_p^{\,k} r,

where :math:`R_p^k` restricts to the nodes of level :math:`\le k` of
partition :math:`p` and :math:`\tilde A_{p,k}^{-1}` is the local
preconditioner of :math:`A_{p,k}`
(:class:`rans_warp.linalg.distributed.AdditiveSchwarz`). With :math:`k = 0`
this is block Jacobi over the partitions; overlap :math:`k \ge 1` restores
part of the coupling across partition interfaces. The rows of the outermost
level :math:`L` are incomplete (they lack cells), which is acceptable inside a
preconditioner. With one partition the preconditioner is the serial one
(tested).

The quality of the preconditioner falls as the number of partitions grows
with no overlap; one level of overlap brought the iteration count back to the
serial one on the Euler test systems. The effect on stiff RANS systems
(where ILU(0) across a boundary layer matters most) is to be measured.
