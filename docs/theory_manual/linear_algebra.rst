Linear algebra
==============

.. admonition:: Status

   Single-device flexible GMRES with block-Jacobi preconditioning is
   implemented (M2/M3, :mod:`rans_warp.linalg.krylov`). Block ILU and
   line-implicit preconditioners follow in M4, distributed GMRES in M7.

Block sparse storage
--------------------

The Newton matrix couples every node with every node of the elements around
it. It is stored in block compressed sparse row (BSR) format with dense
:math:`6\times 6` double-precision blocks, using
:class:`warp.sparse.BsrMatrix`. The sparsity pattern is built once from the
mesh; afterwards only the block values are refilled at each Newton step
(Warp's mapped triplet assembly), so no symbolic work is repeated.

Krylov solver
-------------

The linear system of each Newton step is solved approximately with
restarted, right-preconditioned flexible GMRES (FGMRES) :cite:p:`saad1986`,
implemented in :func:`rans_warp.linalg.krylov.fgmres` from Warp primitives:

* Each cycle of :math:`m` (``restart``) iterations builds an Arnoldi basis
  :math:`v_1,\dots,v_m` with modified Gram-Schmidt. The dot products use
  :func:`warp.utils.array_inner` and the updates use
  :func:`warp.fem.linalg.array_axpy`; all vectors stay on the device.
* The preconditioned directions :math:`z_j = M_j^{-1} v_j` are stored, so the
  preconditioner may change between iterations (*flexible*). The update is
  :math:`x = x_0 + Z_m y` with :math:`y` minimizing
  :math:`\|\beta e_1 - \bar H_m y\|`.
* The small Hessenberg least-squares problem is solved on the host with
  Givens rotations, which also give the residual norm at every iteration
  without extra work. Iteration stops as soon as that estimate meets the
  tolerance, not at the end of a cycle.
* At each restart, and before returning, the true residual
  :math:`\|b - Ax\|` is recomputed. Convergence is judged on it. A cycle
  that does not reduce the residual ends the solve (stagnation).

The tolerance is :math:`\|b - Ax\| \le \max(\text{tol}\,\|b\|, \text{atol})`.
The Newton steps use an inexact solve, ``tol`` :math:`= 10^{-3}`–:math:`10^{-2}`.

Warp's :func:`warp.optim.linear.gmres` is still available
(``method="warp"`` in :func:`~rans_warp.linalg.krylov.solve_gmres`). It was
replaced as the default because it always completes whole restart cycles and
its tile kernels are slow on the CPU device: about 120 times slower than our
solver on the M3 test problems (see :doc:`../developer_guide/warp_usage`).
On several GPUs a distributed version of the same FGMRES will be used (see
:doc:`parallelization`), because Warp's solvers keep all vectors on one
device.

Preconditioners
---------------

* **Block Jacobi**: inverse of each :math:`6\times 6` diagonal block
  (Warp's ``block_jacobi_direct``).
* **Block ILU(0)**: incomplete LU with the same block pattern as the matrix.
  On the GPU it is computed either with level scheduling or with the
  fine-grained iterative algorithm of :cite:t:`chow2015`.
* **Line-implicit**: in high-aspect-ratio boundary-layer cells, the coupling
  normal to the wall dominates. Lines of strongly coupled nodes are built
  starting from wall nodes, and the block-tridiagonal system along each line
  is solved exactly (block Thomas algorithm, one line per GPU thread); nodes
  not on a line use block Jacobi.

On multiple GPUs, preconditioners act only within each partition (block
Jacobi / additive Schwarz between partitions).
