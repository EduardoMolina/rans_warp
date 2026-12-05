Linear algebra
==============

.. admonition:: Status

   Design. Single-device GMRES with block Jacobi planned for M2/M3; block ILU
   and line-implicit preconditioners for M4; distributed GMRES for M7.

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

The linear system of each Newton step is solved approximately with restarted,
right-preconditioned GMRES :cite:p:`saad1986`. On one device, Warp's
:func:`warp.optim.linear.gmres` is used. On several GPUs a distributed
flexible GMRES is used (see :doc:`parallelization`), because Warp's solvers
keep all vectors on one device.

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
