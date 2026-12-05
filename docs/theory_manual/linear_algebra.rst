Linear algebra
==============

.. admonition:: Status

   Single-device flexible GMRES (M2/M3, :mod:`rans_warp.linalg.krylov`) with
   block-Jacobi or block ILU(0) preconditioning (M4,
   :mod:`rans_warp.linalg.precond`) is implemented. The line-implicit
   preconditioner is the remaining part of M4; distributed GMRES follows in M7.

Block sparse storage
--------------------

The Newton matrix couples every node with every node of the elements around
it. It is stored in block compressed sparse row (BSR) format with dense
:math:`6\times 6` double-precision blocks, using
:class:`warp.sparse.BsrMatrix`. The sparsity pattern is built once from the
mesh; afterwards only the block values are refilled at each Newton step
(through the precomputed element-to-block map), so no symbolic work is repeated.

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

The preconditioner is built from the assembled Jacobian (frozen
coefficients) plus the pseudo-time term, even when the Krylov operator is
the Jacobian-free one. It is chosen with
:attr:`~rans_warp.solver.ptc.PTCSettings.preconditioner`
(:data:`rans_warp.linalg.precond.KINDS`).

Block Jacobi
^^^^^^^^^^^^

``block_jacobi_direct``: the inverse of each :math:`6\times 6` diagonal block
(Warp's implementation). It is cheap and fully parallel but ignores all
coupling between nodes, and the GMRES iteration count grows with the CFL
number.

Block ILU(0)
^^^^^^^^^^^^

``ilu0`` (the default): an incomplete factorization :math:`A \approx LU`,
with :math:`L` unit block-lower and :math:`U` block-upper triangular, both
restricted to the block pattern of :math:`A` (no fill-in). The factors are
defined by

.. math::

   (LU)_{ij} = A_{ij} \quad \text{for every stored block } (i,j),

and computed row by row (the IKJ variant of Gaussian elimination, skipping
updates outside the pattern):

.. math::

   \text{for } k < i,\ (i,k) \text{ stored:}\quad
   L_{ik} = A_{ik}\, U_{kk}^{-1}, \qquad
   A_{ij} \leftarrow A_{ij} - L_{ik} U_{kj}\ \ \text{for } j > k,\ (i,j), (k,j) \text{ stored.}

The diagonal blocks :math:`U_{ii}` are inverted once (QR), so applying
:math:`(LU)^{-1}` is a forward sweep :math:`y_i = b_i - \sum_{k<i} L_{ik}y_k`
and a backward sweep :math:`x_i = U_{ii}^{-1}(y_i - \sum_{j>i} U_{ij}x_j)`.
There is no pivoting. The pseudo-time term
:math:`V_i/(\sigma\Delta t_i)` strengthens the diagonal blocks, and at
steady state the SUPG Jacobian is block-diagonally dominant enough in
practice.

**Level scheduling.** Row :math:`i` of the factorization and of the forward
sweep needs the rows :math:`k < i` it is coupled to. Its level is

.. math::

   \ell(i) = 1 + \max\{\ell(k) : k < i,\ (i,k) \text{ stored}\}
   \quad (0 \text{ if there is none}).

Rows of the same level are independent: one kernel launch processes a
level, and the levels follow each other. The backward sweep uses the mirror
definition over :math:`j > i`. The result is the exact sequential ILU(0),
on any device. The number of levels depends on the node ordering: on a
structured grid in lexicographic order it grows like the sum of the grid
dimensions.

**Fine-grained iterative variant** (``ilu0_iterative``, :cite:t:`chow2015`).
For GPUs, where thousands of levels would mean thousands of small launches,
the defining equations are instead solved by fixed-point sweeps. All blocks
are updated in parallel from the previous iterate:

.. math::

   L_{ij} = \Big(A_{ij} - \sum_{k<j} L_{ik}U_{kj}\Big) U_{jj}^{-1}\ (i>j), \qquad
   U_{ij} = A_{ij} - \sum_{k<i} L_{ik}U_{kj}\ (i\le j),

starting from :math:`L = 0` and :math:`U` = the upper part of :math:`A`. The
triangular sweeps are replaced by Jacobi iterations,
:math:`y^{m+1} = b - L_s y^m` (with :math:`L_s` the strictly lower part)
and the analogous backward iteration. Both converge to the exact
quantities in a finite number of sweeps (as many as the levels for the
triangular solves, about twice that for the factorization in our tests).
With a fixed number of sweeps (default 3 each) the preconditioner is a
fixed linear operator, cheaper per application but weaker than the exact
ILU(0). For large CFL numbers, where the matrix is far from diagonally
dominant, the Jacobi triangular iterations converge slowly, and three
sweeps may not be enough (see :doc:`../verification/index`).

Line-implicit (planned)
^^^^^^^^^^^^^^^^^^^^^^^

In high-aspect-ratio boundary-layer cells, the coupling normal to the wall
dominates. Lines of strongly coupled nodes are built starting from wall
nodes, and the block-tridiagonal system along each line is solved exactly
(block Thomas algorithm, one line per GPU thread); nodes not on a line use
block Jacobi.

On multiple GPUs, preconditioners act only within each partition (block
Jacobi / additive Schwarz between partitions).
