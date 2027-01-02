Linear algebra
==============

.. admonition:: Status

   Single-device flexible GMRES (M2/M3, :mod:`rans_warp.linalg.krylov`) with
   block-Jacobi, block ILU(0) (M4,
   :mod:`rans_warp.linalg.precond`) or line-implicit preconditioning (M4) is
   implemented; distributed GMRES follows in M7.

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
  :math:`v_1,\dots,v_m` with classical Gram-Schmidt, applied twice: with
  :math:`V_j = (v_1,\dots,v_j)`, :math:`h = V_j^T w`, :math:`w \leftarrow w - V_j h`,
  then :math:`\delta h = V_j^T w`, :math:`w \leftarrow w - V_j\,\delta h`, and the
  column of :math:`\bar H_m` is :math:`h + \delta h`. The second pass makes the
  basis orthogonal to round-off :cite:p:`giraud2005`, which modified
  Gram-Schmidt does not guarantee. The norm of the new vector follows from the
  inner products of the second pass,
  :math:`\|w\|^2 - \|\delta h\|^2`; if this loses digits (less than half of
  :math:`\|w\|^2` is left) it is computed anew. The products with all vectors of
  the basis are one kernel launch each (:mod:`rans_warp.linalg.block_vectors`), so
  an iteration waits for the device twice instead of once per basis vector.
* The update is :math:`x = x_0 + Z_m y` with :math:`y` minimizing
  :math:`\|\beta e_1 - \bar H_m y\|`, where the columns of :math:`Z_m` are the
  preconditioned directions :math:`z_j = M_j^{-1} v_j`. They are stored only if
  the preconditioner may change between iterations (*flexible*, see
  :ref:`sec-one-basis`).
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

.. _sec-one-basis:

One or two sets of vectors
^^^^^^^^^^^^^^^^^^^^^^^^^^

If the preconditioner is the same matrix :math:`M^{-1}` at every iteration, the
update needs no stored directions:

.. math::

   Z_m y = \sum_j y_j M^{-1} v_j = M^{-1} (V_m y).

The solver then keeps the basis :math:`V` alone, half the memory, and applies the
preconditioner once more at the end of each cycle. Within a cycle the operations are
the same as with stored directions, so the residual estimates are too. This holds for
``ilu0``, ``ilu0_colored``, ``iluk``, ``ilu0_iterative``, ``line``, ``line_gs`` and the Jacobi kinds, on
one partition and with additive Schwarz.

In floating point the two sides differ by about :math:`\epsilon\,\|M^{-1}\|\,\|y\|` with
:math:`\epsilon` the machine precision. That is negligible unless the factors are unstable:
ILU(0) of the turbulent plate with a first cell of 2e-6 amplifies some basis vectors by
up to :math:`7\times 10^{14}` at a few steps of the start-up. With stored directions these errors do not
matter, because :math:`A z_j` is computed from the same :math:`z_j`; with
:math:`M^{-1}(V_m y)` a cycle there ended at 13 times the residual of the estimate.
The true residual at the end of the cycle shows the loss. If it exceeds the estimate by
more than 1 % (:data:`rans_warp.linalg.krylov.ONE_SET_SLACK`), or misses a tolerance that
the estimate meets, the solver goes back to :math:`x_0` (kept in the last basis vector,
which is free by then), and forms the sum by applying the preconditioner to every
:math:`v_j` again. The result is that of stored directions, without their memory, for one
more application of the preconditioner per iteration of that cycle.

``ilub`` stops its inner iterations when they diverge, so it is not a fixed matrix
and keeps both sets. An operator says that it is one with
:func:`rans_warp.linalg.krylov.mark_linear`; for any other operator the solver
stores the directions.

======================  ================  ==================
Arrays per vector       ``ilub``          other kinds
======================  ================  ==================
Steady flow, adjoint    2                 1
Frequency domain        4                 2
======================  ================  ==================

An array has 48 bytes per node, on partitions per local node (owned and halo).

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

**GPU implementation.** After the factorization the strictly upper blocks are
stored row-scaled, :math:`\hat U_{ij} = U_{ii}^{-1}U_{ij}`, so that the
backward sweep reads

.. math::

   x_i = U_{ii}^{-1} y_i - \sum_{j>i} \hat U_{ij} x_j ,

and, like the forward sweep, gives each of the six components of a row by an
independent sum. Each level is then processed by six threads per row, in
small thread blocks (32 threads) so that a level of a few dozen rows runs on
several multiprocessors. A level-scheduled solve is still a few hundred to a
few thousand launches (699 forward and 699 backward levels on the ONERA M6
hexahedral grid in RCM order); on a GPU the factorization, each solve and
each ILUB application are captured once and replayed as CUDA graphs
(:mod:`rans_warp.linalg.graph`), with the stopping tests of ILUB evaluated on
the device. On an A10G, before these changes, 87 % of the GPU time of a
61-step ONERA M6 RANS solve went to the two triangular-solve kernels, at
about 43 microseconds per level of 66 rows (one thread per row, all rows of a
level in one thread block on one multiprocessor).

.. _sec-colored-clusters:

**Colored clusters** (``ilu0_colored``). On large grids the launches, not the arithmetic,
take the time. One of eight partitions of the 59-million-node grid of
``cases/HLPW6-TC3`` (7.4 million nodes) has 11,262 levels in each direction in RCM order,
so one triangular solve needs 22,500 launches for a median of 637 rows each.
``ilu0_colored`` is the same level-scheduled ILU(0) with the rows renumbered for the
factorization only, by algebraic block multicolor ordering :cite:p:`iwashita2012`:

1. The nodes are divided into clusters of at most ``ilu_cluster_size`` (128) by halving them again and again
   normal to their longest side. The clusters are compact in physical space, so a
   boundary layer, thinner than the clusters are wide, is not cut across and the strong
   couplings normal to the wall stay inside them.
2. The clusters are colored greedily, so that coupled clusters differ in color.
3. The rows are numbered by color, then cluster, then their old number.

Clusters of the same color do not depend on each other, so the number of levels is at
most the number of colors times that within a cluster, for any size of the grid: 421 in
each direction on the partition above (13 colors, median 6335 rows per level). The
grid, the vectors and the restart files keep their numbering; the solve gathers its
right-hand side and scatters its solution.

The factors drop more between clusters, so the preconditioner is weaker at large CFL
numbers. FGMRES vectors to a tolerance of :math:`10^{-3}` for one step on a piece of the
same grid at the trailing edge of the flap (69,961 nodes, one partition; CFL number of
the system / cap of the preconditioner):

.. list-table::
   :header-rows: 1

   * - Order of the rows
     - Levels
     - 86/100
     - 86/50
     - 1000/100
     - 1000/50
   * - RCM
     - 2214
     - 21
     - 13
     - 53
     - 58
   * - clusters of 64
     - 198
     - 25
     - 20
     - 92
     - 98
   * - clusters of 128
     - 278
     - 22
     - 19
     - 85
     - 92
   * - clusters of 256
     - 361
     - 21
     - 18
     - 77
     - 84

Smaller clusters on the same piece, 50 stored vectors, cap 50 (CFL number of the system in
the last columns); the levels of the partition of 7.4 million nodes are in the third column:

.. list-table::
   :header-rows: 1

   * - Nodes per cluster
     - Levels
     - 7.4 million nodes
     - 130
     - 300
     - 450
   * - 128
     - 278
     - 421
     - 23
     - 40
     - 54
   * - 64
     - 198
     -
     - 25
     - 43
     - 58
   * - 32
     - 129
     - 197
     - 28
     - 48
     - 65
   * - 16
     - 83
     - 137
     - 31
     - 54
     - 73
   * - 8
     - 67
     -
     - 34
     - 59
     - 80
   * - 1
     - 15
     -
     - 66
     - 106
     - 136

With the CPU as device the levels cost nothing, and ``ilu0`` is the better choice.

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

Line-implicit
^^^^^^^^^^^^^

In stretched boundary-layer cells the coupling between two nodes grows like
the inverse of their distance (and like its square for the viscous terms of
M5/M6), so the short wall-normal edges dominate. Point preconditioners
(block Jacobi) then resolve the strong direction poorly. Line-implicit
methods solve exactly along chains of strongly coupled nodes.

**Lines** (:func:`rans_warp.mesh.lines.build_lines`, built from the geometry
once per mesh). With :math:`m_c` the median and :math:`s_c` the shortest
edge length at node :math:`c` (edges = node pairs coupled in the pattern),
nodes are visited by decreasing anisotropy :math:`m_c/s_c`, so wall nodes
start the lines. A line grows from its end :math:`c` to the closest
unassigned neighbour :math:`j` that continues it straight
(:math:`\cos \ge 0.7` with the previous edge) if

.. math::

   m_c \ge a\,|\mathbf x_j - \mathbf x_c| \quad \text{and} \quad
   |\mathbf x_j - \mathbf x_c| \le 2\, s_j,

with the aspect threshold :math:`a` = :attr:`~rans_warp.solver.ptc.PTCSettings.line_aspect`
(default 4); the second condition requires the coupling to be mutual. After
one direction, the line grows from its first node in the opposite
direction. Lines end where the cells become nearly isotropic, and the
remaining nodes form one-node lines.

**Line solve.** :math:`T` keeps, for every line, the blocks that couple
consecutive nodes (block tridiagonal). Its factorization by the block Thomas
algorithm,

.. math::

   D_0 = A_{00}, \qquad \Lambda_s = A_{s,s-1}D_{s-1}^{-1}, \qquad
   D_s = A_{ss} - \Lambda_s A_{s-1,s},

runs one line per thread, as do the forward and backward sweeps.

* ``line`` (**line Jacobi**): :math:`M^{-1} = T^{-1}`, one launch.
  Couplings between lines are ignored. Repeated as a stationary iteration
  it diverges on the Euler systems tested, so it is applied once.
* ``line_gs`` (**multicolor line Gauss-Seidel**): the lines are colored
  greedily so that coupled lines differ in color (12 colors on the test
  meshes). A sweep visits the colors in order; the lines of one color are
  solved in parallel, each with the newest values of its neighbours on the
  right-hand side, :math:`T_\ell x_\ell = b_\ell - \sum_{j \notin T_\ell} A_{\ell j}x_j`.
  The preconditioner is ``line_sweeps`` symmetric sweeps (colors forward,
  then backward) from :math:`x = 0`; one is best on the tests. More sweeps
  diverge at large CFL numbers.

On inviscid Euler systems with cells of aspect ratio up to 1000, line
Gauss-Seidel needs 5–12 times fewer GMRES iterations than block Jacobi but
2–5 times more than ILU(0), which stays the default (see
:doc:`../verification/index`). The line methods are fully parallel within a
line (Jacobi) or a color (Gauss-Seidel): 24 launches per application,
against two per level for ILU(0) (about 600 on the ONERA M6 grid). They are
expected to matter on GPUs and with the stronger wall-normal coupling of
the viscous terms; their value will be measured again in M5/M6.

.. _sec-iluk:

Block ILU(k)
^^^^^^^^^^^^

``iluk`` keeps some of the fill that ILU(0) drops
(:class:`~rans_warp.linalg.precond.iluk.BlockILUK`). A block :math:`(i, j)` is
stored if the graph of :math:`A` has a path from :math:`i` to :math:`j` with at
most :math:`k` intermediate nodes, all numbered below :math:`\min(i, j)`
:cite:p:`hysom2001`; :math:`k` is
:attr:`~rans_warp.solver.ptc.PTCSettings.ilu_fill`. The factorization is the ILU(0)
of :math:`A` padded with zero blocks on that pattern, so the same
level-scheduled kernels and graphs are used. The pattern is built once, on the
host, by a breadth-first search from every row.

The price is memory (half with :ref:`sec-single-factors`) and parallelism. On the ONERA M6 hexahedral grid (46,417
nodes, RCM order):

.. list-table::
   :header-rows: 1

   * - :math:`k`
     - Blocks per row
     - Factors / matrix
     - Forward levels
   * - 0
     - 25.7
     - 1
     - 699
   * - 1
     - 57.7
     - 2.25
     - 1690
   * - 2
     - 102.5
     - 4.0
     - 3239

.. _sec-ilub:

Block-ILU smoothing with a dual-CFL matrix (ILUB)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

ILU(0) is normally applied once per Krylov vector. Iterating it is cheap
(no new factorization) but becomes unstable at large CFL numbers, where the
matrix is far from diagonally dominant. :cite:t:`ahrabi2020` stabilize the
iteration with a second matrix :math:`P` for the factorization, the same
Jacobian with the pseudo-time term at a capped CFL number:

.. math::

   P = J + \frac{V}{\min(\sigma, \sigma_{cap})\,\Delta t} M, \qquad
   x^0 = 0, \quad
   x^{k+1} = x^k + \omega_L\,(L_P U_P)^{-1}(v - A x^k), \quad k < n,

where :math:`A` is the system matrix at the real CFL number :math:`\sigma`
(their Algorithm 4). Typical values are :math:`n = 20`,
:math:`\omega_L = 0.4` and :math:`\sigma_{cap}` = 500–1000. The result is a
preconditioner that changes from one application to the next (it stops early
on divergence), hence flexible GMRES with two sets of vectors
(:ref:`sec-one-basis`). With :math:`n = 1` and
:math:`\omega_L = 1` it is one application of ILU(0) of :math:`P`.

The paper factors blocks of 1500–2000 nodes (from a partition that does not
cut the implicit lines) and ignores the couplings between blocks in the
factorization, which makes the method parallel. Here a single block is used:
the whole matrix with the level-scheduled ILU(0) (``preconditioner =
"ilub"``, :class:`~rans_warp.linalg.precond.ilub.BlockILUSmoother`). The
multi-block version is the GPU step. The dual-CFL matrix
(:attr:`~rans_warp.solver.ptc.PTCSettings.cfl_cap`) can also be used with a
single ILU(0) application.

.. _sec-staged:

Storage of the factored matrix
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The matrix to factor is often not the system matrix: with a dual CFL number it
is :math:`P` above, in the frequency domain :math:`J+\theta\omega M`. The
factorization overwrites its own copy of it, so :math:`P` is never stored
separately. :meth:`~rans_warp.linalg.precond.Preconditioner.stage` copies the
Jacobian into the storage of the factors, the solver adds the pseudo-time term
and the turbulence scaling there, and
:meth:`~rans_warp.linalg.precond.Preconditioner.update` factors it in place
(:mod:`rans_warp.linalg.precond.staged`). The operations are those on a
separate matrix, so the results are the same to the last bit (tested).

A steady run with ``ilu0``, ``ilu0_colored`` or ``iluk`` therefore holds two matrices, the
Jacobian and the factors, for any ``cfl_cap`` and any number of partitions
(the factors of a partition are copied directly from the rows and columns of
its subdomain). ``ilub`` is the same on one partition; on several it also
keeps the subdomain matrix, which it multiplies with. ``ilu0_iterative``,
``line``, ``line_gs`` and the block-Jacobi kinds do not factor in place: with a
dual CFL number or on several partitions they hold one more matrix.

.. _sec-single-factors:

Factors in single precision
^^^^^^^^^^^^^^^^^^^^^^^^^^^

The factors only have to approximate the matrix, and ILU(0) drops far more than
the last digits of a double. With ``ilu_precision = "single"``
(:attr:`~rans_warp.solver.ptc.PTCSettings.ilu_precision`; also in ``[adjoint]`` and
``[lfd]``) the blocks of :math:`L`, :math:`U` and :math:`U_{ii}^{-1}` of ``ilu0``,
``ilu0_colored``, ``iluk``, ``ilub`` and ``ilu0_iterative`` are stored in single precision, half the
memory. The default is ``"double"``.

Only the stored numbers are rounded, by a relative :math:`6\times10^{-8}`:

* The matrix, all vectors and the residuals stay in double precision, and so does every
  operation of the factorization and of the triangular solves. GMRES measures its
  convergence on :math:`\|b-Ax\|` with the double-precision matrix, so the solutions
  reach the same tolerances, :math:`10^{-11}` included (tested), and the nonlinear
  residual drops as far.
* The preconditioner is the exact inverse of slightly different factors: still one
  fixed matrix, linear to double-precision round-off, so one set of Krylov vectors is
  enough as before (:ref:`sec-one-basis`).
* The matrix to factor is built in the storage of the factors (:ref:`sec-staged`), so
  the pseudo-time term, the residual smoothing and the scaling of the turbulence
  unknown are added to blocks that are already rounded.

What can change is the number of Krylov vectors. On ordinary cases it does by one or
two (:doc:`../verification/index`). Where the factors amplify strongly, it depends on
round-off in double precision too, and rounding to single precision moves it by more.
Vectors of GMRES(80) to a tolerance of :math:`10^{-3}` with ILU(0), for four matrices of
the turbulent flat plate (first cell :math:`2\times10^{-6}`), with the factors in double
precision, in single precision, and in single precision with five random roundings:

.. list-table::
   :header-rows: 1

   * - CFL number
     - double
     - single
     - random roundings
   * - :math:`6.7\times10^3`
     - 150
     - 150
     - 68, 70, 72, 73, 77
   * - :math:`9.0\times10^3`
     - 79
     - 133
     - 80, 141, 143, 160, 318
   * - :math:`1.2\times10^4`
     - 146
     - 141
     - 146, 149, 152, 227, 230
   * - :math:`1.3\times10^4`
     - 139
     - 145
     - 80, 137, 144, 145, 148

Single precision can thus cost vectors in a single solve of such a case. Over the whole
flat plate run it did not (:doc:`../verification/index`). If the linear solves of
a case reach ``linear_maxiter`` only in single precision, use the default.

On a GPU the triangular solves gain time, but a factorization with fill takes longer: on
ONERA M6 (L40S) the solves were 7 to 9 % faster and the set-up of ILU(1) and ILU(2) took 1.5
times as long (:doc:`../verification/index`). On the high-lift wing of ``cases/HLPW6-TC1``, whose
residual stalls in either precision, the only run with single precision converged worse than the
one with double precision. The factors do not explain it: from the same two states and at CFL
numbers of 100, :math:`10^3` and :math:`10^4`, the solves with double and single precision differ by at
most three vectors and 6 % in the linear residual. Runs on a GPU differ by round-off, because the
contributions of the cells are added in any order, and such a case magnifies that.

On multiple GPUs, preconditioners act only within each partition (block
Jacobi / additive Schwarz between partitions).

.. _sec-linearized-solves:

Solves without the time term
----------------------------

The adjoint, tangent sensitivities and the linearized frequency domain solve

.. math::

   J x = b, \qquad J^T y = c

with the exact Jacobian at a converged state
(:class:`~rans_warp.solver.linearized.LinearizedSolver`). There is no pseudo-time
term, and the tolerance is much tighter than in a Newton step.

* **Exact matrix.** :math:`J` is assembled with every coefficient differentiated
  (:doc:`spatial_discretization`). With the reconstructed viscous flux or SA-RC it does not
  fit on the pattern: :math:`J^T y = c` then uses reverse-mode products, preconditioned by the
  frozen-coefficient matrix, and :math:`J x = b` is not available.
* **Transpose.** P1 patterns are structurally symmetric, so :math:`J^T` is stored as a matrix
  on the same pattern (:class:`~rans_warp.linalg.bsr_tools.BlockTranspose`) and gets its own
  factorization. Products and triangular solves run the forward kernels.
* **Scaling.** The Krylov solver works on :math:`D^{-1} J D`,
  :math:`D = \operatorname{diag}(1,1,1,1,1,C)`, as in the steady solver, and on its transpose
  :math:`D J^T D^{-1}`. The tolerance applies to the scaled residual.
* **Preconditioner.** ILU(k), by default with :math:`k = 1`. ILU(0) does not converge on the
  turbulent flat plate and takes almost twice the vectors on the ONERA M6 wing, where it is nevertheless the
  fastest on a GPU (:ref:`sec-results-linearized`).

For matching right-hand sides :math:`c \cdot x = b \cdot y`: a sensitivity computed both ways
shows the error of the linear solves, because the two systems share no Krylov
vectors. The error of single components can be far above the residual tolerance: up
to :math:`10^5` times on a 450-node turbulent plate, where a tolerance of 1e-10 left
relative errors of 1e-5.
