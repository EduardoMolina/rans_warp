Elements, quadrature and geometry
=================================

.. admonition:: Status

   Implemented in milestone M1 (:mod:`rans_warp.mesh.reference`,
   :mod:`rans_warp.mesh.geometry`, :mod:`rans_warp.mesh.connectivity`).

Cell types and node ordering
----------------------------

Four linear cell types are supported: tetrahedra (4 nodes), pyramids (5),
prisms (6) and hexahedra (8). Nodes are stored in the CGNS (SIDS) order
(:mod:`rans_warp.mesh.elements`). For a positively oriented cell, the first
face (base) is ordered counter-clockwise when seen from the rest of the cell:
its right-hand normal points into the cell, toward the apex (tetrahedron,
pyramid) or the top face (prism, hexahedron).

For these linear cells the CGNS order is also the VTK order, and therefore
the SU2 order. This was checked with VTK 9.7: a CGNS-ordered cell of every
type has a positive VTK volume, and the mirrored order a negative one. A test
(``test_vtk_volumes_match``) compares VTK's volumes with ours on distorted
meshes. Cells with the opposite orientation in an input file are detected by
their negative volume and reordered (:func:`rans_warp.mesh.geometry.fix_orientation`).

Reference elements and P1 basis
-------------------------------

.. list-table::
   :header-rows: 1
   :widths: 15 40 45

   * - Cell
     - Reference domain
     - Shape functions
   * - Tetrahedron
     - :math:`\xi,\eta,\zeta\ge0,\ \xi+\eta+\zeta\le1` (volume 1/6)
     - :math:`1-\xi-\eta-\zeta,\ \xi,\ \eta,\ \zeta`
   * - Pyramid
     - base :math:`[-1,1]^2` at :math:`\zeta=0`, apex :math:`(0,0,1)` (volume 4/3)
     - rational, see below
   * - Prism
     - triangle :math:`\xi,\eta\ge0,\ \xi+\eta\le1` times :math:`\zeta\in[-1,1]` (volume 1)
     - :math:`L_k(\xi,\eta)\,(1\mp\zeta)/2`, :math:`L = (1-\xi-\eta,\ \xi,\ \eta)`
   * - Hexahedron
     - :math:`[-1,1]^3` (volume 8)
     - :math:`\tfrac18(1+\xi_a\xi)(1+\eta_a\eta)(1+\zeta_a\zeta)`

The P1 space on a pyramid cannot be polynomial while matching the linear
triangles and bilinear quadrilateral on its faces. The rational basis of
Bedrosian is used:

.. math::

   N_a = \tfrac14\left[(1+\xi_a\xi)(1+\eta_a\eta) - \zeta
         + \xi_a\eta_a\,\frac{\xi\eta\zeta}{1-\zeta}\right],\quad a = 0..3,
   \qquad N_4 = \zeta .

With the collapsed coordinates :math:`\xi = (1-\zeta)a,\ \eta = (1-\zeta)b`,
:math:`a, b \in [-1, 1]`, it becomes the trilinear function
:math:`\tfrac14(1-\zeta)(1+\xi_a a)(1+\eta_a b)`. It is continuous with the
neighbouring tetrahedra and hexahedra and reproduces linear functions exactly.
Its gradient is undefined at the apex itself, which is never a quadrature
point.

For every cell type the basis satisfies (verified by the tests):
:math:`\sum_a N_a = 1`, :math:`\sum_a \mathbf x_a N_a = \mathbf x` (linear
reproduction), :math:`N_a(\boldsymbol\xi_b) = \delta_{ab}`, and its gradients
match finite differences.

Quadrature
----------

Integrals over a reference cell use Gauss conical-product rules:
Gauss-Legendre points in tensor directions and Gauss-Jacobi points (weight
:math:`(1-x)^\alpha`) in collapsed directions, which absorbs the Jacobian of
the collapse:

* tetrahedron: :math:`x = u(1-v)(1-w),\ y = v(1-w),\ z = w`, Jacobian
  :math:`(1-v)(1-w)^2` (Legendre in :math:`u`, Jacobi :math:`\alpha=1` in :math:`v`,
  :math:`\alpha=2` in :math:`w`);
* prism: triangle :math:`x = u(1-v),\ y = v` (Jacobi :math:`\alpha=1` in :math:`v`)
  times Legendre in :math:`\zeta`;
* pyramid: :math:`\xi = (1-w)a,\ \eta = (1-w)b,\ \zeta = w` (Legendre in
  :math:`a, b`, Jacobi :math:`\alpha=2` in :math:`w`);
* hexahedron: tensor Gauss-Legendre.

With :math:`n` points per direction a rule integrates all polynomials of
total degree :math:`\le 2n-1` exactly; a degree-:math:`d` rule uses
:math:`n = \lceil (d+1)/2 \rceil`. For tetrahedra the symmetric 1-point
(degree 1) and 4-point (degree 2) rules are used instead. The default is
degree 2: 4 points on tetrahedra and 8 on the other cells. Exactness is
tested for every monomial up to degree 6 on all four cells.

Geometry
--------

Each cell is mapped from its reference cell with its own shape functions
(isoparametric mapping):

.. math::

   \mathbf x(\boldsymbol\xi) = \sum_a \mathbf x_a N_a(\boldsymbol\xi), \qquad
   J_{ij} = \frac{\partial x_i}{\partial\xi_j} = \sum_a x_{a,i}\frac{\partial N_a}{\partial\xi_j}, \qquad
   \nabla N_a = J^{-T}\nabla_\xi N_a,

and integrals are evaluated as

.. math::

   \int_e f\, d\Omega \approx \sum_q w_q\, \det J(\boldsymbol\xi_q)\, f(\boldsymbol\xi_q).

Since the basis reproduces linear functions, the computed gradient of a
linear field is exact on any (distorted) cell. Derived quantities:

* **cell volume** :math:`V_e = \sum_q w_q \det J_q`, and the minimum of
  :math:`\det J_q` as validity measure (a non-positive value means a tangled
  or inverted cell);
* **lumped (dual) nodal volume** :math:`V_i = \sum_e \int_e N_i\, d\Omega`, the
  row sum of the consistent mass matrix, used for the lumped mass matrix and
  the local pseudo-time step;
* **boundary area vectors**: for a triangle
  :math:`\tfrac12(\mathbf x_1-\mathbf x_0)\times(\mathbf x_2-\mathbf x_0)`; for a
  (possibly warped) bilinear quadrilateral the exact vector area
  :math:`\tfrac12(\mathbf x_2-\mathbf x_0)\times(\mathbf x_3-\mathbf x_1)`.

All of these are computed by table-driven Warp kernels: the shape-function
values and reference gradients at the quadrature points of each cell type
are uploaded once per device, and one kernel serves every cell type.

Sparsity pattern of the Jacobian
--------------------------------

With continuous P1 elements, nodes :math:`i` and :math:`j` are coupled when
they share a cell. The pattern (including the diagonal) is built once with
Warp's ``bsr_set_from_triplets`` from one triplet per (cell, row node,
column node), which Warp compacts into rows with sorted columns. For each
cell, the position of each of its :math:`n_v^2` couplings in the block array
is then found by binary search and stored (*element-to-block map*). Element
kernels use this map to add their contributions directly into the matrix
values, so no symbolic work is repeated during Newton iterations.

On tetrahedral meshes rows hold about 15 blocks on average (14.6 on a
structured 60³ split into 1.3 million tetrahedra).
