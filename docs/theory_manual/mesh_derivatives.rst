Mesh derivatives and mesh motion
================================

Shape design needs the change of a coefficient with the shape of the walls, and the linearized frequency-domain solver the
change of the residual with a mesh that moves. Both split into two parts: the derivative of the discrete residual
with respect to the node positions, and the motion of the volume nodes with the wall.

.. _sec-mesh-derivatives:

Derivatives with respect to the node positions
----------------------------------------------

At a fixed state the residual depends on the coordinates :math:`\mathbf x` directly and through the wall distance
:math:`d(\mathbf x)` of the turbulence model:

.. math::

   \frac{dR}{d\mathbf x} = \frac{\partial R}{\partial\mathbf x}\Big|_d
   + \frac{\partial R}{\partial d}\,\frac{\partial d}{\partial\mathbf x} .

**Transposed product** :math:`(dR/d\mathbf x)^T w` (:func:`~rans_warp.discretization.mesh_derivatives.residual_mesh_transpose`):
reverse mode through the residual kernels, as for :math:`J^Tw`, with the coordinates as inputs. Quantities computed
once per mesh, the cell widths of the Larsson shock capturing and the owner-cell gradients at open boundaries,
are recomputed by kernels inside the recording. No term is left out, and no step size is involved.

**Wall distance.** The distance to the closest wall point, :math:`d=\min_w|\mathbf x-\sum_k w_k\mathbf x_k|`, is a
minimum over the weights :math:`w` of the nodes of a wall face. To first order its change does not involve that of the weights:

.. math::

   \delta d = \mathbf n\cdot\Big(\delta\mathbf x-\sum_k w_k\,\delta\mathbf x_k\Big), \qquad
   \mathbf n = \Big(\mathbf x-\sum_k w_k\mathbf x_k\Big)/d .

Every node of the mesh is coupled to a wall face this way, also across partitions, so this step uses the global mesh.

**Forward product** :math:`(dR/d\mathbf x)\,\hat{\mathbf x}` (:func:`~rans_warp.discretization.mesh_derivatives.residual_mesh_product`):
a fourth-order central difference along the displacement field, because Warp has no forward mode. The step limits the
strain of the mesh edges, not the displacement, so that boundary-layer cells are resolved.

Shape gradients
---------------

With the adjoint :math:`\lambda` of a coefficient,

.. math::

   \frac{dC}{d\mathbf x} = \frac{\partial C}{\partial\mathbf x} - \lambda^T\frac{dR}{d\mathbf x} .

The viscous force is minus the weak-form residual at the wall nodes, so :math:`\partial C/\partial\mathbf x` holds a
transposed product of the same kind. Rows of strong conditions do not depend on the mesh. Both combine into one sweep through the
weak-form residual with the multipliers :math:`\Lambda` of the plotted adjoint field (zero in strong rows,
:math:`\boldsymbol\ell_i` in the momentum rows of the walls):

.. math::

   \frac{dC}{d\mathbf x} = \frac{\partial C}{\partial\mathbf x}\Big|_{\mathbf R_i} - \Lambda^T\frac{dR_w}{d\mathbf x},

where the first term is the pressure integral and the moment arms
(:func:`~rans_warp.solver.shape.shape_gradients`).

.. _sec-mesh-motion:

Mesh motion
-----------

The volume follows the wall by inverse-distance weighting :cite:p:`luke2012`: a volume node takes the weighted mean of
the affine motions of all wall nodes,

.. math::

   \delta\mathbf x = \frac{\sum_i w_i\,[\mathbf u_i + F_i(\mathbf x-\mathbf x_i)]}{\sum_i w_i + \sum_j w_j},
   \qquad w_i = \frac{A_i}{d_i^3}\Big(1+\frac{\ell^2}{d_i^2}\Big),

with :math:`A_i` the nodal wall area and :math:`j` the nodes of the fixed boundaries. The matrix :math:`F_i` carries
the tangents of the surface with its nodes and keeps the normal normal:

.. math::

   F = G - (G^T\mathbf n)\,\mathbf n^T, \qquad G = \sum_a\mathbf u_a\,(\nabla_\Gamma\phi_a)^T .

Cells at the wall therefore move almost rigidly with it. Nodes of symmetry planes stay in the plane, because the walls and
fixed boundaries are mirrored there. :math:`\ell` defaults to half the diagonal of the bounding box of the moving walls.

*Why this method.* Elastic analogies solve a linear system that is badly conditioned for cells of aspect ratio
:math:`10^5`, and radial basis functions one that is dense in the wall nodes, usually reduced to a subset with an
error at the wall. Inverse-distance weighting solves none and meets the wall displacement exactly. The sums
over all pairs of volume and boundary nodes suit a GPU.

*Linearity.* :cite:t:`luke2012` use finite rotations. Here :math:`F` is linear in :math:`\mathbf u`, so
:math:`\delta\mathbf x=W\mathbf u` with :math:`W` fixed by the undeformed mesh. Its transpose
(:meth:`~rans_warp.mesh.motion.MeshMotion.transpose`) gives the gradient in the wall nodes exactly,

.. math::

   \frac{dC}{d\mathbf u} = W^T\frac{dC}{d\mathbf x},

at any deformed state. The price: a rotation by :math:`\theta` stretches the first cells by
:math:`1/\cos\theta` (1.5 % at 10 degrees, 4 % at 15).

Limits
------

* The sums take (volume nodes) x (boundary nodes) operations. On one CPU core that is a second for ONERA M6 (46,417 nodes); a
  grid with millions of nodes needs a GPU. No tree or subset is used.
* All nodes of the moving walls are free, so the raw gradient in :math:`\mathbf u` is not smooth and depends on the node
  spacing. For plots divide by the area (:func:`~rans_warp.solver.shape.surface_sensitivity`); for design use a
  smooth parametrization (M14).
* Markers that are neither moving nor symmetry planes are fixed. A wall that ends at a fixed boundary must not move there.
