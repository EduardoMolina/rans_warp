Mesh adaptation
===============

``rans-warp adapt`` repeats four steps: converge the flow, compute a metric from the solution, remesh, interpolate the solution to
the new mesh (:mod:`rans_warp.adaptation`; use: :ref:`sec-adapt`). The third is done by other programs, Tucanos or refine.

.. _sec-adaptation-metric:

The metric
----------

A metric :math:`\mathcal M(x)`, a symmetric positive definite matrix at every node, says which edges are wanted: those with
:math:`e^T\mathcal M e = 1`. Its eigenvectors are the directions of the cells and its eigenvalues :math:`h_i^{-2}` their sizes. The error of the linear
interpolation of a field :math:`f` is governed by its Hessian :math:`H`. Among the metrics with the same number of nodes, the one that minimizes the
:math:`L^p` norm of this error is :cite:p:`loseille2011`

.. math::

   \mathcal M = C\,\det(|H|)^{-1/(2p+3)}\,|H| ,

with :math:`|H|` the Hessian with the absolute values of its eigenvalues and the constant :math:`C` set by the number of cells. The field is the Mach number,
which varies in boundary layers, wakes and shocks. The determinant decides how the cells are shared between strong
and weak features: for :math:`p\to\infty` the largest error counts and most cells go to the strongest feature, for small :math:`p` weak ones get more.
Since :math:`H` does not exist for a linear field, it is recovered from the nodal values (by :math:`L^2` projection of gradients in Tucanos and
refine). On a first mesh that does not resolve a layer the recovered Hessian is spread over the cells next to it. The layer is therefore found over several adaptations and
not in one.

**How far the wall is resolved.** In the logarithmic layer the Mach number is :math:`M\sim(u_\tau/\kappa a)\ln y`, so that :math:`|H_{nn}|\sim y^{-2}`. With the same curvatures along the wall, the metric
asks for a height :math:`h_n\sim c\,y^{1-1/(2p+3)}`: :math:`c\,y^{10/11}` for :math:`p=4`. As long as the first cell of height :math:`y` is in this layer, each adaptation makes it lower by a nearly constant factor
that approaches 1, and the height stays at the :math:`y` with :math:`c\,y^{-1/11}=1`. Before the viscous sublayer is reached, a mesh of a given size therefore stops at some :math:`y^+`, and more repetitions do not help.
The exponent is so close to 1 that this :math:`y` depends very strongly on :math:`c\sim N^{-1/2}` and with it on the number of cells :math:`N`. ``wall_spacing`` (:ref:`sec-adaptation-walls`) avoids the wait.

The sizes are then limited (``h_min``, ``h_max``, Tucanos only) and their growth from an edge to the next is limited by ``gradation``; this adds cells, so the constant is determined twice.

This metric controls the interpolation error of one field, not the error of a force. The metric for a force coefficient, weighted with the adjoint, is
milestone M21.

.. _sec-adaptation-walls:

Curved walls
------------

The remesher takes its geometry from triangles, by default those of the first mesh. New nodes are put on them, and a curved wall keeps the facets of
the first mesh. ``surface`` names a separate, finer triangulation instead. Its triangles are the geometry, so that its distance from the real
surface, :math:`h^2/(8R)` for edges :math:`h` on a radius :math:`R`, bounds what the loop can reach. Edges between markers are kept. An edge inside a marker is not: nodes slide over
it and round it off, so that a trailing edge has to lie between two markers. A warning names markers with such edges.

Nodes on the geometry are not enough. The Mach number is zero on the whole wall, so its Hessian says nothing about the curvature of the wall, and the remesher makes edges
along it as long as the flow allows. The faces then cut through the body. ``surface_tol`` (:math:`\varepsilon`) limits the edges along the two principal directions of the curvature to

.. math::

   h_i = \sqrt{3 R_i\,\varepsilon} .

The center of an equilateral triangle on a sphere is :math:`h^2/(6R)` from it, on a cylinder half of that, and the remesher accepts edges up to :math:`\sqrt2` times longer than asked for.
The size normal to the wall is the smaller of the two. This metric holds as an upper bound of the sizes at the walls, grows into the volume with ``gradation``, and its
cells count in ``cells``. A number of edges per radius would not do: the distance would then grow with :math:`R`, and gently curved panels would be the worst.

**Height of the first cells.** ``wall_spacing`` prescribes the size :math:`h` normal to the no-slip walls as a second upper bound, with ``h_max`` in all other directions. It grows into the
volume with ``gradation`` until the metric of the Mach number is finer. The normal at a node is that of its wall. At an edge between two walls with the angle
:math:`\theta` between their normals, :math:`\sum n\,n^T` has the eigenvalues :math:`1\pm\cos\theta`, and the height is asked for along the eigenvectors with an eigenvalue above 1/2. That is one direction at a sharp
trailing edge, whose normals are nearly opposite, and two at a corner of 90 degrees. Two bounds apply:

* One adaptation asks for no less than a quarter of the present height. The remesher interpolates the metric in the old cells, between a small size at the wall and a large one
  above it, and would fill a tall cell with many more layers than the growth needs.
* On a wall with the radius of curvature :math:`R` the normals of two neighbouring nodes differ. An edge of length :math:`\ell` along the wall then has the component :math:`\ell^2/(2R)` normal to it and is too long in the
  metric for :math:`\ell` above about :math:`\sqrt{2Rh}`. Low cells on a curved wall are therefore also short, whatever the flow needs, and their number grows as :math:`h^{-1/2}` for one curved direction and as
  :math:`h^{-1}` for two, as on a wing tip. The height is raised until the metric at the walls needs at most half of ``cells``, and falls again as ``cells`` grows.

.. _sec-adaptation-interpolation:

Interpolation and the next run
------------------------------

The conservative variables are interpolated linearly in the old mesh. This does not keep the values at walls exactly,
since the nodes of the new mesh lie elsewhere. The driver therefore imposes the strong boundary conditions on the interpolated state: no velocity
and no working turbulence variable at a no-slip wall, the wall temperature at an isothermal one, all at the interpolated pressure.

The interpolated state has a small residual, and a tolerance relative to it would ask for more with every better start. The tolerance and the
reported residuals therefore refer to the residual of the free stream on the same mesh, as in a run from the free stream.

The first CFL number is ``restart_cfl``, not the last one of the run before: a shock interpolated to other cells is no solution there, and too large a first step
stalls. If a run does not converge it is repeated from the same start with a tenth of that CFL number.
