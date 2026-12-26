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

The sizes are then limited (``h_min``, ``h_max``, Tucanos only) and their growth from an edge to the next is limited by ``gradation``; this adds cells, so the constant is determined twice.

This metric controls the interpolation error of one field, not the error of a force. The metric for a force coefficient, weighted with the adjoint, is
milestone M21.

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
