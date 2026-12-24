Turbulence model
================

.. admonition:: Status

   SA-neg (with the :math:`f_{t2}` terms, "all terms") is implemented in
   :mod:`rans_warp.physics.sa_neg` and :mod:`rans_warp.discretization.rans`
   (milestone M6, part 1), and so are the RC and QCR2000 corrections, alone
   or together (M6). CC is still to do. The definitions are those of the
   NASA Turbulence Modeling Resource :cite:p:`tmr`.

Spalart-Allmaras, negative variant (SA-neg)
-------------------------------------------

The one-equation model of :cite:t:`spalart1992`, in the "SA-neg" form of
:cite:t:`allmaras2012`, is used without the trip term. Its conservative
compressible form is

.. math::

   \frac{\partial (\rho\tilde\nu)}{\partial t}
   + \frac{\partial (\rho u_j \tilde\nu)}{\partial x_j}
   = \rho\,(P - D)
   + \frac{1}{\sigma}\left[
       \frac{\partial}{\partial x_j}\left((\mu + \rho\tilde\nu f_n)
       \frac{\partial\tilde\nu}{\partial x_j}\right)
       + c_{b2}\,\rho\,\frac{\partial\tilde\nu}{\partial x_i}\frac{\partial\tilde\nu}{\partial x_i}
     \right]
   - \frac{1}{\sigma}(\nu + \tilde\nu f_n)\frac{\partial\rho}{\partial x_i}\frac{\partial\tilde\nu}{\partial x_i},

with :math:`f_n = 1` for :math:`\tilde\nu \ge 0`. The eddy viscosity is
:math:`\mu_t = \rho\tilde\nu f_{v1}` for :math:`\tilde\nu \ge 0` and
:math:`\mu_t = 0` otherwise.

**Positive branch** (:math:`\tilde\nu \ge 0`), with :math:`\chi = \tilde\nu/\nu`:

.. math::

   P = c_{b1}(1 - f_{t2})\,\tilde S\,\tilde\nu, \qquad
   D = \Big(c_{w1} f_w - \frac{c_{b1}}{\kappa^2} f_{t2}\Big) \left(\frac{\tilde\nu}{d}\right)^2,
   \qquad f_{t2} = c_{t3}\, e^{-c_{t4}\chi^2},

   f_{v1} = \frac{\chi^3}{\chi^3 + c_{v1}^3}, \quad
   f_{v2} = 1 - \frac{\chi}{1 + \chi f_{v1}}, \quad
   \bar S = \frac{\tilde\nu f_{v2}}{\kappa^2 d^2},

   \tilde S = \begin{cases}
     \Omega + \bar S, & \bar S \ge -c_{v2}\,\Omega \\[4pt]
     \Omega + \dfrac{\Omega\,(c_{v2}^2\,\Omega + c_{v3}\,\bar S)}{(c_{v3} - 2c_{v2})\,\Omega - \bar S}, & \bar S < -c_{v2}\,\Omega
   \end{cases}

   r = \min\left(\frac{\tilde\nu}{\tilde S\,\kappa^2 d^2},\, 10\right), \quad
   g = r + c_{w2}(r^6 - r), \quad
   f_w = g\left(\frac{1 + c_{w3}^6}{g^6 + c_{w3}^6}\right)^{1/6},

where :math:`\Omega` is the vorticity magnitude. The modified
:math:`\tilde S` keeps the production positive.

**Negative branch** (:math:`\tilde\nu < 0`):

.. math::

   P = c_{b1}(1 - c_{t3})\,\Omega\,\tilde\nu, \qquad
   D = -c_{w1}\left(\frac{\tilde\nu}{d}\right)^2, \qquad
   f_n = \frac{c_{n1} + \chi^3}{c_{n1} - \chi^3}.

Negative :math:`\tilde\nu` can appear during transients and on coarse grids;
this branch keeps the solution well behaved without clipping, which would
spoil Newton convergence.

**Constants:**
:math:`c_{b1} = 0.1355`, :math:`\sigma = 2/3`, :math:`c_{b2} = 0.622`,
:math:`\kappa = 0.41`, :math:`c_{w1} = c_{b1}/\kappa^2 + (1 + c_{b2})/\sigma`,
:math:`c_{w2} = 0.3`, :math:`c_{w3} = 2`, :math:`c_{v1} = 7.1`,
:math:`c_{v2} = 0.7`, :math:`c_{v3} = 0.9`, :math:`c_{t3} = 1.2`,
:math:`c_{t4} = 0.5`, :math:`c_{n1} = 16`. ``ft2 = false``
(:class:`~rans_warp.physics.sa_neg.SAModel`) drops the :math:`f_{t2}` terms
(SA-neg-noft2).

Nondimensional form
-------------------

With the scales of :doc:`governing_equations`, :math:`\tilde\nu` is measured
in units of :math:`\nu_\infty = \mu_\infty/\rho_\infty`, so that
:math:`\chi = \rho\tilde\nu/\mu` and the free-stream value is
:math:`\rho\tilde\nu = \chi_\infty` (3 in DPW-8 and the TMR). Every term
that carries :math:`\nu_\infty` gets the factor :math:`c_\mu = M_\infty/Re`:
the diffusion and cross-diffusion terms,
:math:`\bar S = c_\mu\tilde\nu f_{v2}/(\kappa^2 d^2)`,
:math:`r = c_\mu\tilde\nu/(\tilde S\kappa^2 d^2)` and the destruction
:math:`D = c_\mu(\dots)(\tilde\nu/d)^2`, with :math:`\Omega` in units of
:math:`a_\infty/L` and :math:`d` in grid units. The eddy viscosity
:math:`\mu_t = \rho\tilde\nu f_{v1}` (units :math:`\mu_\infty`) enters the
stress as :math:`c_\mu(\mu + \mu_t)` and the heat flux as
:math:`c_\mu/(\gamma-1)\,(\mu/Pr + \mu_t/Pr_t)`, :math:`Pr_t = 0.9`.

Discretization
--------------

The SA equation is the sixth row of the coupled SUPG system
(:doc:`spatial_discretization`):

* convection :math:`\rho\mathbf u\tilde\nu` is part of the Euler flux, so it
  is upwinded by the SUPG term and the characteristic far-field flux;
* the diffusion :math:`(c_\mu/\sigma)(\mu + \rho\tilde\nu f_n)\nabla\tilde\nu`
  is the sixth component of the viscous flux (Galerkin form, and part of the
  reconstructed :math:`\nabla\cdot F^v` in the strong residual);
* the source (production, destruction, :math:`c_{b2}` and density
  cross terms) enters as :math:`-\int\phi_i S(U_h, \nabla U_h, d_h)\,d\Omega`
  with the nodal wall distance interpolated linearly, and as :math:`-S` in the
  SUPG strong residual;
* :math:`\tau_e` gets the SA diffusivity and the source stiffness
  :math:`|\partial S/\partial(\rho\tilde\nu)|` at the cell center in its last
  diagonal entry;
* no-slip walls impose :math:`\rho\tilde\nu = 0` strongly.

The Jacobian of the Galerkin source and of the turbulent viscous flux is
exact (hand-written forward mode, checked against complex-step derivatives);
the source in the SUPG strong residual is frozen with :math:`\tau_e`, as is
the reconstructed viscous flux. No clipping or limiting of :math:`\tilde\nu`
is applied: the negative branch handles undershoots.

.. _sec-sa-slope-jump:

*Slope at* :math:`\tilde\nu = 0`. The production slopes of the two branches are :math:`c_{b1}(1-f_{t2})\omega` and
:math:`c_{b1}(1-c_{t3})\omega`. They are equal with the :math:`f_{t2}` term, as :math:`f_{t2}(0)=c_{t3}`. Without it
(``ft2 = false``, to compare with SU2) the slope jumps from :math:`-0.2\,c_{b1}\omega` to :math:`c_{b1}\omega`, and with RC wherever
:math:`f_{r1}\neq 1`. The source itself stays continuous, but :math:`\tau_e` contains the slope, so the residual has a small step
where :math:`\tilde\nu` changes sign at a cell center. A solution can then fall into the step: the
residual stalls at its height, and Newton's method alternates between the two sides. On ONERA M6 without
:math:`f_{t2}` this happened in one cell at 4e-6 of the initial residual, for one of the shapes in
:ref:`sec-results-adjoint`. Use the default ``ft2 = true`` for gradients and design.

Rotation/curvature correction (SA-RC)
-------------------------------------

Following :cite:t:`shur2000`, the production term of the positive branch
becomes :math:`c_{b1}(f_{r1} - f_{t2})\tilde S\tilde\nu`, with the rotation
function

.. math::

   f_{r1} = (1 + c_{r1})\,\frac{2 r^*}{1 + r^*}\left[1 - c_{r3}\tan^{-1}(c_{r2}\,\tilde r)\right] - c_{r1},
   \qquad r^* = \frac{S}{\omega},

.. math::

   \tilde r = \frac{2\,\omega_{ik} S_{jk}}{D^4}\,\frac{D S_{ij}}{Dt},
   \qquad S_{ij} = \tfrac12\Big(\frac{\partial u_i}{\partial x_j} + \frac{\partial u_j}{\partial x_i}\Big),
   \qquad \omega_{ij} = \tfrac12\Big(\frac{\partial u_i}{\partial x_j} - \frac{\partial u_j}{\partial x_i}\Big),

:math:`S^2 = 2S_{ij}S_{ij}`, :math:`\omega^2 = 2\omega_{ij}\omega_{ij}`
(:math:`\omega = \Omega`, the vorticity magnitude) and
:math:`D^2 = \tfrac12(S^2 + \omega^2)`. Constants: :math:`c_{r1} = 1`,
:math:`c_{r2} = 12`, :math:`c_{r3} = 1`. The production can become negative
(:math:`f_{r1} = -1` in solid-body rotation); :math:`f_{r1} = 1` in plane
shear. The negative branch is unchanged.

The implementation covers steady flows in a non-rotating frame:
:math:`DS_{ij}/Dt = u_k\,\partial_k S_{ij}`, without the time derivative,
which the TMR requires for time-dependent flows (to be added with URANS,
M8), and without the frame-rotation terms. :math:`2r^*/(1 + r^*)` is
evaluated as :math:`2S/(S + \omega)`, set to 1 where both vanish, and
:math:`\tilde r = 0` where :math:`D = 0`, so the correction is inactive in
uniform flow.

**Discretization.** :math:`\partial_k S_{ij}` needs second derivatives of the
velocity, which vanish inside linear elements. The velocity Hessian is
recovered at every node by a weighted least-squares fit of a quadratic
polynomial to the velocity differences :math:`\mathbf u_m - \mathbf u_i` at
its neighbors (weights :math:`1/|\mathbf x_m - \mathbf x_i|^2`; one ring of
neighbors, two at boundary nodes and where one ring has fewer than 18 nodes,
since the fit has nine unknowns), interpolated to the quadrature points, and
:math:`\partial_k S_{ij} = (\partial_k\partial_j u_i + \partial_k\partial_i u_j)/2`
(:meth:`~rans_warp.discretization.rans.RANSDiscretization.velocity_hessian`).
The fit is exact for quadratic velocities and first-order accurate on any
mesh. A first attempt that differentiated the patch-recovered velocity
gradient was not: the recovered gradient converges at only first order on
pyramid meshes (1.3 on tetrahedra), so its derivative did not converge, and
the manufactured-solution order on pyramids fell to 1.7. The strain rate,
vorticity and velocity in :math:`f_{r1}` are those of the P1 solution. The
Hessian is evaluated with the other frozen coefficients of a Newton step
(:attr:`~rans_warp.discretization.euler.CellCoefficients.rc_hessian`) and held
fixed in the Jacobian, which is otherwise exact. :math:`\tau_e` uses
:math:`f_{r1}` without the :math:`\tilde r` term. The manufactured solutions
keep second order (:doc:`../verification/index`), with :math:`f_{r1}`
between :math:`-1.9` and :math:`3.4` over the box.

Quadratic constitutive relation (QCR2000)
-----------------------------------------

Following :cite:t:`spalart2000qcr`, the Boussinesq turbulent stress
:math:`\tau_{ij}` is replaced by

.. math::

   \tau_{ij}^{QCR} = \tau_{ij} - c_{cr1}\left(O_{ik}\,\tau_{jk} + O_{jk}\,\tau_{ik}\right),
   \qquad
   O_{ik} = \frac{\partial u_i/\partial x_k - \partial u_k/\partial x_i}
                 {\sqrt{\dfrac{\partial u_m}{\partial x_n}\dfrac{\partial u_m}{\partial x_n}}},
   \qquad c_{cr1} = 0.3.

Here :math:`\tau_{ij}` is the turbulent (eddy-viscosity) part of the stress
only; the laminar stress and the heat flux are unchanged, and the stress work
in the energy equation uses the modified stress. :math:`O_{ik} = 0` where the
velocity gradient vanishes, and the correction vanishes with
:math:`\mu_t` (:math:`\tilde\nu < 0`). It is part of the viscous flux
(:func:`rans_warp.physics.viscous.viscous_flux`), so the Galerkin term, its
exact Jacobian, the reconstructed strong residual and the wall forces include
it. In plane shear :math:`\partial u/\partial y = a` it adds the normal
stresses :math:`\mp 2c_{cr1}\mu_t a` to :math:`\tau_{xx}` and
:math:`\tau_{yy}` and leaves :math:`\tau_{xy}` unchanged.

This captures the stress anisotropy that drives corner-flow separation
(wing-body junctions in DPW-8, slat/flap brackets in HLPW-6).

Compressibility correction (CC)
-------------------------------

Following :cite:t:`spalart2000cc`, the term

.. math::

   -\,C_5\,\rho\,\frac{\tilde\nu^2}{a^2}\,
   \frac{\partial u_i}{\partial x_j}\frac{\partial u_i}{\partial x_j},
   \qquad C_5 = 3.5,

is added to the right-hand side of the SA equation, where :math:`a` is the
local speed of sound. It reduces eddy viscosity in high-speed shear layers.

Model options
-------------

The corrections are independent switches
(:class:`~rans_warp.physics.sa_neg.SAModel`: ``rc``, ``qcr2000``, ``ft2``), and
the model names of the TMR combine them, e.g. ``SA-neg-RC``,
``SA-neg-QCR2000`` or ``SA-neg-RC-QCR2000``. Case files accept any order and
spelling (:func:`~rans_warp.physics.sa_neg.parse_model_name`): ``"sa-rc"``,
``"sarc"``, ``"saqcr"``, ``"sa-rc-qcr"`` and ``"SA-neg-RC-QCR2000"`` all work,
``neg`` is implied (the base model is always SA-neg) and ``qcr`` means
QCR2000. Wall distance :math:`d` is
the exact distance to the no-slip wall surface
(:func:`rans_warp.mesh.wall_distance.wall_distance`): a Warp BVH query on the
triangulated wall selects the nearest face in single precision, and the
distance to it and its neighbors is then evaluated in double precision (see
:doc:`../developer_guide/warp_usage`).
