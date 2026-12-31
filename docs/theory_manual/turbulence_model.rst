Turbulence model
================

.. admonition:: Status

   SA-neg (with the :math:`f_{t2}` terms, "all terms") is implemented in
   :mod:`rans_warp.physics.sa_neg` and :mod:`rans_warp.discretization.rans`
   (milestone M6, part 1), and so are the RC and QCR2000 corrections, alone
   or together (M6). A wall function for grids without the viscous sublayer is
   described in :ref:`sec-wall-function`. CC is still to do. The definitions are those of the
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
* no-slip walls and wall functions impose :math:`\rho\tilde\nu = 0` strongly.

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
:ref:`sec-results-shape`. Use the default ``ft2 = true`` for gradients and design.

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

.. _sec-wall-function:

Wall function
-------------

With the boundary condition ``wall_function`` the first nodes off the wall may lie in the logarithmic layer
(:math:`y^+` of 30 to 300) instead of the viscous sublayer. The wall shear stress then comes from the law of the wall of
the SA model, and the velocity at the wall nodes is an unknown (a slip velocity). This is the node-centered formulation
of :cite:t:`carlson2016`: the wall function supplies the momentum and energy fluxes of a weak wall condition, its
derivatives are part of the Jacobian, and :math:`\tilde\nu = 0` stays a strong condition.

*Law of the wall.* Next to a wall the total shear stress is constant, and :math:`\tilde\nu = \kappa u_\tau y` is an
exact solution of the SA equation down to the wall :cite:p:`allmaras2012`. The momentum equation becomes

.. math::
   :label: eq-sa-law-of-the-wall

   \frac{du^+}{dy^+} = \frac{1}{1 + \chi f_{v1}(\chi)}
      = \frac{\chi^3 + c_{v1}^3}{\chi^4 + \chi^3 + c_{v1}^3}, \qquad \chi = \kappa y^+ .

Its integral has a closed form. With the roots :math:`\chi_k` of the denominator (two complex-conjugate pairs)

.. math::

   u^+(y^+) = \frac1\kappa\sum_{k=1}^4 \frac{\chi_k^3 + c_{v1}^3}{4\chi_k^3 + 3\chi_k^2}\,
      \ln\frac{\chi - \chi_k}{-\chi_k} .

It covers the sublayer (:math:`u^+ = y^+`), the buffer layer and the logarithmic layer
(:math:`\ln(y^+)/\kappa + 5.033`) without blending, and it is the profile that the wall-resolved SA solution tends to, so
the two boundary conditions agree on fine grids. RC, QCR2000 and :math:`f_{t2}` do not change it: in plane shear
:math:`f_{r1} = 1`, QCR2000 leaves the shear stress as it is, and the :math:`f_{t2}` terms cancel for this :math:`\tilde\nu`.

*Shear stress.* Every node of a wall face takes the state at its neighbor off the wall, the node of the adjacent cell that
shares an edge with it, at the height :math:`h` above the face. With :math:`\mathbf u_t` the velocity there, parallel to
the wall and relative to it, the friction velocity follows from

.. math::

   Re_h = \frac{|\mathbf u_t|\,h}{\nu_w} = y^+ u^+(y^+), \qquad
   \boldsymbol\tau_w = \frac{\mu_w}{h}\,g(Re_h)\,\mathbf u_t, \qquad g = \frac{y^+}{u^+} .

The factor form has no singularity where the flow separates or reattaches: :math:`g \to 1` as
:math:`\mathbf u_t \to 0`, which is the laminar formula. :math:`y^+u^+(y^+)` is convex, so Newton's method from the
upper bound :math:`Re_h/u^+(\sqrt{Re_h})` converges monotonically, to round-off in at most eight steps for
:math:`Re_h \le 10^{12}`.

*Compressibility.* The wall is adiabatic. Its temperature is the recovery temperature
:math:`T_w = T + Pr_t\frac{\gamma-1}{2}|\mathbf u_t|^2`; :math:`\rho_w = \gamma p/T_w` and :math:`\mu_w = \mu(T_w)`
enter the wall units, and the law of the wall applies to the velocity of :cite:t:`vandriest1951`,
:math:`u^* = |\mathbf u_t|\,\sin^{-1}(z)/z` with :math:`z^2 = 1 - T/T_w`.

*Residual.* The weak form takes the pressure flux of a wall and the traction of the wall on the fluid,

.. math::
   :label: eq-wall-function-residual

   R_i \mathrel{+}= \int_{\Gamma_w}\phi_i\,\big(0,\ p\,\mathbf n + \boldsymbol\tau_w,\
      \boldsymbol\tau_w\cdot\mathbf u_w,\ 0\big)^T d\Gamma,

with :math:`\mathbf u_w` the velocity of a moving wall and :math:`\boldsymbol\tau_w` interpolated from its values at the
nodes of the face. The other equations of the wall nodes are those of the interior. The friction therefore has the same
surface mass matrix as the viscous stress of a layer of hexahedra or prisms, and in the viscous sublayer the two balance
at zero slip velocity: on fine grids the condition becomes the no-slip condition. :cite:t:`carlson2016` average the state
over the element. In this discretization the friction then does not see variations from node to node along the wall, and
the skin friction of the flat plate at :math:`y^+ = 1` oscillated behind the leading edge (by 10 % between neighbors at
:math:`x = 0.03`, 1 % at :math:`x = 0.08`).

*Implicit treatment.* The derivative of :math:`\boldsymbol\tau_w` by the exchange state is exact: the implicit function
theorem gives

.. math::

   \frac{Re_h}{g}\frac{dg}{dRe_h} = \frac{u^+ - y^+\,du^+/dy^+}{u^+ + y^+\,du^+/dy^+},

and the chain rule covers :math:`T_w`, :math:`\mu_w`, :math:`\rho_w` and the van Driest factor. The blocks couple the wall
nodes of a face with the other nodes of its cell, so the sparsity of the Jacobian does not change. Nothing is lagged: the
residual is an explicit function of the state, which JFNK products, the exact Jacobian and the reverse mode of the adjoint
use unchanged.

*Forces.* The reaction :math:`-\mathbf R_i` of the wall forces (:ref:`sec-viscous-terms`) leaves the friction of
:eq:`eq-wall-function-residual` out, so in a converged state it is the integral of :math:`\boldsymbol\tau_w`, and all
results that use wall forces hold for both kinds of walls. The shape gradient needs one more reverse sweep, because
the friction depends on the node positions through :math:`h` and the face normals.

*Limits.* The law of the wall holds without a pressure gradient, and the state at the first nodes must be turbulent: the
friction in the laminar part of a boundary layer is that of the law at the local :math:`Re_h`. The grid must still resolve
the outer part of the boundary layer. The condition is available for RANS runs, steady flow and adiabatic walls; unsteady and
linearized frequency-domain runs reject it. :doc:`../verification/index` shows the flat plate for :math:`y^+` from 1 to
300. The code is in :mod:`rans_warp.physics.wall_function` (law, stress and derivatives) and
:mod:`rans_warp.discretization.wall_function` (residual and Jacobian).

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
the exact distance to the surface of the viscous walls
(:func:`rans_warp.mesh.wall_distance.wall_distance`): a Warp BVH query on the
triangulated wall selects the nearest face in single precision, and the
distance to it and its neighbors is then evaluated in double precision (see
:doc:`../developer_guide/warp_usage`).
