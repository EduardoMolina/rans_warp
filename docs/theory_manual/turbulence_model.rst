Turbulence model
================

.. admonition:: Status

   Model definition. Implementation planned for milestone M6. The
   reference definitions are those of the NASA Turbulence Modeling Resource
   :cite:p:`tmr`; the code will be verified against them term by term.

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

   P = c_{b1}\,\tilde S\,\tilde\nu, \qquad
   D = c_{w1} f_w \left(\frac{\tilde\nu}{d}\right)^2,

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
:math:`c_{n1} = 16`.

Rotation/curvature correction (SA-RC)
-------------------------------------

Following :cite:t:`shur2000`, the production term is multiplied by the
rotation function

.. math::

   f_{r1} = (1 + c_{r1})\,\frac{2 r^*}{1 + r^*}\left[1 - c_{r3}\tan^{-1}(c_{r2}\,\tilde r)\right] - c_{r1},
   \qquad r^* = \frac{S}{\Omega},

where :math:`S` is the strain-rate magnitude and :math:`\tilde r` involves the
material derivative of the strain-rate tensor,

.. math::

   \tilde r = \frac{2\,\Omega_{ik} S_{jk}}{D^4}\,\frac{D S_{ij}}{Dt},
   \qquad D^2 = \tfrac12\left(S^2 + \Omega^2\right),

in a non-rotating frame. Constants: :math:`c_{r1} = 1`, :math:`c_{r2} = 12`,
:math:`c_{r3} = 1`. Evaluating :math:`DS_{ij}/Dt` needs second derivatives of
velocity; with P1 elements these are obtained by recovering nodal velocity
gradients first (details fixed in M6).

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

The corrections are independent switches, so the model names combine, e.g.
``SA-neg-RC-QCR2000`` or ``SA-neg-QCR2000-CC``. Wall distance :math:`d` is
the exact distance to the no-slip wall surface (planned with a Warp BVH query,
see :doc:`../developer_guide/warp_usage`).
