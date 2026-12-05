Verification and validation
===========================

.. admonition:: Status

   Planned. Results are added here as each milestone is completed.

Verification (is the code solving the equations right?)
-------------------------------------------------------

* Exactness of shape functions and quadrature on every element type (M1).
* Comparison of the scalar SUPG operator with an independent ``warp.fem``
  assembly on tetrahedral and hexahedral meshes (M2).
* Method of manufactured solutions: second-order spatial convergence on
  tetrahedral, pyramid, prism, hexahedral and mixed meshes for scalar
  advection-diffusion (M2), Euler (M3), Navier-Stokes (M5) and SA-neg (M6).
* Second-order temporal convergence of BDF2 (M8).
* Jacobians against finite differences (every milestone).
* Partitioned against serial results (M7).

Validation (are we solving the right equations?)
------------------------------------------------

* Supersonic wedge (oblique shock relations), subsonic bump, ONERA M6
  (inviscid) (M3).
* Laminar flat plate (Blasius) (M5).
* NASA TMR cases :cite:p:`tmr`: zero-pressure-gradient flat plate,
  bump-in-channel, NACA 0012 (M6).
* DPW-8 CRM wing-body and HLPW-6 CRM-HL against workshop results (M10).
