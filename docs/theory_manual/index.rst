Theory manual
=============

This manual documents the mathematical model and the numerical methods of
``rans_warp``: the equations solved, how they are discretized in space and
time, how the resulting nonlinear and linear systems are solved, and how the
work is distributed over several GPUs.

The formulation follows the stabilized finite-element approach of
:cite:t:`anderson2018` (FUN3D-SFE), itself rooted in the SUPG method of
:cite:t:`brooks1982` and its extension to the compressible equations by
:cite:t:`shakib1991`.

.. toctree::
   :maxdepth: 2

   governing_equations
   elements
   turbulence_model
   spatial_discretization
   scalar_supg
   temporal_nonlinear
   linear_algebra
   adjoint
   mesh_derivatives
   design
   lfd
   aeroelasticity
   adaptation
   parallelization
