"""Sparse linear algebra: matrix helpers, Krylov solvers and preconditioners.

* :mod:`rans_warp.linalg.bsr_tools` -- Dirichlet row replacement, conversions.
* :mod:`rans_warp.linalg.reductions` -- inner product on the arrays' device.
* :mod:`rans_warp.linalg.krylov` -- GMRES on one device.
* :mod:`rans_warp.linalg.graph` -- replay of fixed launch sequences as graphs.
* :mod:`rans_warp.linalg.precond` -- preconditioners (block ILU(0)).
* :mod:`rans_warp.linalg.distributed` -- halo exchange, distributed vectors,
  matrices, FGMRES and additive-Schwarz preconditioners (several devices).
"""
