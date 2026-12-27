"""Aerodynamic shape design with the discrete adjoint (milestone M14).

* :mod:`rans_warp.design.ffd` -- free-form deformation box, design variables and their linear map to the wall nodes.
* :mod:`rans_warp.design.geometry` -- thickness and volume of the body as linear functions of the design variables.
* :mod:`rans_warp.design.sqp` -- trust-region SQP optimizer for few constraints and expensive functions.
* :mod:`rans_warp.design.problem` -- flow solutions and total gradients of a design.
* :mod:`rans_warp.design.run` -- the ``rans-warp design`` command.
"""
