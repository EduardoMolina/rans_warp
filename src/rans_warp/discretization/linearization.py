"""Exact transposed linearization of the discrete residual (milestone M11).

The Jacobian assembled for Newton's method freezes the cell coefficients
(:math:`\\tau_e`, :math:`\\nu_e`, the strong-residual sources and the SA-RC
Hessian, :class:`~rans_warp.discretization.euler.CellCoefficients`). Adjoint
gradients need the derivative of the residual that is actually driven to zero,

.. math::

   J = \\frac{\\partial R}{\\partial U}\\Big|_{c} + \\frac{\\partial R}{\\partial c}\\,\\frac{\\partial c}{\\partial U},

with the coefficients :math:`c(U)` differentiated too. :class:`ResidualTape`
records the residual and the coefficients at one state on a :class:`warp.Tape`
and evaluates :math:`J^T w` for any number of vectors ``w`` by reverse mode,
through the kernels of the residual themselves: there is no separate adjoint
code to keep consistent.

Reverse mode in Warp gives wrong derivatives, without a message, for some ways
of writing a kernel (developer guide, *Warp usage*). Every residual kernel is
therefore covered by a derivative test in
``tests/discretization/test_linearization.py``; a new kernel needs one too.
"""

from __future__ import annotations

import warp as wp

from rans_warp.discretization.euler import EulerDiscretization
from rans_warp.types import vec6d

__all__ = ["ResidualTape"]


class ResidualTape:
    """Residual recorded at one state, for products with the transposed Jacobian.

    Parameters
    ----------
    disc : EulerDiscretization
        Euler, Navier-Stokes or RANS discretization on one device.
    U : warp.array
        Nodal state (``vec6d``); copied.
    frozen : bool, optional
        Hold the cell coefficients fixed, as in the assembled Jacobian
        (default: differentiate them).

    Attributes
    ----------
    disc : EulerDiscretization
        The discretization.
    residual : warp.array
        :math:`R(U)`, strong rows included.

    Raises
    ------
    TypeError
        If ``disc`` is not a single-device flow discretization.

    Notes
    -----
    The recording keeps every intermediate array and its gradient until the
    object is deleted; each product costs one reverse sweep over all kernels.
    Points where the residual is not differentiable (switches, absolute values
    at zero) get a one-sided or subgradient value.
    """

    def __init__(self, disc: EulerDiscretization, U: wp.array, frozen: bool = False):
        if not isinstance(disc, EulerDiscretization):
            raise TypeError(f"ResidualTape needs a single-device flow discretization, got {type(disc).__name__}")
        self.disc = disc
        self._U = wp.clone(U, requires_grad=True)
        coeffs = disc.coefficients(U) if frozen else None
        self._tape = wp.Tape()
        disc._record_gradients = True
        try:
            with self._tape:
                self.residual = disc.residual(self._U, coeffs)
        finally:
            disc._record_gradients = False

    def vjp(self, w: wp.array, out: wp.array | None = None) -> wp.array:
        """Transposed product :math:`J^T w`.

        Parameters
        ----------
        w : warp.array
            One ``vec6d`` per node (unchanged).
        out : warp.array, optional
            Output array, overwritten; may be ``w``.

        Returns
        -------
        warp.array
            ``vec6d`` per node.
        """
        self._tape.zero()
        wp.copy(self.residual.grad, w)
        self._tape.backward()
        if out is None:
            out = wp.empty(self._U.shape[0], dtype=vec6d, device=self.disc.device)
        wp.copy(out, self._U.grad)
        return out
