"""Inner product that runs on the device of its arrays.

``wp.launch`` runs on the device it is given, but :func:`warp.utils.array_inner`
calls a native routine that runs in the *current* CUDA context. Warp 1.20
makes the arrays' device current first; Warp 1.19 does not, so there an inner
product of arrays on any GPU other than the current one reads another device's
memory (CUDA error 700, illegal memory access). Every inner product of
the package goes through :func:`inner_product`, which is safe with both.
"""

from __future__ import annotations

import warp as wp
from warp.utils import array_inner

__all__ = ["inner_product"]


def inner_product(a: wp.array, b: wp.array, out: wp.array | None = None):
    """Euclidean inner product of two arrays, computed on their device.

    Parameters
    ----------
    a, b : warp.array
        Arrays of the same shape, dtype and device.
    out : warp.array, optional
        One-element ``float64`` array on the same device. If given, the result
        is written there without waiting for the device.

    Returns
    -------
    float or warp.array
        The value, or ``out`` if it was given.
    """
    with wp.ScopedDevice(a.device):
        return array_inner(a, b, out=out)
