"""Krylov bases in contiguous storage, with inner products and updates of many vectors in one launch.

Arnoldi orthogonalizes a vector :math:`w` against all previous basis vectors
:math:`v_1,\\dots,v_k`. One inner product and one update per basis vector means
:math:`k` device-to-host copies, each of which waits until the device has
finished, and reads and writes :math:`w` :math:`k` times. The kernels here
compute :math:`h = V_k^T w` and :math:`w \\leftarrow s\\,(w - V_k h)` for all
vectors at once.

The inner products are summed in *lanes*: lane :math:`l` of :math:`L` adds the
entries :math:`l, l + L, l + 2L, \\dots`, and the lanes are then added in a
fixed order. The result does not depend on the order in which threads run.
On a GPU, neighboring threads read neighboring entries; on the CPU there is
one lane, which reads the memory in order.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import warp as wp

__all__ = ["Basis", "read_sums"]

_WIDTH = 8  # basis vectors handled by one thread
_vec8d = wp.types.vector(length=_WIDTH, dtype=wp.float64)
_LANES = 8192  # partial sums per inner product on a GPU ...
_HOST_SUMS = 64  # ... of which this many are left for the host
_CPU_CHUNK = 1024  # entries updated by one thread on the CPU


@wp.kernel(enable_backward=False)
def _dots_kernel(V: wp.array2d(dtype=wp.float64), w: wp.array(dtype=wp.float64), k: int, n: int, lanes: int,
                 sums: wp.array2d(dtype=wp.float64)):
    """Partial inner products of ``w`` with the vectors ``8 b, ..., 8 b + 7`` (below ``k``) over the entries of one lane."""
    b, lane = wp.tid()
    i0 = _WIDTH * b
    s = _vec8d()
    for p in range(lane, n, lanes):
        x = w[p]
        for j in range(_WIDTH):
            if i0 + j < k:
                s[j] += V[i0 + j, p] * x
    for j in range(_WIDTH):
        if i0 + j < k:
            sums[i0 + j, lane] = s[j]


@wp.kernel(enable_backward=False)
def _reduce_kernel(sums: wp.array2d(dtype=wp.float64), stride: int, out: wp.array2d(dtype=wp.float64)):
    i, group = wp.tid()
    s = wp.float64(0.0)
    for p in range(group * stride, (group + 1) * stride):
        s += sums[i, p]
    out[i, group] = s


@wp.kernel(enable_backward=False)
def _update_kernel(V: wp.array2d(dtype=wp.float64), h: wp.array(dtype=wp.float64), k: int, scale: wp.float64, chunk: int,
                   w: wp.array(dtype=wp.float64)):
    """``w = scale (w - V h)`` on a chunk of entries (longer chunks: 8 vectors at a time, for the CPU cache)."""
    c = wp.tid()
    if chunk == 1:
        s = w[c]
        for i in range(k):
            s -= h[i] * V[i, c]
        w[c] = scale * s
        return
    first = c * chunk
    last = wp.min(first + chunk, w.shape[0])
    for i0 in range(0, k, _WIDTH):
        for p in range(first, last):
            t = w[p]
            for j in range(_WIDTH):
                if i0 + j < k:
                    t -= h[i0 + j] * V[i0 + j, p]
            w[p] = t
    if scale != wp.float64(1.0):
        for p in range(first, last):
            w[p] = scale * w[p]


def _numbers(a: wp.array) -> int:
    """How many ``float64`` numbers one element of an array holds."""
    if getattr(a.dtype, "_wp_scalar_type_", a.dtype) is not wp.float64:
        raise ValueError(f"Krylov vectors must hold float64 numbers or vectors, got {a.dtype.__name__}")
    return wp.types.type_size_in_bytes(a.dtype) // 8


def _flat(a: wp.array, rows: int | None = None) -> wp.array:
    """``float64`` view of a contiguous array of vectors, of shape ``(n,)`` or ``(rows, n)``."""
    if not a.is_contiguous:
        raise ValueError("Krylov vectors must be contiguous")
    n = a.size * _numbers(a)
    v = wp.array(ptr=a.ptr, dtype=wp.float64, shape=n if rows is None else (rows, n // rows), device=a.device, copy=False)
    v._source = a  # keep the memory alive
    return v


class Basis:
    """Vectors of equal shape stored contiguously on every device.

    The partial sums of the inner products take 64 KiB more per vector and device on a GPU (twice for each part of a
    complex basis) and one number on the CPU.

    Parameters
    ----------
    like : sequence of warp.array
        Local one-dimensional arrays of a vector (one per partition), whose length and dtype every vector of the
        basis has.
    m : int
        Number of vectors (set to zero).
    wrap : callable
        Makes a vector of the solver from a list of local arrays.
    owned : sequence of int, optional
        Leading entries of each local array that count in inner products (default: all).

    Attributes
    ----------
    data : list of warp.array
        Storage per partition, first axis over the vectors.
    vectors : list
        The vectors, as views of :attr:`data`; ``basis[i]`` is ``vectors[i]``.
    """

    def __init__(self, like: Sequence[wp.array], m: int, wrap: Callable[[list[wp.array]], object],
                 owned: Sequence[int] | None = None):
        self.data = [wp.zeros((m, *a.shape), dtype=a.dtype, device=a.device) for a in like]
        self.vectors = [wrap([d[i] for d in self.data]) for i in range(m)]
        self._flat = [_flat(d, m) for d in self.data]
        self._count = [(a.shape[0] if owned is None else owned[p]) * _numbers(a) for p, a in enumerate(like)]
        self._sums: dict[tuple[int, int], tuple[wp.array, wp.array]] = {}

    def __len__(self) -> int:
        return len(self.vectors)

    def __getitem__(self, i: int):
        return self.vectors[i]

    def launch_dots(self, w: Sequence[wp.array], k: int, slot: int = 0) -> list[wp.array]:
        """Start the inner products of a vector with the first ``k`` vectors, without waiting for the devices.

        Parameters
        ----------
        w : sequence of warp.array
            Local arrays of the vector (may belong to the basis).
        k : int
            Number of basis vectors.
        slot : int, optional
            Buffer for the result; calls whose results are pending at the same time need different ones.

        Returns
        -------
        list of warp.array
            Partial sums per partition; row ``i`` adds up to the inner product with vector ``i``.
        """
        out = []
        for p, (V, x) in enumerate(zip(self._flat, w)):
            dev = V.device
            lanes = _LANES if dev.is_cuda else 1
            if (p, slot) not in self._sums:
                sums = wp.zeros((len(self), lanes), dtype=wp.float64, device=dev)
                self._sums[p, slot] = (sums, wp.zeros((len(self), _HOST_SUMS), dtype=wp.float64, device=dev)
                                       if lanes > _HOST_SUMS else sums)
            sums, few = self._sums[p, slot]
            wp.launch(_dots_kernel, dim=((k + _WIDTH - 1) // _WIDTH, lanes),
                      inputs=[V, _flat(x), k, self._count[p], lanes], outputs=[sums], device=dev)
            if few is not sums:
                wp.launch(_reduce_kernel, dim=(k, _HOST_SUMS), inputs=[sums, lanes // _HOST_SUMS], outputs=[few], device=dev)
            out.append(few[:k])
        return out

    def subtract(self, k: int, h: np.ndarray, w: Sequence[wp.array], scale: float = 1.0) -> None:
        """:math:`w \\leftarrow s\\,(w - \\sum_{i<k} h_i v_i)` on the whole local arrays.

        Parameters
        ----------
        k : int
            Number of basis vectors.
        h : numpy.ndarray
            ``k`` real coefficients.
        w : sequence of warp.array
            Local arrays of the vector (may be a vector of the basis beyond the first ``k``).
        scale : float, optional
            The factor :math:`s`.
        """
        h = np.ascontiguousarray(h, dtype=np.float64)
        for V, x in zip(self._flat, w):
            dev = V.device
            chunk = 1 if dev.is_cuda else _CPU_CHUNK
            y = _flat(x)
            wp.launch(_update_kernel, dim=(y.shape[0] + chunk - 1) // chunk,
                      inputs=[V, wp.array(h, dtype=wp.float64, device=dev), k, wp.float64(scale), chunk], outputs=[y],
                      device=dev)


def read_sums(partials: Sequence[wp.array]) -> np.ndarray:
    """Inner products from the arrays of :meth:`Basis.launch_dots` (waits for the devices)."""
    return sum(a.numpy().sum(axis=1) for a in partials)
