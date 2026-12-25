"""Matrices built in the storage of the factors.

The matrix to factor is often not the system matrix: with a dual CFL number it
is the Jacobian with a capped pseudo-time term, in the frequency domain
:math:`J + \\theta|s|M`. The incomplete factorization overwrites its own copy of
that matrix, so building the matrix in separate storage first would keep it
twice. Instead, :meth:`rans_warp.linalg.precond.Preconditioner.stage` copies the
Jacobian into the storage of the factors and returns it as a
:class:`StagedMatrix`; the caller adds its terms there, and
:meth:`~rans_warp.linalg.precond.Preconditioner.update` factors it in place.

The storage can hold fewer blocks than the Jacobian (the leading rows and
columns of an additive-Schwarz subdomain) or more (the fill of ILU(k)). Block
:math:`k` of the factored pattern is block ``source[k]`` of the Jacobian and
block ``target[k]`` of the storage.
"""

from __future__ import annotations

from dataclasses import dataclass

import warp as wp
import warp.sparse as wps

from rans_warp.types import mat66d

__all__ = ["StagedMatrix", "add_blocks", "copy_blocks"]


@wp.func
def block_index(blocks: wp.array(dtype=wp.int32), k: int) -> int:
    """Entry ``k`` of an index array; ``k`` itself for an empty array (``None`` at launch)."""
    if blocks.shape[0] == 0:
        return k
    return blocks[k]


@wp.kernel
def _copy_blocks_kernel(src: wp.array(dtype=mat66d), source: wp.array(dtype=wp.int32),
                        target: wp.array(dtype=wp.int32), dst: wp.array(dtype=mat66d)):
    k = wp.tid()
    dst[block_index(target, k)] = src[block_index(source, k)]


@wp.kernel
def _add_blocks_kernel(src: wp.array(dtype=mat66d), scale: wp.float64, source: wp.array(dtype=wp.int32),
                       target: wp.array(dtype=wp.int32), dst: wp.array(dtype=mat66d)):
    k = wp.tid()
    q = block_index(target, k)
    dst[q] = dst[q] + scale * src[block_index(source, k)]


def copy_blocks(dst: wp.array, src: wp.array, n: int, source: wp.array | None = None,
                target: wp.array | None = None) -> None:
    """Copy blocks, ``dst[target[k]] = src[source[k]]`` for ``k < n``.

    Parameters
    ----------
    dst, src : warp.array
        Block arrays (``mat66d``).
    n : int
        Number of blocks.
    source, target : warp.array, optional
        ``int32`` block indices (default: ``k`` itself).
    """
    if source is None and target is None:
        wp.copy(dst, src, count=n)
    else:
        wp.launch(_copy_blocks_kernel, dim=n, inputs=[src, source, target], outputs=[dst], device=dst.device)


def add_blocks(dst: wp.array, src: wp.array, scale: float, n: int, source: wp.array | None = None,
               target: wp.array | None = None) -> None:
    """Add scaled blocks, ``dst[target[k]] += scale * src[source[k]]`` for ``k < n``.

    Parameters
    ----------
    dst, src : warp.array
        Block arrays (``mat66d``).
    scale : float
        Factor.
    n : int
        Number of blocks.
    source, target : warp.array, optional
        ``int32`` block indices (default: ``k`` itself).
    """
    wp.launch(_add_blocks_kernel, dim=n, inputs=[src, wp.float64(scale), source, target], outputs=[dst],
              device=dst.device)


@dataclass(eq=False)
class StagedMatrix:
    """A matrix waiting to be factored (:meth:`rans_warp.linalg.precond.Preconditioner.stage`).

    Attributes
    ----------
    values : warp.array
        Stored blocks (``mat66d``), to be modified in place.
    diag : warp.array
        ``int32`` index in ``values`` of the diagonal block of every row.
    n_rows : int
        Number of rows: the leading nodes of the Jacobian it was copied from.
    n_blocks : int
        Number of blocks copied from the Jacobian.
    source : warp.array or None
        ``int32`` index of these blocks in the Jacobian (``None``: the same order).
    target : warp.array or None
        ``int32`` index of these blocks in ``values`` (``None``: the same order).
    matrix : warp.sparse.BsrMatrix or None
        Matrix that owns ``values``, for preconditioners that do not factor in place.
    """

    values: wp.array
    diag: wp.array
    n_rows: int
    n_blocks: int
    source: wp.array | None = None
    target: wp.array | None = None
    matrix: wps.BsrMatrix | None = None

    def add(self, B: wps.BsrMatrix, scale: float) -> None:
        """Add :math:`s B` for a matrix on the pattern of the Jacobian.

        Parameters
        ----------
        B : warp.sparse.BsrMatrix
            ``mat66d`` matrix.
        scale : float
            Factor :math:`s`.
        """
        add_blocks(self.values, B.values, scale, self.n_blocks, self.source, self.target)
