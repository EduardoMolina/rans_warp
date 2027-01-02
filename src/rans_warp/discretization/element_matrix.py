"""Element matrices of the volume integrals from the derivatives of the fluxes at the quadrature points.

The integrand of the volume residual depends on the unknowns of a cell only through the state :math:`X` and
its gradient :math:`\\partial_k X` at the quadrature point, 24 numbers for every cell type. The Jacobian is therefore
assembled in two steps:

1. A kernel of the discretization evaluates, once per quadrature point, the derivatives

   .. math::

      D_0 = \\frac{\\partial P}{\\partial X},\\qquad D_k = \\frac{\\partial P}{\\partial(\\partial_k X)},\\quad k = 1, 2, 3

   of the flux tensor :math:`P` (rows :math:`j`) that multiplies :math:`\\partial_j\\phi_a`, those of the source, and
   stores them with the quadrature weight (:class:`PointDerivatives`).
2. :func:`_element_matrix_kernel`, the same for all equations, combines them for every column of the element matrix,
   component :math:`c` of node :math:`b`,

   .. math::

      K_{ab} = \\sum_q \\nabla\\phi_a\\cdot\\Big(\\phi_b D_0 + \\sum_k \\partial_k\\phi_b\\,D_k\\Big)
      - \\phi_a\\Big(\\phi_b s_0 + \\sum_k \\partial_k\\phi_b\\,s_k\\Big),

   with a few multiplications, and adds the column to the matrix.

Differentiating the flux along each column instead evaluates the state and 24 (tetrahedra) to 48 (hexahedra)
derivatives at every point, all of them combinations of the same 24.

The derivatives take 3.5 KB per point, so the cells are processed in batches that share one buffer
(:data:`BUFFER_BYTES`).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import warp as wp

from rans_warp.types import mat36d

__all__ = ["BUFFER_BYTES", "PointDerivatives", "assemble_element_matrices", "element_matrix_batches"]

#: Size of the buffer of :class:`PointDerivatives` on a GPU (where a batch should fill all multiprocessors: 30,000
#: hexahedra give 240,000 threads) and on the CPU (where it should fit into the cache).
BUFFER_BYTES = {"cuda": 1 << 30, "cpu": 2 << 20}

mat34d = wp.types.matrix(shape=(3, 4), dtype=wp.float64)
_mat86d = wp.types.matrix(shape=(8, 6), dtype=wp.float64)


class PointDerivatives:
    """Derivatives at the quadrature points of a batch of cells (written by the linearization kernels).

    Parameters
    ----------
    cells : int
        Number of cells of a batch.
    points, nodes : int
        Quadrature points and nodes per cell.
    source : bool
        Whether the equations have a solution-dependent source (its derivatives are stored too).
    energy : bool
        Whether the viscous part of the energy flux is needed on its own (``wall_energy = "diffusive"``).
    device : warp.context.Device or str
        Device.

    Attributes
    ----------
    grad : warp.array
        ``vec3d`` of shape ``(cells, points, nodes)``: gradients of the shape functions.
    flux : warp.array
        ``mat36d`` of shape ``(cells, points, 6, 4)``: derivatives of the weighted flux tensor along the component ``c`` of
        the state (last index 0) and of its gradient in direction ``k`` (last index ``1 + k``).
    source : warp.array or None
        ``vec4d`` of shape ``(cells, points, 6)``: those of the weighted source of the turbulence equation.
    energy : warp.array or None
        ``mat34d`` of shape ``(cells, points, 6)``: those of the viscous energy flux (rows: directions).
    """

    def __init__(self, cells: int, points: int, nodes: int, source: bool, energy: bool, device):
        self.grad = wp.empty((cells, points, nodes), dtype=wp.vec3d, device=device)
        self.flux = wp.empty((cells, points, 6, 4), dtype=mat36d, device=device)
        self.source = wp.empty((cells, points, 6), dtype=wp.vec4d, device=device) if source else None
        self.energy = wp.empty((cells, points, 6), dtype=mat34d, device=device) if energy else None

    @staticmethod
    def batch_size(points: int, device) -> int:
        """Number of cells whose derivatives fit into the buffer.

        Parameters
        ----------
        points : int
            Quadrature points per cell.
        device : warp.context.Device or str
            Device.

        Returns
        -------
        int
            Cells per batch, at least 1.
        """
        kind = "cuda" if wp.get_device(device).is_cuda else "cpu"
        return max(1, BUFFER_BYTES[kind] // (8 * points * (8 * 3 + 6 * 4 * 18 + 6 * 4 + 6 * 12)))

    def arrays(self) -> list:
        """The arrays in the order of the kernel arguments.

        Returns
        -------
        list of warp.array or None
            :attr:`grad`, :attr:`flux`, :attr:`source`, :attr:`energy`.
        """
        return [self.grad, self.flux, self.source, self.energy]


@wp.kernel(enable_backward=False)
def _element_matrix_kernel(
    conn: wp.array2d(dtype=wp.int32),
    N: wp.array2d(dtype=wp.float64),
    diffusive: wp.array(dtype=wp.int32),
    grad: wp.array3d(dtype=wp.vec3d),
    flux: wp.array4d(dtype=mat36d),
    source: wp.array3d(dtype=wp.vec4d),
    energy: wp.array3d(dtype=mat34d),
    blocks: wp.array2d(dtype=wp.int32),
    first: int,
    values: wp.array3d(dtype=wp.float64),
):
    """One column of the element matrix, component ``c`` of node ``b``, for all test functions."""
    i, b, c = wp.tid()
    e = first + i
    nv = conn.shape[1]
    K = _mat86d()
    for q in range(flux.shape[1]):
        g = grad[i, q, b]
        phi = wp.vec4d(N[q, b], g[0], g[1], g[2])
        dP = phi[0] * flux[i, q, c, 0] + phi[1] * flux[i, q, c, 1] + phi[2] * flux[i, q, c, 2] + phi[3] * flux[i, q, c, 3]
        dFe = wp.vec3d()
        if energy.shape[0] > 0:
            dFe = energy[i, q, c] * phi
        ds = wp.float64(0.0)
        if source.shape[0] > 0:
            ds = wp.dot(source[i, q, c], phi)
        for a in range(8):
            if a < nv:
                g = grad[i, q, a]
                k4 = K[a, 4]
                # one term after the other: each is a fused multiply-add
                K[a] += g[0] * dP[0]
                K[a] += g[1] * dP[1]
                K[a] += g[2] * dP[2]
                K[a, 5] -= N[q, a] * ds
                if energy.shape[0] > 0:
                    if diffusive[conn[e, a]] != 0:  # only the viscous part of the energy flux
                        K[a, 4] = k4 + wp.dot(g, dFe)
    for a in range(8):
        if a < nv:
            for r in range(6):
                wp.atomic_add(values, blocks[e, a * nv + b], r, c, K[a, r])


def assemble_element_matrices(linearize: wp.Kernel, args: Sequence, conn: wp.array, N: wp.array, blocks: wp.array,
                               values: wp.array, source: bool, diffusive: wp.array | None = None) -> None:
    """Add the element matrices of all cells of one type to a block matrix (see :func:`element_matrix_batches`)."""
    for _ in element_matrix_batches(linearize, args, conn, N, blocks, values, source, diffusive):
        pass


def element_matrix_batches(linearize: wp.Kernel, args: Sequence, conn: wp.array, N: wp.array, blocks: wp.array,
                           values: wp.array, source: bool, diffusive: wp.array | None = None) -> Iterator[None]:
    """Add the element matrices of all cells of one type to a block matrix, one batch of cells at a time.

    A large partition takes more launches than the queue of a GPU holds, so launching all of them waits for that
    GPU. Advancing the iterators of several GPUs in turn keeps all of them busy.

    Parameters
    ----------
    linearize : warp.Kernel
        Kernel over (cell of the batch, quadrature point) that takes ``args``, the arrays of :class:`PointDerivatives` and
        the index of the first cell of the batch.
    args : sequence
        Its leading arguments.
    conn : warp.array
        Nodes of the cells.
    N : warp.array
        Shape functions at the quadrature points.
    blocks : warp.array
        Block index in ``values`` of every pair of nodes of a cell
        (:attr:`~rans_warp.mesh.connectivity.SparsityPattern.element_blocks`).
    values : warp.array
        Scalar view of the matrix blocks (:func:`~rans_warp.linalg.bsr_tools.block_entries`), added to.
    source : bool
        Whether ``linearize`` writes the derivatives of a source.
    diffusive : warp.array, optional
        1 at the nodes whose energy equation keeps only the viscous flux.

    Yields
    ------
    None
        After the launches of every batch.
    """
    dev, ne, nv, nq = conn.device, conn.shape[0], conn.shape[1], N.shape[0]
    if ne == 0:
        return
    size = min(ne, PointDerivatives.batch_size(nq, dev))
    d = PointDerivatives(size, nq, nv, source, diffusive is not None, dev)
    # recorded launches: only the first cell changes from batch to batch
    first = wp.launch(linearize, dim=(size, nq), inputs=[*args, 0], outputs=d.arrays(), device=dev, record_cmd=True)
    second = wp.launch(_element_matrix_kernel, dim=(size, nv, 6), inputs=[conn, N, diffusive, *d.arrays(), blocks, 0],
                       outputs=[values], device=dev, record_cmd=True)
    for start in range(0, ne, size):
        if start + size > ne:
            first.set_dim((ne - start, nq))
            second.set_dim((ne - start, nv, 6))
        first.set_param_at_index(len(args), start)
        second.set_param_at_index(8, start)
        first.launch()
        second.launch()
        yield
