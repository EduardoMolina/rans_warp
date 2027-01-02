"""Distributed vectors, operators, FGMRES and additive-Schwarz preconditioners (milestone M7).

A distributed vector holds one Warp array per partition
(:class:`rans_warp.mesh.partition.Partition`), over the partition's local nodes:
owned nodes first, then halo nodes. The vectors kept by the solvers are
**consistent**: every halo value equals the value at the owner. Element-wise
operations on whole local arrays keep a vector consistent; operators compute
owned rows only and then refresh the halos with a halo exchange
(:class:`HaloExchange`). Inner products sum the owned parts only.

Partitions may share a device ("simulated ranks", used for testing on the CPU)
or sit on different GPUs. On CUDA, the receiving device's stream waits for the
sender's stream, copies the packed values with :func:`warp.copy` (peer to
peer where :func:`rans_warp.runtime.enable_peer_access` enabled it) and unpacks
them; the sender's stream then waits for the copy before its buffer is reused.

* :class:`DistributedLayout` -- partitions, devices, halo exchange; vector
  creation, scatter/gather, the :class:`~rans_warp.linalg.krylov.VectorSpace`
  of :func:`distributed_fgmres`.
* :class:`DistributedMatrix` -- one local BSR matrix per partition; the product
  uses the owned rows.
* :class:`AdditiveSchwarz` -- (restricted) additive Schwarz: on each partition a
  serial preconditioner (:class:`rans_warp.linalg.precond.Preconditioner`) of
  the local matrix restricted to the nodes of level :math:`\\le k`; the owned
  part of the local solution is kept. :math:`k = 0` is block Jacobi over the
  partitions (non-overlapping), :math:`k \\ge 1` restricted additive Schwarz
  :cite:p:`cai1999` with :math:`k` node layers of overlap.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import warp as wp
import warp.sparse as wps
from warp.fem.linalg import array_axpy

from rans_warp.linalg.block_vectors import Basis
from rans_warp.linalg.graph import launch_together
from rans_warp.linalg.krylov import KrylovResult, VectorSpace, fgmres_core, is_linear
from rans_warp.linalg.precond import COORDINATE_KINDS, Preconditioner, StagedMatrix, cluster_ordering
from rans_warp.linalg.precond.coloring import CLUSTER_SIZE
from rans_warp.linalg.reductions import inner_product
from rans_warp.mesh.connectivity import SparsityPattern
from rans_warp.mesh.partition import PartitionedMesh
from rans_warp.runtime import assign_partitions_to_devices, usable_threads
from rans_warp.types import mat66d, vec6d

__all__ = [
    "AdditiveSchwarz",
    "DistributedLayout",
    "DistributedMatrix",
    "DistributedStagedMatrix",
    "DistributedVector",
    "HaloExchange",
    "PerPart",
    "distributed_fgmres",
    "prefix_pattern",
]


# ----------------------------------------------------------------------------
# Kernels
# ----------------------------------------------------------------------------
@wp.kernel
def _pack_kernel(src: wp.array(dtype=Any), idx: wp.array(dtype=wp.int32), buf: wp.array(dtype=Any)):
    k = wp.tid()
    buf[k] = src[idx[k]]


@wp.kernel
def _unpack_kernel(buf: wp.array(dtype=Any), idx: wp.array(dtype=wp.int32), dst: wp.array(dtype=Any)):
    k = wp.tid()
    dst[idx[k]] = buf[k]


@wp.kernel
def _direct_kernel(src: wp.array(dtype=Any), sidx: wp.array(dtype=wp.int32), didx: wp.array(dtype=wp.int32),
                   dst: wp.array(dtype=Any)):
    k = wp.tid()
    dst[didx[k]] = src[sidx[k]]


@wp.kernel
def _bsr_rows_mv_kernel(
    offsets: wp.array(dtype=wp.int32),
    columns: wp.array(dtype=wp.int32),
    values: wp.array(dtype=mat66d),
    x: wp.array(dtype=vec6d),
    y: wp.array(dtype=vec6d),
    alpha: wp.float64,
    beta: wp.float64,
    z: wp.array(dtype=vec6d),
):
    i = wp.tid()
    s = vec6d()
    for k in range(offsets[i], offsets[i + 1]):
        s += values[k] * x[columns[k]]
    if beta == wp.float64(0.0):
        z[i] = alpha * s
    else:
        z[i] = alpha * s + beta * y[i]


@wp.kernel
def _combine_kernel(t: wp.array(dtype=vec6d), y: wp.array(dtype=vec6d), alpha: wp.float64, beta: wp.float64,
                    z: wp.array(dtype=vec6d)):
    i = wp.tid()
    if beta == wp.float64(0.0):
        z[i] = alpha * t[i]
    else:
        z[i] = alpha * t[i] + beta * y[i]


# ----------------------------------------------------------------------------
# Halo exchange
# ----------------------------------------------------------------------------
class HaloExchange:
    """Refreshes halo values from their owners.

    Parameters
    ----------
    pmesh : PartitionedMesh
        Partitions with their send and receive lists.
    devices : sequence of warp.context.Device
        Device of each partition.
    """

    def __init__(self, pmesh: PartitionedMesh, devices: Sequence[wp.context.Device]):
        self.devices = list(devices)
        #: (sender q, receiver p, send indices on q's device, receive indices on p's device)
        self.links: list[tuple[int, int, wp.array, wp.array]] = []
        for p, part in enumerate(pmesh.parts):
            for q, ridx in part.recv.items():
                sidx = pmesh.parts[q].send[p]
                self.links.append((
                    q, p,
                    wp.array(sidx.astype(np.int32), dtype=wp.int32, device=self.devices[q]),
                    wp.array(ridx.astype(np.int32), dtype=wp.int32, device=self.devices[p]),
                ))
        self._buffers: dict[tuple, tuple[wp.array, wp.array]] = {}

    @property
    def n_values(self) -> int:
        """int: Number of halo values one exchange moves."""
        return sum(link[2].shape[0] for link in self.links)

    def _buffer(self, k: int, dtype) -> tuple[wp.array, wp.array]:
        key = (k, dtype)
        if key not in self._buffers:
            q, p, sidx, _ = self.links[k]
            n = sidx.shape[0]
            self._buffers[key] = (wp.empty(n, dtype=dtype, device=self.devices[q]),
                                  wp.empty(n, dtype=dtype, device=self.devices[p]))
        return self._buffers[key]

    def exchange(self, arrays: Sequence[wp.array]) -> None:
        """Overwrite the halo values of every partition with the owners' values.

        Parameters
        ----------
        arrays : sequence of warp.array
            One array per partition, first axis over its local nodes; the owned
            values are read, the halo values written.
        """
        remote = []
        for k, (q, p, sidx, ridx) in enumerate(self.links):
            n = sidx.shape[0]
            if n == 0:
                continue
            src, dst = arrays[q], arrays[p]
            if src.device == dst.device:
                wp.launch(_direct_kernel, dim=n, inputs=[src, sidx, ridx], outputs=[dst], device=dst.device)
                continue
            sbuf, _ = self._buffer(k, src.dtype)
            wp.launch(_pack_kernel, dim=n, inputs=[src, sidx], outputs=[sbuf], device=src.device)
            remote.append(k)
        if not remote:
            return
        waited = set()
        for k in remote:
            q, p, sidx, ridx = self.links[k]
            sbuf, rbuf = self._buffer(k, arrays[q].dtype)
            sdev, ddev = self.devices[q], self.devices[p]
            if sdev.is_cuda and ddev.is_cuda:
                rstream = wp.get_stream(ddev)
                rstream.wait_stream(wp.get_stream(sdev))
                wp.copy(rbuf, sbuf, stream=rstream)
                waited.add((q, p))
            else:
                wp.synchronize_device(sdev)
                wp.copy(rbuf, sbuf)
            wp.launch(_unpack_kernel, dim=sidx.shape[0], inputs=[rbuf, ridx], outputs=[arrays[p]], device=ddev)
        # the sender's next pack must not overwrite a buffer still being copied
        for q, p in waited:
            wp.get_stream(self.devices[q]).wait_stream(wp.get_stream(self.devices[p]))


# ----------------------------------------------------------------------------
# Vectors and layout
# ----------------------------------------------------------------------------
class PerPart(list):
    """One object per partition (arrays, sizes, matrices' values).

    A plain list that marks per-partition data: the distributed PTC backend
    (:class:`rans_warp.solver.backend.DistributedBackend`) passes item ``p`` of
    every such argument to the launch on partition ``p``.
    """


class DistributedVector:
    """One Warp array per partition, over its local nodes (owned first).

    Parameters
    ----------
    parts : list of warp.array
        Local arrays.
    layout : DistributedLayout
        The layout they follow.
    """

    def __init__(self, parts: list[wp.array], layout: DistributedLayout):
        self.parts = parts
        self.layout = layout

    @property
    def dtype(self):
        """Warp dtype of the values."""
        return self.parts[0].dtype

    def owned(self, p: int) -> wp.array:
        """View of the owned values of partition ``p``."""
        return self.parts[p][: self.layout.n_owned[p]]

    def numpy(self) -> np.ndarray:
        """Global array assembled from the owned values (host copy)."""
        return self.layout.to_global(self)

    def exchange(self) -> DistributedVector:
        """Refresh the halo values from their owners (in place); returns ``self``."""
        self.layout.exchange.exchange(self.parts)
        return self


class DistributedLayout(VectorSpace):
    """Partitions mapped to devices, with their halo exchange.

    It is the :class:`~rans_warp.linalg.krylov.VectorSpace` of distributed
    vectors: inner products sum the owned values of every partition.

    Parameters
    ----------
    pmesh : PartitionedMesh
        The partitioned mesh.
    devices : sequence of warp.context.Device or str, optional
        Devices; partitions are assigned round-robin
        (:func:`rans_warp.runtime.assign_partitions_to_devices`). Default: the
        current Warp device for all.
    """

    def __init__(self, pmesh: PartitionedMesh, devices: Sequence | None = None):
        self.pmesh = pmesh
        devs = [wp.get_device(d) for d in (devices or [wp.get_device()])]
        self.devices = assign_partitions_to_devices(pmesh.n_parts, devs)
        self.n_owned = [p.n_owned for p in pmesh.parts]
        self.n_local = [p.n_local for p in pmesh.parts]
        self.exchange = HaloExchange(pmesh, self.devices)
        self._dots = [wp.zeros(1, dtype=wp.float64, device=d) for d in self.devices]

    @property
    def n_parts(self) -> int:
        """int: Number of partitions."""
        return self.pmesh.n_parts

    # -- creation -----------------------------------------------------------
    def zeros(self, dtype=vec6d) -> DistributedVector:
        """A zero vector."""
        return DistributedVector([wp.zeros(n, dtype=dtype, device=d) for n, d in zip(self.n_local, self.devices)],
                                 self)

    def from_global(self, values: np.ndarray, dtype=vec6d) -> DistributedVector:
        """Scatter a global nodal array to the partitions (owned and halo values).

        Parameters
        ----------
        values : numpy.ndarray
            Global array, first axis over the nodes.
        dtype : warp type, optional
            Warp dtype of the local arrays.

        Returns
        -------
        DistributedVector
            A consistent vector.
        """
        loc = self.pmesh.scatter(values)
        return DistributedVector([wp.array(a, dtype=dtype, device=d) for a, d in zip(loc, self.devices)], self)

    def from_local(self, parts: list[wp.array], exchange: bool = True) -> DistributedVector:
        """Wrap local arrays (optionally refreshing their halos from the owners)."""
        v = DistributedVector(list(parts), self)
        return v.exchange() if exchange else v

    def to_global(self, v: DistributedVector) -> np.ndarray:
        """Global host array from the owned values of a distributed vector."""
        return self.pmesh.gather([a.numpy() for a in v.parts])

    # -- VectorSpace ---------------------------------------------------------
    def zeros_like(self, v: DistributedVector) -> DistributedVector:
        return DistributedVector([wp.zeros_like(a) for a in v.parts], self)

    def empty_like(self, v: DistributedVector) -> DistributedVector:
        return DistributedVector([wp.empty_like(a) for a in v.parts], self)

    def copy(self, dst: DistributedVector, src: DistributedVector) -> None:
        for a, b in zip(dst.parts, src.parts):
            wp.copy(a, b)

    def inner(self, a: DistributedVector, b: DistributedVector) -> float:
        # launch every partial product first (devices work concurrently), then read them
        for p in range(self.n_parts):
            inner_product(a.owned(p), b.owned(p), out=self._dots[p])
        return float(sum(d.numpy()[0] for d in self._dots))

    @property
    def batched(self) -> bool:
        return type(self).inner is DistributedLayout.inner  # the basis counts the owned values only

    def norm(self, v: DistributedVector) -> float:
        return math.sqrt(max(self.inner(v, v), 0.0))

    def axpy(self, x: DistributedVector, y: DistributedVector, alpha: float, beta: float) -> None:
        # on the whole local arrays: consistent inputs give consistent results
        for a, b in zip(x.parts, y.parts):
            array_axpy(a, b, alpha, beta)

    def basis(self, v: DistributedVector, m: int) -> Basis:
        return Basis(v.parts, m, lambda parts: DistributedVector(parts, self), self.n_owned)

    def _parts(self, v: DistributedVector) -> list[wp.array]:
        return v.parts


# ----------------------------------------------------------------------------
# Operators
# ----------------------------------------------------------------------------
class DistributedMatrix:
    """A block matrix distributed by rows: one local BSR matrix per partition.

    Each local matrix is over the partition's local nodes; only the rows of the
    owned nodes are used, so their columns must cover every node they couple
    to (true for the Jacobian of a local mesh with ``overlap >= 1``).

    Parameters
    ----------
    mats : list of warp.sparse.BsrMatrix
        ``mat66d`` local matrices.
    layout : DistributedLayout
        The layout.
    """

    def __init__(self, mats: list[wps.BsrMatrix], layout: DistributedLayout):
        self.mats = mats
        self.layout = layout

    def matvec(self, x: DistributedVector, y: DistributedVector, z: DistributedVector, alpha: float,
               beta: float) -> None:
        """:math:`z = \\alpha A x + \\beta y` (``x`` consistent; ``z`` made consistent)."""
        for p, A in enumerate(self.mats):
            wp.launch(_bsr_rows_mv_kernel, dim=self.layout.n_owned[p],
                      inputs=[A.offsets, A.columns, A.values, x.parts[p], y.parts[p], wp.float64(alpha),
                              wp.float64(beta)],
                      outputs=[z.parts[p]], device=self.layout.devices[p])
        z.exchange()


def prefix_pattern(pattern: SparsityPattern, n: int) -> tuple[SparsityPattern, wp.array]:
    """Sparsity of the leading ``n x n`` block of a pattern.

    Parameters
    ----------
    pattern : SparsityPattern
        Pattern of a local matrix.
    n : int
        Number of leading rows and columns kept.

    Returns
    -------
    sub : SparsityPattern
        The restricted pattern (no element-to-block maps).
    blocks : warp.array
        ``int32`` index, in the parent's block array, of every block of ``sub``.
    """
    return _sub_pattern(pattern.device, *_leading_block(pattern.offsets.numpy(), pattern.columns.numpy(), n))


def _leading_block(offsets: np.ndarray, columns: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Offsets and columns of the leading ``n x n`` block of a CSR pattern, and the index of its entries."""
    keep = np.nonzero(columns[: offsets[n]] < n)[0].astype(np.int32)
    sub = np.searchsorted(keep, offsets[: n + 1]).astype(np.int32)
    return sub, columns[keep], keep


def _sub_pattern(dev, offsets: np.ndarray, columns: np.ndarray, blocks: np.ndarray) -> tuple[SparsityPattern, wp.array]:
    """The result of :func:`_leading_block` on a device."""
    sub = SparsityPattern(len(offsets) - 1, len(columns), wp.array(offsets, dtype=wp.int32, device=dev),
                          wp.array(columns, dtype=wp.int32, device=dev), {}, dev)
    return sub, wp.array(blocks, dtype=wp.int32, device=dev)


class DistributedStagedMatrix:
    """The matrices to factor on every partition (:meth:`AdditiveSchwarz.stage`).

    Parameters
    ----------
    mats : list of StagedMatrix
        One matrix per partition, over the nodes of its subdomain.

    Attributes
    ----------
    diag : PerPart
        Diagonal block index of every row (:attr:`StagedMatrix.diag`).
    n_rows : PerPart
        Number of rows (:attr:`StagedMatrix.n_rows`).
    """

    def __init__(self, mats: list[StagedMatrix]):
        self.mats = mats
        self.diag = PerPart(m.diag for m in mats)
        self.n_rows = PerPart(m.n_rows for m in mats)

    def add(self, B: DistributedMatrix, scale: float) -> None:
        """Add :math:`s B` (:meth:`StagedMatrix.add`)."""
        for m, b in zip(self.mats, B.mats):
            m.add(b, scale)


class _SchwarzOperator:
    def __init__(self, owner: AdditiveSchwarz, ops: list):
        self.owner = owner
        self.ops = ops
        self.is_linear = all(op is None or is_linear(op) for op in ops)

    def matvec(self, x: DistributedVector, y: DistributedVector, z: DistributedVector, alpha: float,
               beta: float) -> None:
        s = self.owner
        split = all(hasattr(op, "start") for op in self.ops)
        if split:  # the solves of all devices at the same time
            with launch_together():
                for nk, v, op in zip(s.sizes, x.parts, self.ops):
                    op.start(v[:nk])
        for p, op in enumerate(self.ops):
            dev = s.layout.devices[p]
            nk, no = s.sizes[p], s.layout.n_owned[p]
            t = s._tmp[p]
            if split:
                op.finish(t)
            elif op is None:
                wp.copy(t, x.parts[p], count=nk)
            else:
                op.matvec(x.parts[p][:nk], t, t, 1.0, 0.0)
            wp.launch(_combine_kernel, dim=no, inputs=[t, y.parts[p], wp.float64(alpha), wp.float64(beta)],
                      outputs=[z.parts[p]], device=dev)
        z.exchange()


class AdditiveSchwarz:
    """Restricted additive Schwarz with serial local preconditioners.

    Parameters
    ----------
    kind : str
        Local preconditioner, one of :data:`rans_warp.linalg.precond.KINDS`.
    patterns : list of SparsityPattern
        Pattern of each partition's local matrix.
    layout : DistributedLayout
        The layout.
    overlap : int, optional
        Node levels of overlap :math:`k` (0: block Jacobi over partitions). It
        is capped at the partition overlap minus one, :math:`L - 1`: the rows
        of the outermost node level lack cells, and subdomain matrices with
        such rows (Neumann-like) precondition poorly once the pseudo-time term
        is small (tested); see :attr:`overlap`.
    **options
        Further arguments of :class:`~rans_warp.linalg.precond.Preconditioner`
        (sweeps, line options); line preconditioners get the local coordinates.
    """

    def __init__(self, kind: str, patterns: list[SparsityPattern], layout: DistributedLayout, overlap: int = 0,
                 **options):
        self.kind = kind
        self.layout = layout
        #: Overlap used, :math:`\\min(k, L - 1)`.
        self.overlap = max(0, min(int(overlap), layout.pmesh.overlap - 1))
        self.sub, self.local, self._tmp = [], [], []
        self.sizes = [part.n_up_to_level(self.overlap) for part in layout.pmesh.parts]

        def prepare(nk: int, part, offsets: np.ndarray, columns: np.ndarray) -> tuple:  # NumPy and SciPy only
            block = None if nk == len(offsets) - 1 else _leading_block(offsets, columns, nk)
            if kind != "ilu0_colored":
                return block, None
            if block is not None:
                offsets, columns = block[:2]
            return block, cluster_ordering(offsets, columns, part.mesh.coords[:nk],
                                           options.get("cluster_size", CLUSTER_SIZE))

        with ThreadPoolExecutor(usable_threads(len(patterns))) as pool:  # seconds per million nodes
            blocks_of, orderings = zip(*pool.map(prepare, self.sizes, layout.pmesh.parts,
                                                 [pat.offsets.numpy() for pat in patterns],
                                                 [pat.columns.numpy() for pat in patterns]))
        subs = [(pat, None) if b is None else _sub_pattern(pat.device, *b) for pat, b in zip(patterns, blocks_of)]
        for part, nk, (sub, blocks), dev, ordering in zip(layout.pmesh.parts, self.sizes, subs, layout.devices, orderings):
            opts = dict(options)
            if ordering is not None:
                opts["ordering"] = ordering
            elif kind in COORDINATE_KINDS and "lines" not in opts:
                opts["coords"] = part.mesh.coords[:nk]
            self.sub.append(sub)
            self.local.append(Preconditioner(kind, sub, source=blocks, **opts))
            self._tmp.append(wp.zeros(nk, dtype=vec6d, device=dev))

    def stage(self, A: DistributedMatrix, system: bool = False) -> DistributedStagedMatrix | None:
        """Copy the subdomain matrices of ``A`` to where they will be factored.

        Parameters
        ----------
        A : DistributedMatrix
            The matrix.
        system : bool, optional
            Whether the modified copies also replace the system matrix
            (see :meth:`rans_warp.linalg.precond.Preconditioner.stage`).

        Returns
        -------
        DistributedStagedMatrix or None
            The copies, to be modified and passed to :meth:`update` (``None`` for ``"none"``).
        """
        if self.kind == "none":
            return None
        return DistributedStagedMatrix([pre.stage(M, system) for pre, M in zip(self.local, A.mats)])

    def update(self, A: DistributedMatrix, P: DistributedStagedMatrix | None = None) -> _SchwarzOperator | None:
        """Build the local preconditioners of a distributed matrix.

        Parameters
        ----------
        A : DistributedMatrix
            The matrix.
        P : DistributedStagedMatrix, optional
            Matrices to factor instead of those of ``A``, from :meth:`stage` (see
            :meth:`rans_warp.linalg.precond.Preconditioner.update`).

        Returns
        -------
        object or None
            Operator with ``matvec(x, y, z, alpha, beta)`` (``None`` for ``"none"``).
        """
        if self.kind == "none":
            return None
        with launch_together():  # the factorizations
            ops = [pre.update(M, None if P is None else P.mats[p]) for p, (pre, M) in enumerate(zip(self.local, A.mats))]
        return _SchwarzOperator(self, ops)


# ----------------------------------------------------------------------------
# Krylov
# ----------------------------------------------------------------------------
def distributed_fgmres(A, b: DistributedVector, x: DistributedVector, M=None, tol: float = 1e-10,
                       atol: float = 0.0, restart: int = 30, maxiter: int = 1000) -> KrylovResult:
    """Restarted flexible GMRES on distributed vectors, in place on ``x``.

    The same Arnoldi loop as :func:`rans_warp.linalg.krylov.fgmres`
    (:func:`~rans_warp.linalg.krylov.fgmres_core`); inner products are global.

    Parameters
    ----------
    A : DistributedMatrix or object
        Operator with ``matvec(x, y, z, alpha, beta)`` on distributed vectors.
    b : DistributedVector
        Right-hand side (consistent).
    x : DistributedVector
        Initial guess (consistent), overwritten with the solution.
    M : object, optional
        Preconditioner, e.g. from :meth:`AdditiveSchwarz.update`. ``restart`` more vectors are stored
        unless it is marked with :func:`~rans_warp.linalg.krylov.mark_linear`.
    tol, atol : float, optional
        Relative and absolute tolerances.
    restart, maxiter : int, optional
        Krylov subspace size and maximum total iterations.

    Returns
    -------
    KrylovResult
        Iterations and the true final residual.
    """
    return fgmres_core(A, b, x, M, tol, atol, restart, maxiter, b.layout)
