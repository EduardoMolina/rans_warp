"""Data-parallel operations of the PTC solver, on one device or over partitions.

:func:`rans_warp.solver.ptc.solve_ptc` does all its vector work through a
backend:

* :class:`SerialBackend` launches kernels on the discretization's device over
  all nodes and wraps Warp's arrays, matrices and preconditioners. It issues
  the same launches as the single-device solver always did.
* :class:`DistributedBackend` runs the same kernels on every partition of a
  :class:`~rans_warp.discretization.distributed.DistributedDiscretization`,
  over its local nodes (owned and halo). Every input of these element-wise
  kernels is consistent (equal halo and owner values: the discretization
  exchanges its residuals, volumes, time-step scales and strong-condition
  masks), so the outputs are consistent too. Reductions (limiter bounds,
  admissibility flags, norms) combine the partitions; matrices are
  :class:`~rans_warp.linalg.distributed.DistributedMatrix` objects, the
  preconditioner is additive Schwarz and the Krylov solver is
  :func:`~rans_warp.linalg.distributed.distributed_fgmres`.

Kernel arguments that differ per partition are passed as
:class:`~rans_warp.linalg.distributed.PerPart` lists or
:class:`~rans_warp.linalg.distributed.DistributedVector` objects; other
arguments are passed unchanged to every launch.
"""

from __future__ import annotations

import math

import numpy as np
import warp as wp
from warp.optim.linear import LinearOperator

from rans_warp.linalg.distributed import (
    AdditiveSchwarz,
    DistributedMatrix,
    DistributedVector,
    PerPart,
    distributed_fgmres,
)
from rans_warp.linalg.krylov import KrylovResult, solve_gmres
from rans_warp.linalg.precond import Preconditioner
from rans_warp.linalg.reductions import inner_product
from rans_warp.types import mat66d, vec6d

__all__ = ["DistributedBackend", "SerialBackend", "make_backend"]


class SerialBackend:
    """Operations on one device.

    Parameters
    ----------
    disc : EulerDiscretization
        The discretization.
    n : int
        Number of nodes.
    """

    distributed = False

    def __init__(self, disc, n: int):
        self.disc = disc
        self.dev = disc.device
        self.n = n

    # -- arrays ---------------------------------------------------------------
    def clone(self, x):
        """A copy of a nodal array."""
        return wp.clone(x)

    def empty_like(self, x):
        """An uninitialized nodal array like ``x``."""
        return wp.empty_like(x)

    def zeros_like(self, x):
        """A zero nodal array like ``x``."""
        return wp.zeros_like(x)

    def nodal(self, dtype):
        """An uninitialized nodal array of ``dtype``."""
        return wp.empty(self.n, dtype=dtype, device=self.dev)

    def ones_mask(self):
        """A ``vec6d`` array of ones per node."""
        return wp.array(np.ones((self.n, 6)), dtype=vec6d, device=self.dev)

    def scalar(self, dtype):
        """A one-element array (reduction target)."""
        return wp.empty(1, dtype=dtype, device=self.dev)

    def fill(self, x, value) -> None:
        """Set every entry of ``x`` (an array or one-element reduction array)."""
        x.fill_(value)

    def read_min(self, s) -> float:
        """Value of a min-reduction array."""
        return float(s.numpy()[0])

    def read_max(self, s) -> float:
        """Value of a max-reduction array."""
        return float(s.numpy()[0])

    def launch(self, kernel, inputs, outputs, dim=None) -> None:
        """Launch a kernel over the nodes (or ``dim`` threads)."""
        wp.launch(kernel, dim=self.n if dim is None else dim, inputs=inputs, outputs=outputs, device=self.dev)

    def norm(self, x) -> float:
        """Euclidean norm."""
        return math.sqrt(float(inner_product(x, x)))

    def argmin(self, w, which) -> tuple[float, int, int]:
        """Smallest nodal value of ``w``: (value, node, ``which`` at that node)."""
        wn = w.numpy()
        k = int(np.argmin(wn))
        return float(wn[k]), k, int(which.numpy()[k])

    # -- matrices -------------------------------------------------------------
    @property
    def volumes(self):
        """Lumped nodal volumes."""
        return self.disc.volumes

    def make_matrix(self):
        """A zero Jacobian-shaped matrix."""
        return self.disc.pattern.make_matrix(mat66d)

    def diagonal_blocks(self):
        """Diagonal block index of every row."""
        return self.disc.pattern.diagonal_blocks()

    def values(self, A):
        """Block values of a matrix."""
        return A.values

    def n_blocks(self, A):
        """Number of stored blocks (a launch size)."""
        return A.values.shape[0]

    def copy_values(self, dst, src) -> None:
        """``dst = src`` for matrices on the same pattern."""
        wp.copy(dst.values, src.values)

    # -- solvers --------------------------------------------------------------
    def preconditioner(self, st):
        """The preconditioner the settings select."""
        return Preconditioner(st.preconditioner, self.disc.pattern, st.ilu_sweeps, st.ilu_trisolve_sweeps,
                              coords=self.disc.mesh.coords if st.preconditioner.startswith("line") else None,
                              line_aspect=st.line_aspect, line_sweeps=st.line_sweeps,
                              ilub_sweeps=st.ilub_sweeps, ilub_relaxation=st.ilub_relaxation,
                              ilu_fill=st.ilu_fill)

    def gmres(self, A, b, x, M, st) -> KrylovResult:
        """Solve :math:`Ax = b` (``x`` holds the initial guess)."""
        _, lin = solve_gmres(A, b, x, tol=st.linear_tol, restart=st.linear_restart, maxiter=st.linear_maxiter,
                             precond=M)
        return lin

    def operator(self, matvec):
        """A matrix-free operator."""
        n = self.n
        return LinearOperator(shape=(6 * n, 6 * n), dtype=wp.float64, device=self.dev, matvec=matvec)


class _Operator:
    def __init__(self, matvec):
        self.matvec = matvec


class DistributedBackend(SerialBackend):
    """Operations over the partitions of a distributed discretization.

    Parameters
    ----------
    disc : DistributedDiscretization
        The discretization.
    """

    distributed = True

    def __init__(self, disc):
        self.disc = disc
        self.layout = disc.layout
        self.devices = self.layout.devices
        self.n = PerPart(self.layout.n_local)
        self.dev = self.devices[0]

    def _each(self, f):
        return PerPart(f(p, dev) for p, dev in enumerate(self.devices))

    def clone(self, x):
        return DistributedVector([wp.clone(a) for a in x.parts], self.layout)

    def empty_like(self, x):
        return self.layout.empty_like(x)

    def zeros_like(self, x):
        return self.layout.zeros_like(x)

    def nodal(self, dtype):
        return self._each(lambda p, dev: wp.empty(self.layout.n_local[p], dtype=dtype, device=dev))

    def ones_mask(self):
        return self._each(lambda p, dev: wp.array(np.ones((self.layout.n_local[p], 6)), dtype=vec6d, device=dev))

    def scalar(self, dtype):
        return self._each(lambda p, dev: wp.empty(1, dtype=dtype, device=dev))

    def fill(self, x, value) -> None:
        for a in (x.parts if isinstance(x, DistributedVector) else x):
            a.fill_(value)

    def read_min(self, s) -> float:
        return min(float(a.numpy()[0]) for a in s)

    def read_max(self, s) -> float:
        return max(float(a.numpy()[0]) for a in s)

    def launch(self, kernel, inputs, outputs, dim=None) -> None:
        def pick(a, p):
            if isinstance(a, DistributedVector):
                return a.parts[p]
            if isinstance(a, PerPart):
                return a[p]
            return a

        for p, dev in enumerate(self.devices):
            d = self.layout.n_local[p] if dim is None else pick(dim, p)
            wp.launch(kernel, dim=d, inputs=[pick(a, p) for a in inputs], outputs=[pick(a, p) for a in outputs],
                      device=dev)

    def norm(self, x) -> float:
        return self.layout.norm(x)

    def argmin(self, w, which) -> tuple[float, int, int]:
        best = (math.inf, -1, 0)
        for p, part in enumerate(self.layout.pmesh.parts):
            wn = w[p].numpy()[: part.n_owned]
            if len(wn) == 0:
                continue
            k = int(np.argmin(wn))
            if wn[k] < best[0]:
                best = (float(wn[k]), int(part.global_nodes[k]), int(which[p].numpy()[k]))
        return best

    @property
    def volumes(self):
        return self.disc.volumes

    def make_matrix(self):
        return DistributedMatrix([pat.make_matrix(mat66d) for pat in self.disc.patterns], self.layout)

    def diagonal_blocks(self):
        return PerPart(pat.diagonal_blocks() for pat in self.disc.patterns)

    def values(self, A):
        return PerPart(m.values for m in A.mats)

    def n_blocks(self, A):
        return PerPart(m.values.shape[0] for m in A.mats)

    def copy_values(self, dst, src) -> None:
        for a, b in zip(dst.mats, src.mats):
            wp.copy(a.values, b.values)

    def preconditioner(self, st):
        return AdditiveSchwarz(st.preconditioner, self.disc.patterns, self.layout, overlap=st.schwarz_overlap,
                               sweeps=st.ilu_sweeps, trisolve_sweeps=st.ilu_trisolve_sweeps,
                               line_aspect=st.line_aspect, line_sweeps=st.line_sweeps,
                               ilub_sweeps=st.ilub_sweeps, ilub_relaxation=st.ilub_relaxation,
                               ilu_fill=st.ilu_fill)

    def gmres(self, A, b, x, M, st) -> KrylovResult:
        return distributed_fgmres(A, b, x, M, tol=st.linear_tol, restart=st.linear_restart,
                                  maxiter=st.linear_maxiter)

    def operator(self, matvec):
        return _Operator(matvec)


def make_backend(disc, U0):
    """The backend of a discretization: distributed if it has a ``layout``, serial otherwise."""
    if getattr(disc, "layout", None) is not None:
        return DistributedBackend(disc)
    return SerialBackend(disc, U0.shape[0])
