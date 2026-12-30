"""Block incomplete LU factorization with zero fill, ILU(0).

The factors :math:`L` (unit block-lower) and :math:`U` (block-upper) live on
the sparsity pattern of the matrix, :math:`A \\approx LU`, and satisfy

.. math::

   (LU)_{ij} = A_{ij} \\quad \\text{for every stored block } (i, j).

Both are stored in one block array on the matrix pattern (strictly lower
blocks hold :math:`L`, the others :math:`U`), plus the inverses of the
diagonal blocks :math:`U_{ii}^{-1}` (:func:`warp.fem.linalg.inverse_qr`), so
that applying the preconditioner needs only block matrix-vector products.

Warp has no sparse ILU or sparse triangular solve, so both are written here,
in two flavours:

* **Level scheduling** (``factorization="levels"``, ``trisolve="levels"``).
  Row :math:`i` of the factorization and of the forward solve depends on the
  rows :math:`k < i` it is coupled to; its *level* is one more than the
  largest level among them. Rows of one level are independent and are
  processed by one kernel launch; levels follow each other. The backward
  solve uses the mirror levels. The result is the exact (sequential) ILU(0)
  for the given node ordering, whatever the device. The level structure
  depends only on the pattern and is built once, on the host.
* **Iterative, fine grained** (:cite:t:`chow2015`; ``factorization="iterative"``,
  ``trisolve="jacobi"``). Every stored block is updated in parallel from the
  previous iterate,

  .. math::

     L_{ij} = \\Big(A_{ij} - \\sum_{k<j} L_{ik}U_{kj}\\Big) U_{jj}^{-1}\\ (i > j), \\qquad
     U_{ij} = A_{ij} - \\sum_{k<i} L_{ik}U_{kj}\\ (i \\le j),

  for a fixed number of sweeps, starting from :math:`L = 0`, :math:`U` = the
  upper part of :math:`A`. The triangular systems are solved approximately
  with a fixed number of Jacobi sweeps. Each sweep is a single launch over
  all blocks (or rows), so this flavour suits GPUs, where the levels of a
  large mesh would serialize thousands of small launches. It converges to the
  exact ILU(0) after a finite number of sweeps (the depth of the dependency
  graph of the blocks; about twice the number of levels in our tests), and
  in practice a few sweeps give most of its benefit. The Jacobi triangular
  solves are exact after as many sweeps as there are levels.

The quality of ILU(0) depends on the node ordering.

The upper factor is stored row-scaled, :math:`U_{ii}^{-1}U_{ij}`, so that the
backward solve, like the forward one, updates the six components of a row
independently: on a GPU the level-scheduled solves use six threads per row
and the level loops are captured and replayed as graphs
(:mod:`rans_warp.linalg.graph`). On the CPU device one thread takes all rows in
order instead, which saves the launches and gives the same result.

With ``precision="single"`` the factors are stored in single precision, which
halves their memory. Only the stored numbers are rounded: every operation of the
factorization and of the solves, and all vectors, stay in double precision. The
preconditioner is then the exact inverse of slightly different factors, a fixed
linear map as before, and the Krylov solver still works on the double-precision
matrix. It can only change the number of iterations, not the solution.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import warp as wp
import warp.sparse as wps
from warp.fem.linalg import inverse_qr
from warp.optim.linear import LinearOperator

from rans_warp.linalg.graph import GraphRunner
from rans_warp.linalg.krylov import mark_linear
from rans_warp.linalg.precond.staged import (
    BLOCK_TYPES,
    StagedMatrix,
    block_overloads,
    copy_blocks,
    get_block,
    set_block,
)
from rans_warp.mesh.connectivity import SparsityPattern, find_block
from rans_warp.types import mat66d, vec6d

__all__ = ["TRISOLVE_BLOCK_DIM", "BlockILU0", "LevelSchedule", "level_schedule"]

#: Threads per CUDA block of the level-scheduled kernels. A level holds a few
#: dozen to a few hundred rows; small blocks spread it over many
#: multiprocessors (with Warp's default of 256 a level of 66 rows ran on one).
TRISOLVE_BLOCK_DIM = 32


# ----------------------------------------------------------------------------
# Level schedule (host)
# ----------------------------------------------------------------------------
@dataclass
class LevelSchedule:
    """Rows grouped into independent sets for the triangular sweeps.

    Attributes
    ----------
    lower_rows : numpy.ndarray
        Rows sorted by lower level (``int32``).
    lower_offsets : numpy.ndarray
        Start of each lower level in ``lower_rows`` (length ``n_lower + 1``).
    upper_rows, upper_offsets : numpy.ndarray
        Same for the upper (backward) levels, in the order they are processed.
    """

    lower_rows: np.ndarray
    lower_offsets: np.ndarray
    upper_rows: np.ndarray
    upper_offsets: np.ndarray

    @property
    def n_lower(self) -> int:
        """int: Number of lower (forward) levels."""
        return len(self.lower_offsets) - 1

    @property
    def n_upper(self) -> int:
        """int: Number of upper (backward) levels."""
        return len(self.upper_offsets) - 1


@wp.kernel
def _levels_kernel(offsets: wp.array(dtype=wp.int32), columns: wp.array(dtype=wp.int32),
                   lower: wp.array(dtype=wp.int32), upper: wp.array(dtype=wp.int32)):
    # sequential by nature: one thread walks the rows (run on the CPU device)
    n = lower.shape[0]
    for i in range(n):
        lev = int(0)
        for p in range(offsets[i], offsets[i + 1]):
            k = columns[p]
            if k < i:
                lev = wp.max(lev, lower[k] + 1)
        lower[i] = lev
    for t in range(n):
        i = n - 1 - t
        lev = int(0)
        for p in range(offsets[i], offsets[i + 1]):
            j = columns[p]
            if j > i:
                lev = wp.max(lev, upper[j] + 1)
        upper[i] = lev


def _group(levels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(levels, kind="stable").astype(np.int32)
    counts = np.bincount(levels, minlength=int(levels.max()) + 1 if len(levels) else 0)
    offsets = np.zeros(len(counts) + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    return order, offsets


def level_schedule(offsets: np.ndarray, columns: np.ndarray) -> LevelSchedule:
    """Level schedule of the lower and upper triangular parts of a pattern.

    Parameters
    ----------
    offsets : numpy.ndarray
        CSR row offsets (length ``n + 1``).
    columns : numpy.ndarray
        CSR column indices.

    Returns
    -------
    LevelSchedule
        Lower levels (forward solve and factorization) and upper levels
        (backward solve).
    """
    cpu = wp.get_device("cpu")
    n = len(offsets) - 1
    lower = wp.zeros(n, dtype=wp.int32, device=cpu)
    upper = wp.zeros(n, dtype=wp.int32, device=cpu)
    wp.launch(_levels_kernel, dim=1,
              inputs=[wp.array(np.asarray(offsets, dtype=np.int32), dtype=wp.int32, device=cpu),
                      wp.array(np.asarray(columns, dtype=np.int32), dtype=wp.int32, device=cpu)],
              outputs=[lower, upper], device=cpu)
    lr, lo = _group(lower.numpy())
    ur, uo = _group(upper.numpy())
    return LevelSchedule(lr, lo, ur, uo)


# ----------------------------------------------------------------------------
# Kernels
# ----------------------------------------------------------------------------
@wp.func
def _factor_row(i: int, offsets: wp.array(dtype=wp.int32), columns: wp.array(dtype=wp.int32),
                diag: wp.array(dtype=wp.int32), LU: wp.array(dtype=Any), Dinv: wp.array(dtype=Any)):
    ei = offsets[i + 1]
    for p in range(offsets[i], diag[i]):
        k = columns[p]
        Lik = get_block(LU, p) * get_block(Dinv, k)
        set_block(LU, p, Lik)
        # row i -= L_ik * (upper part of row k), restricted to the pattern of row i
        qi = p + 1
        qk = diag[k] + 1
        ek = offsets[k + 1]
        while qi < ei and qk < ek:
            ci = columns[qi]
            ck = columns[qk]
            if ci == ck:
                set_block(LU, qi, get_block(LU, qi) - Lik * get_block(LU, qk))
                qi += 1
                qk += 1
            elif ci < ck:
                qi += 1
            else:
                qk += 1
    set_block(Dinv, i, inverse_qr(get_block(LU, diag[i])))


@wp.kernel
def _ilu_rows_kernel(rows: wp.array(dtype=wp.int32), start: int, offsets: wp.array(dtype=wp.int32),
                     columns: wp.array(dtype=wp.int32), diag: wp.array(dtype=wp.int32),
                     LU: wp.array(dtype=Any), Dinv: wp.array(dtype=Any)):
    _factor_row(rows[start + wp.tid()], offsets, columns, diag, LU, Dinv)


@wp.kernel
def _iterative_init_kernel(offsets: wp.array(dtype=wp.int32), columns: wp.array(dtype=wp.int32),
                           diag: wp.array(dtype=wp.int32), A: wp.array(dtype=mat66d), LU: wp.array(dtype=Any),
                           Dinv: wp.array(dtype=Any)):
    i = wp.tid()
    for p in range(offsets[i], offsets[i + 1]):
        if columns[p] < i:
            set_block(LU, p, mat66d())
        else:
            set_block(LU, p, A[p])
    set_block(Dinv, i, inverse_qr(A[diag[i]]))


@wp.kernel
def _iterative_sweep_kernel(rows: wp.array(dtype=wp.int32), offsets: wp.array(dtype=wp.int32),
                            columns: wp.array(dtype=wp.int32), A: wp.array(dtype=mat66d),
                            LU_old: wp.array(dtype=Any), Dinv_old: wp.array(dtype=Any),
                            LU: wp.array(dtype=Any)):
    p = wp.tid()
    i = rows[p]
    j = columns[p]
    m = wp.min(i, j)
    s = A[p]
    # sum over k < min(i, j) with (i, k) and (k, j) stored
    for q in range(offsets[i], offsets[i + 1]):
        k = columns[q]
        if k >= m:
            break
        r = find_block(offsets, columns, k, j)
        if r >= 0:
            s = s - get_block(LU_old, q) * get_block(LU_old, r)
    if i > j:
        s = s * get_block(Dinv_old, j)
    set_block(LU, p, s)


@wp.kernel
def _diag_inverse_kernel(diag: wp.array(dtype=wp.int32), LU: wp.array(dtype=Any), Dinv: wp.array(dtype=Any)):
    i = wp.tid()
    set_block(Dinv, i, inverse_qr(get_block(LU, diag[i])))


@wp.kernel
def _scale_upper_kernel(offsets: wp.array(dtype=wp.int32), diag: wp.array(dtype=wp.int32),
                        Dinv: wp.array(dtype=Any), LU: wp.array(dtype=Any)):
    # U_ij <- U_ii^{-1} U_ij (j > i): the backward solve then needs no coupled 6x6 step per row
    i = wp.tid()
    for p in range(diag[i] + 1, offsets[i + 1]):
        set_block(LU, p, get_block(Dinv, i) * get_block(LU, p))


# The level-scheduled triangular solves use six threads per block row, one per
# component (thread 6r + k handles component k of the r-th row of the level):
# a level of a few dozen rows then spreads over several hundred threads, and
# the six threads of a row read one 6x6 block as 36 contiguous values. They
# are launched with small thread blocks (TRISOLVE_BLOCK_DIM) so that a level
# runs on many multiprocessors instead of one.
@wp.kernel
def _forward_rows_kernel(rows: wp.array(dtype=wp.int32), start: int, offsets: wp.array(dtype=wp.int32),
                         columns: wp.array(dtype=wp.int32), diag: wp.array(dtype=wp.int32),
                         LU: wp.array3d(dtype=Any), b: wp.array2d(dtype=wp.float64),
                         y: wp.array2d(dtype=wp.float64)):
    t = wp.tid()
    r = t // 6
    k = t - 6 * r
    i = rows[start + r]
    s = b[i, k]
    for p in range(offsets[i], diag[i]):
        c = columns[p]
        for m in range(6):
            s -= wp.float64(LU[p, k, m]) * y[c, m]
    y[i, k] = s


@wp.kernel
def _backward_rows_kernel(rows: wp.array(dtype=wp.int32), start: int, offsets: wp.array(dtype=wp.int32),
                          columns: wp.array(dtype=wp.int32), diag: wp.array(dtype=wp.int32),
                          LU: wp.array3d(dtype=Any), Dinv: wp.array3d(dtype=Any),
                          y: wp.array2d(dtype=wp.float64), x: wp.array2d(dtype=wp.float64)):
    # x_i = U_ii^{-1} y_i - sum_j (U_ii^{-1} U_ij) x_j, with the scaled upper blocks
    t = wp.tid()
    r = t // 6
    k = t - 6 * r
    i = rows[start + r]
    s = wp.float64(0.0)
    for m in range(6):
        s += wp.float64(Dinv[i, k, m]) * y[i, m]
    for p in range(diag[i] + 1, offsets[i + 1]):
        c = columns[p]
        for m in range(6):
            s -= wp.float64(LU[p, k, m]) * x[c, m]
    x[i, k] = s


# One thread per block row, for comparison with the six threads above.
@wp.kernel
def _forward_block_rows_kernel(rows: wp.array(dtype=wp.int32), start: int, offsets: wp.array(dtype=wp.int32),
                             columns: wp.array(dtype=wp.int32), diag: wp.array(dtype=wp.int32),
                             LU: wp.array(dtype=Any), b: wp.array(dtype=vec6d), y: wp.array(dtype=vec6d)):
    i = rows[start + wp.tid()]
    s = b[i]
    for p in range(offsets[i], diag[i]):
        s = s - get_block(LU, p) * y[columns[p]]
    y[i] = s


@wp.kernel
def _backward_block_rows_kernel(rows: wp.array(dtype=wp.int32), start: int, offsets: wp.array(dtype=wp.int32),
                              columns: wp.array(dtype=wp.int32), diag: wp.array(dtype=wp.int32),
                              LU: wp.array(dtype=Any), Dinv: wp.array(dtype=Any), y: wp.array(dtype=vec6d),
                              x: wp.array(dtype=vec6d)):
    i = rows[start + wp.tid()]
    s = get_block(Dinv, i) * y[i]
    for p in range(diag[i] + 1, offsets[i + 1]):  # scaled upper blocks U_ii^{-1} U_ij
        s = s - get_block(LU, p) * x[columns[p]]
    x[i] = s


# On the CPU device Warp runs the threads of a launch one after the other: levels bring nothing there, and one launch
# per level costs more than its rows. One thread takes all rows in order, with the operations of the level-scheduled
# kernels, so the results are the same to the last bit.
@wp.kernel
def _ilu_sequential_kernel(n: int, offsets: wp.array(dtype=wp.int32), columns: wp.array(dtype=wp.int32),
                           diag: wp.array(dtype=wp.int32), LU: wp.array(dtype=Any), Dinv: wp.array(dtype=Any)):
    for i in range(n):
        _factor_row(i, offsets, columns, diag, LU, Dinv)


@wp.kernel
def _solve_sequential_kernel(n: int, offsets: wp.array(dtype=wp.int32), columns: wp.array(dtype=wp.int32),
                             diag: wp.array(dtype=wp.int32), LU: wp.array(dtype=Any), Dinv: wp.array(dtype=Any),
                             b: wp.array(dtype=vec6d), y: wp.array(dtype=vec6d), x: wp.array(dtype=vec6d)):
    for i in range(n):
        s = b[i]
        for p in range(offsets[i], diag[i]):
            s = s - get_block(LU, p) * y[columns[p]]
        y[i] = s
    for t in range(n):
        i = n - 1 - t
        s = get_block(Dinv, i) * y[i]
        for p in range(diag[i] + 1, offsets[i + 1]):  # scaled upper blocks U_ii^{-1} U_ij
            s = s - get_block(LU, p) * x[columns[p]]
        x[i] = s


@wp.kernel
def _forward_jacobi_kernel(offsets: wp.array(dtype=wp.int32), columns: wp.array(dtype=wp.int32),
                           diag: wp.array(dtype=wp.int32), LU: wp.array(dtype=Any), b: wp.array(dtype=vec6d),
                           y_old: wp.array(dtype=vec6d), y: wp.array(dtype=vec6d)):
    i = wp.tid()
    s = b[i]
    for p in range(offsets[i], diag[i]):
        s = s - get_block(LU, p) * y_old[columns[p]]
    y[i] = s


@wp.kernel
def _backward_jacobi_kernel(offsets: wp.array(dtype=wp.int32), columns: wp.array(dtype=wp.int32),
                            diag: wp.array(dtype=wp.int32), LU: wp.array(dtype=Any), Dinv: wp.array(dtype=Any),
                            y: wp.array(dtype=vec6d), x_old: wp.array(dtype=vec6d), x: wp.array(dtype=vec6d)):
    i = wp.tid()
    s = get_block(Dinv, i) * y[i]
    for p in range(diag[i] + 1, offsets[i + 1]):  # scaled upper blocks U_ii^{-1} U_ij
        s = s - get_block(LU, p) * x_old[columns[p]]
    x[i] = s


@wp.kernel
def _diag_apply_kernel(Dinv: wp.array(dtype=Any), b: wp.array(dtype=vec6d), x: wp.array(dtype=vec6d)):
    i = wp.tid()
    x[i] = get_block(Dinv, i) * b[i]


#: The kernels that read or write stored factors, with these arguments.
_FACTOR_KERNELS = {
    **dict.fromkeys((_ilu_rows_kernel, _iterative_init_kernel, _diag_inverse_kernel, _scale_upper_kernel,
                     _backward_rows_kernel, _backward_block_rows_kernel, _backward_jacobi_kernel, _ilu_sequential_kernel,
                     _solve_sequential_kernel), ("LU", "Dinv")),
    **dict.fromkeys((_forward_rows_kernel, _forward_block_rows_kernel, _forward_jacobi_kernel), ("LU",)),
    _iterative_sweep_kernel: ("LU_old", "Dinv_old", "LU"),
    _diag_apply_kernel: ("Dinv",),
}


@lru_cache
def _instances(precision: str) -> dict:
    """The kernels of :data:`_FACTOR_KERNELS` for one storage precision.

    All at once, so that the module compiles once and not at every first launch.
    """
    return {kernel: block_overloads(kernel, *names, precisions=(precision,))[precision]
            for kernel, names in _FACTOR_KERNELS.items()}


_instances("double")  # "single" when the first factors use it: runs without them do not compile it


@wp.kernel
def _lincomb_kernel(a: wp.array(dtype=vec6d), b: wp.array(dtype=vec6d), alpha: wp.float64, beta: wp.float64,
                    out: wp.array(dtype=vec6d)):
    i = wp.tid()
    out[i] = alpha * a[i] + beta * b[i]


@wp.kernel
def _row_index_kernel(offsets: wp.array(dtype=wp.int32), rows: wp.array(dtype=wp.int32)):
    i = wp.tid()
    for p in range(offsets[i], offsets[i + 1]):
        rows[p] = i


# ----------------------------------------------------------------------------
# Preconditioner
# ----------------------------------------------------------------------------
class BlockILU0:
    """Block ILU(0) preconditioner for ``mat66d`` matrices on a fixed pattern.

    Construct once per pattern (the level schedule is built here), then call
    :meth:`factorize` whenever the matrix values change and :meth:`apply`
    (or the operator from :meth:`as_operator`) inside the Krylov solver.
    The level-scheduled factorization works in place, so a matrix can also be
    assembled in the storage of the factors: :meth:`load`, changes to the loaded
    blocks, :meth:`factorize_loaded`.

    The level-scheduled factorization and triangular solves are replayed as
    graphs (:class:`rans_warp.linalg.graph.GraphRunner`): on a GPU each is
    then one graph launch instead of one kernel launch per level. The
    right-hand side and the solution pass through fixed buffers for that
    (two copies per application).

    Parameters
    ----------
    pattern : SparsityPattern
        Pattern of the matrices to factorize (sorted columns, a diagonal
        block in every row).
    factorization : {"levels", "iterative"}, optional
        Exact level-scheduled factorization, or fine-grained iterative sweeps.
    trisolve : {"levels", "jacobi"}, optional
        Exact level-scheduled triangular solves, or Jacobi sweeps.
    sweeps : int, optional
        Number of sweeps of the iterative factorization.
    trisolve_sweeps : int, optional
        Number of Jacobi sweeps per triangular solve.
    capture : bool or None, optional
        Replay the factorization and the solves as graphs; ``None``: on CUDA
        devices (:func:`rans_warp.linalg.graph.capture_default`).
    component_threads : bool or None, optional
        Level-scheduled solves with six threads per row (one per component)
        instead of one; ``None``: on CUDA devices. Same result either way.
    sequential : bool or None, optional
        One thread takes all rows in order instead of a launch per level; ``None``: on the CPU device, where the
        threads of a launch run one after the other anyway, unless ``component_threads`` is given. Same result as
        with one thread per row, to the last bit.
    precision : {"double", "single"}, optional
        Precision of the stored factors (:attr:`LU`, :attr:`Dinv`); all arithmetic is double.

    Attributes
    ----------
    pattern : SparsityPattern
        The pattern.
    schedule : LevelSchedule or None
        Level schedule (``None`` when no level-scheduled step is used).
    LU : warp.array
        Factors on the pattern (``mat66d`` or ``mat66f``, one per stored block): the strictly
        lower blocks hold :math:`L_{ij}`, the diagonal blocks :math:`U_{ii}`,
        and the strictly upper blocks the row-scaled :math:`U_{ii}^{-1}U_{ij}`.
    Dinv : warp.array
        Inverses of the diagonal blocks of :math:`U`, of the same type.
    precision : str
        Precision of the stored factors.
    component_threads : bool
        Whether the level-scheduled solves use six threads per row.
    sequential : bool
        Whether the factorization and the solves are one launch of one thread each.

    Raises
    ------
    ValueError
        For unknown options or a row without a diagonal block.
    """

    def __init__(self, pattern: SparsityPattern, factorization: str = "levels", trisolve: str = "levels",
                 sweeps: int = 3, trisolve_sweeps: int = 3, capture: bool | None = None,
                 component_threads: bool | None = None, sequential: bool | None = None, precision: str = "double"):
        if factorization not in ("levels", "iterative"):
            raise ValueError(f"factorization must be 'levels' or 'iterative', got {factorization!r}")
        if trisolve not in ("levels", "jacobi"):
            raise ValueError(f"trisolve must be 'levels' or 'jacobi', got {trisolve!r}")
        if sweeps < 1 or trisolve_sweeps < 1:
            raise ValueError("sweeps and trisolve_sweeps must be at least 1")
        if precision not in BLOCK_TYPES:
            raise ValueError(f"precision must be one of {list(BLOCK_TYPES)}, got {precision!r}")
        self.precision = precision
        self._kernels = _instances(precision)
        block = BLOCK_TYPES[precision]
        self.pattern = pattern
        # where the blocks of a matrix go in LU (None: same order), and how many there are
        self._target: wp.array | None = None
        self._n_blocks = pattern.nnz
        self._matrix_diag: wp.array | None = None  # diagonal block in LU of every matrix row (None: same row order)
        self.factorization = factorization
        self.trisolve = trisolve
        self.sweeps = int(sweeps)
        self.trisolve_sweeps = int(trisolve_sweeps)
        dev = self.device = pattern.device
        self.component_threads = dev.is_cuda if component_threads is None else bool(component_threads)
        self.sequential = dev.is_cpu and component_threads is None if sequential is None else bool(sequential)
        n, nnz = pattern.n_rows, pattern.nnz
        self.diag = pattern.diagonal_blocks()
        if n and int(self.diag.numpy().min()) < 0:
            raise ValueError("Every row needs a diagonal block for ILU(0).")
        self.LU = wp.zeros(nnz, dtype=block, device=dev)
        self.Dinv = wp.zeros(n, dtype=block, device=dev)
        self._LU3 = self.LU.view(block._wp_scalar_type_)  # (nnz, 6, 6) views for the per-component kernels
        self._Dinv3 = self.Dinv.view(block._wp_scalar_type_)
        self._y = wp.zeros(n, dtype=vec6d, device=dev)
        self._t = wp.zeros(n, dtype=vec6d, device=dev)
        self._x = wp.zeros(n, dtype=vec6d, device=dev)
        self._b_in = wp.zeros(n, dtype=vec6d, device=dev)  # fixed buffers of the captured solve
        self._x_out = wp.zeros(n, dtype=vec6d, device=dev)
        self.schedule = None
        if factorization == "levels" or trisolve == "levels":
            self.schedule = level_schedule(pattern.offsets.numpy(), pattern.columns.numpy())
            s = self.schedule
            self._lower_rows = wp.array(s.lower_rows, dtype=wp.int32, device=dev)
            self._upper_rows = wp.array(s.upper_rows, dtype=wp.int32, device=dev)
            self._lower_sizes = [(int(s.lower_offsets[k]), int(s.lower_offsets[k + 1] - s.lower_offsets[k]))
                                 for k in range(s.n_lower)]
            self._upper_sizes = [(int(s.upper_offsets[k]), int(s.upper_offsets[k + 1] - s.upper_offsets[k]))
                                 for k in range(s.n_upper)]
        if factorization == "iterative":
            self._block_rows = wp.empty(nnz, dtype=wp.int32, device=dev)
            wp.launch(_row_index_kernel, dim=n, inputs=[pattern.offsets], outputs=[self._block_rows], device=dev)
            self._LU_old = wp.zeros(nnz, dtype=block, device=dev)
        self._factor_graph = GraphRunner(dev, lambda s: s._factor_body(), capture, owner=self)
        self._solve_graph = GraphRunner(dev, lambda s: s.solve(s._b_in, s._x_out), capture, owner=self)
        self._factor_vals: wp.array | None = None

    @property
    def shape(self) -> tuple[int, int]:
        """tuple of int: Scalar shape of the operator."""
        return (6 * self.pattern.n_rows, 6 * self.pattern.n_rows)

    @property
    def capture(self) -> bool:
        """bool: Whether the factorization and the solves are replayed as graphs."""
        return self._solve_graph.enabled

    def factorize(self, A: wps.BsrMatrix) -> BlockILU0:
        """Compute the factors of a matrix on :attr:`pattern`.

        Parameters
        ----------
        A : warp.sparse.BsrMatrix
            ``mat66d`` matrix whose blocks are stored in pattern order (as
            made by :meth:`SparsityPattern.make_matrix`).

        Returns
        -------
        BlockILU0
            ``self``.
        """
        if self.factorization == "levels":
            self.load(A)
            return self.factorize_loaded()
        # the iterative sweeps read A: capture per matrix buffer
        vals = self._factor_vals = A.values[: self.pattern.nnz]
        self._factor_graph((vals.ptr,))
        return self

    def load(self, A: wps.BsrMatrix, source: wp.array | None = None) -> StagedMatrix:
        """Copy a matrix into the storage of the factors, which it overwrites.

        Parameters
        ----------
        A : warp.sparse.BsrMatrix
            ``mat66d`` matrix whose blocks are stored in pattern order.
        source : warp.array, optional
            For ``A`` on a larger pattern: ``int32`` index in its blocks of every
            block copied.

        Returns
        -------
        StagedMatrix
            The matrix in :attr:`LU`; its blocks may be changed before
            :meth:`factorize_loaded`.

        Raises
        ------
        ValueError
            For the iterative factorization, whose sweeps read the matrix.
        """
        if self.factorization != "levels":
            raise ValueError("only the level-scheduled factorization works in place")
        if self._target is not None:  # blocks of the fill
            self.LU.zero_()
        copy_blocks(self.LU, A.values, self._n_blocks, source, self._target)
        diag = self.diag if self._matrix_diag is None else self._matrix_diag
        return StagedMatrix(self.LU, diag, self.pattern.n_rows, self._n_blocks, source, self._target)

    def factorize_loaded(self) -> BlockILU0:
        """Factor the matrix that :meth:`load` put into :attr:`LU`, in place.

        Returns
        -------
        BlockILU0
            ``self``.
        """
        self._factor_graph(())
        return self

    def _factor_body(self) -> None:
        p, dev, k = self.pattern, self.device, self._kernels
        if self.factorization == "levels" and self.sequential:
            wp.launch(k[_ilu_sequential_kernel], dim=1, inputs=[p.n_rows, p.offsets, p.columns, self.diag],
                      outputs=[self.LU, self.Dinv], device=dev)
        elif self.factorization == "levels":
            for start, size in self._lower_sizes:
                wp.launch(k[_ilu_rows_kernel], dim=size,
                          inputs=[self._lower_rows, start, p.offsets, p.columns, self.diag],
                          outputs=[self.LU, self.Dinv], device=dev, block_dim=TRISOLVE_BLOCK_DIM)
        else:
            vals = self._factor_vals
            bufs = (self.LU, self._LU_old)
            wp.launch(k[_iterative_init_kernel], dim=p.n_rows, inputs=[p.offsets, p.columns, self.diag, vals],
                      outputs=[bufs[0], self.Dinv], device=dev)
            for s in range(self.sweeps):
                old, new = bufs[s % 2], bufs[(s + 1) % 2]
                wp.launch(k[_iterative_sweep_kernel], dim=p.nnz,
                          inputs=[self._block_rows, p.offsets, p.columns, vals, old, self.Dinv],
                          outputs=[new], device=dev)
                wp.launch(k[_diag_inverse_kernel], dim=p.n_rows, inputs=[self.diag, new], outputs=[self.Dinv],
                          device=dev)
            if self.sweeps % 2:  # the result is in the second buffer: keep self.LU fixed
                wp.copy(self.LU, self._LU_old)
        wp.launch(k[_scale_upper_kernel], dim=p.n_rows, inputs=[p.offsets, self.diag, self.Dinv], outputs=[self.LU],
                  device=dev)

    def apply(self, b: wp.array, x: wp.array) -> None:
        """Solve :math:`LU x = b` (exactly or by sweeps, see ``trisolve``).

        Parameters
        ----------
        b : warp.array
            Right-hand side (``vec6d``).
        x : warp.array
            Output (``vec6d``), overwritten; may not alias ``b``.
        """
        if not self.capture:
            self.solve(b, x)
            return
        wp.copy(self._b_in, b)
        self._solve_graph(())
        wp.copy(x, self._x_out)

    def solve(self, b: wp.array, x: wp.array) -> None:
        """Launch the triangular solves directly (no graph); for callers that capture them themselves.

        Parameters
        ----------
        b : warp.array
            Right-hand side (``vec6d``, contiguous).
        x : warp.array
            Output (``vec6d``, contiguous), overwritten; may not alias ``b``.
        """
        p, dev, n, k = self.pattern, self.device, self.pattern.n_rows, self._kernels
        y = self._y
        if self.trisolve == "levels" and self.sequential:
            wp.launch(k[_solve_sequential_kernel], dim=1,
                      inputs=[n, p.offsets, p.columns, self.diag, self.LU, self.Dinv, b], outputs=[y, x], device=dev)
            return
        if self.trisolve == "levels" and not self.component_threads:
            for start, size in self._lower_sizes:
                wp.launch(k[_forward_block_rows_kernel], dim=size,
                          inputs=[self._lower_rows, start, p.offsets, p.columns, self.diag, self.LU, b],
                          outputs=[y], device=dev)
            for start, size in self._upper_sizes:
                wp.launch(k[_backward_block_rows_kernel], dim=size,
                          inputs=[self._upper_rows, start, p.offsets, p.columns, self.diag, self.LU, self.Dinv, y],
                          outputs=[x], device=dev)
            return
        if self.trisolve == "levels":
            b2, y2, x2 = b.view(wp.float64), y.view(wp.float64), x.view(wp.float64)
            for start, size in self._lower_sizes:
                wp.launch(k[_forward_rows_kernel], dim=6 * size,
                          inputs=[self._lower_rows, start, p.offsets, p.columns, self.diag, self._LU3, b2],
                          outputs=[y2], device=dev, block_dim=TRISOLVE_BLOCK_DIM)
            for start, size in self._upper_sizes:
                wp.launch(k[_backward_rows_kernel], dim=6 * size,
                          inputs=[self._upper_rows, start, p.offsets, p.columns, self.diag, self._LU3,
                                  self._Dinv3, y2],
                          outputs=[x2], device=dev, block_dim=TRISOLVE_BLOCK_DIM)
            return
        # Jacobi sweeps, starting from y = b and x = U_D^{-1} y
        wp.copy(y, b)
        t = self._t
        for _ in range(self.trisolve_sweeps):
            wp.launch(k[_forward_jacobi_kernel], dim=n, inputs=[p.offsets, p.columns, self.diag, self.LU, b, y],
                      outputs=[t], device=dev)
            y, t = t, y
        wp.launch(k[_diag_apply_kernel], dim=n, inputs=[self.Dinv, y], outputs=[x], device=dev)
        for _ in range(self.trisolve_sweeps):
            wp.launch(k[_backward_jacobi_kernel], dim=n,
                      inputs=[p.offsets, p.columns, self.diag, self.LU, self.Dinv, y, x], outputs=[t], device=dev)
            wp.copy(x, t)

    def as_operator(self) -> LinearOperator:
        """The preconditioner as a Warp linear operator (:math:`z = \\alpha M^{-1}x + \\beta y`).

        Returns
        -------
        warp.optim.linear.LinearOperator
            Operator usable as ``M`` in :func:`rans_warp.linalg.krylov.fgmres`
            and :func:`warp.optim.linear.gmres`.
        """
        n, dev = self.pattern.n_rows, self.device

        def matvec(x, y, z, alpha, beta):
            self.apply(x, self._x)
            # beta = 0: y is not read (it may be uninitialized, and 0 * nan = nan)
            wp.launch(_lincomb_kernel, dim=n,
                      inputs=[self._x, self._x if beta == 0.0 else y, wp.float64(alpha),
                              wp.float64(0.0 if beta == 0.0 else beta)],
                      outputs=[z], device=dev)

        return mark_linear(LinearOperator(shape=self.shape, dtype=wp.float64, device=dev, matvec=matvec))
