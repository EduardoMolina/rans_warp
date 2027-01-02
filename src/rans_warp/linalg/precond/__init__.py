"""Preconditioners for the block Jacobian (milestone M4).

* :mod:`rans_warp.linalg.precond.ilu` -- block ILU(0), level-scheduled or
  fine-grained iterative.
* :mod:`rans_warp.linalg.precond.iluk` -- block ILU(k), with level-of-fill.
* :mod:`rans_warp.linalg.precond.line` -- line-implicit (block Thomas along
  lines of strongly coupled nodes, :mod:`rans_warp.mesh.lines`).
* :mod:`rans_warp.linalg.precond.ilub` -- damped Richardson iterations on the
  block ILU(0) of a dual-CFL matrix (ILUB, :cite:t:`ahrabi2020`).
* :mod:`rans_warp.linalg.precond.staged` -- matrices built in the storage of the
  factors, without a second copy.

:class:`Preconditioner` gives the nonlinear solver one interface for these
and for Warp's own block-Jacobi preconditioners: create it once per
sparsity pattern, call :meth:`Preconditioner.update` with each new matrix. If the
matrix to factor differs from the system matrix, build it with
:meth:`Preconditioner.stage`.
"""

from __future__ import annotations

import warp as wp
import warp.sparse as wps
from warp.optim.linear import LinearOperator, preconditioner

from rans_warp.linalg.krylov import mark_linear
from rans_warp.linalg.precond.coloring import CLUSTER_SIZE, ClusterOrdering, cluster_ordering
from rans_warp.linalg.precond.ilu import BlockILU0, LevelSchedule, level_schedule
from rans_warp.linalg.precond.ilub import BlockILUSmoother
from rans_warp.linalg.precond.iluk import BlockILUK, fill_pattern
from rans_warp.linalg.precond.line import LinePreconditioner
from rans_warp.linalg.precond.staged import BLOCK_TYPES, StagedMatrix, copy_blocks
from rans_warp.mesh.connectivity import SparsityPattern
from rans_warp.mesh.lines import LineSet, build_lines
from rans_warp.types import mat66d

__all__ = ["COORDINATE_KINDS", "ILU_KINDS", "KINDS", "BlockILU0", "BlockILUK", "BlockILUSmoother", "ClusterOrdering",
           "LevelSchedule", "LinePreconditioner", "Preconditioner", "StagedMatrix", "check_ilu_precision",
           "cluster_ordering", "fill_pattern", "level_schedule"]

#: Accepted preconditioner names and what they build.
KINDS: dict[str, str] = {
    "none": "no preconditioning",
    "diag": "Warp: scalar Jacobi",
    "block_jacobi_direct": "Warp: inverse of the 6x6 diagonal blocks",
    "ilu0": "block ILU(0), level-scheduled factorization and triangular solves (exact)",
    "ilu0_colored": "ilu0 with the rows renumbered by colored clusters: few levels on any grid size (GPU)",
    "ilu0_iterative": "block ILU(0), fine-grained iterative factorization and Jacobi triangular solves (GPU)",
    "iluk": "block ILU(k), level-scheduled, with level of fill k = ilu_fill (more memory, fewer iterations)",
    "line": "line Jacobi: block Thomas along geometric lines, block Jacobi elsewhere",
    "line_gs": "multicolor symmetric line Gauss-Seidel along geometric lines",
    "ilub": "damped Richardson iterations on the block ILU(0) of a dual-CFL matrix (Ahrabi-Mavriplis ILUB)",
}

#: The kinds with incomplete LU factors, whose storage precision can be chosen.
ILU_KINDS = ("ilu0", "ilu0_colored", "ilu0_iterative", "iluk", "ilub")

#: The kinds that use the node coordinates.
COORDINATE_KINDS = ("line", "line_gs", "ilu0_colored")


def check_ilu_precision(kind: str, precision: str) -> None:
    """Check the storage precision of the factors of a preconditioner.

    Parameters
    ----------
    kind : str
        One of :data:`KINDS`.
    precision : str
        ``"double"``, or ``"single"`` for a kind of :data:`ILU_KINDS`.

    Raises
    ------
    ValueError
        For an unknown precision, or ``"single"`` with a kind that has no such factors.
    """
    if precision not in BLOCK_TYPES:
        raise ValueError(f"ilu_precision must be one of {list(BLOCK_TYPES)}, got {precision!r}")
    if precision != "double" and kind not in ILU_KINDS:
        raise ValueError(f"ilu_precision = {precision!r} needs one of the preconditioners {list(ILU_KINDS)}, not {kind!r}")


class Preconditioner:
    """A preconditioner chosen by name, refreshed for every new matrix.

    Parameters
    ----------
    kind : str
        One of :data:`KINDS`.
    pattern : SparsityPattern
        Sparsity of the matrices it will be built from.
    sweeps : int, optional
        Factorization sweeps of ``"ilu0_iterative"``.
    trisolve_sweeps : int, optional
        Jacobi sweeps per triangular solve of ``"ilu0_iterative"``.
    coords : numpy.ndarray, optional
        Node coordinates, from which ``"line"`` builds its lines and ``"ilu0_colored"`` its clusters
        (without them, clusters of consecutive rows).
    lines : LineSet, optional
        Ready-made lines for ``"line"`` (instead of ``coords``).
    line_aspect : float, optional
        Anisotropy threshold of the line construction
        (:func:`rans_warp.mesh.lines.build_lines`).
    line_sweeps : int, optional
        Symmetric Gauss-Seidel sweeps per application of ``"line_gs"``.
    ilub_sweeps : int, optional
        Richardson iterations per application of ``"ilub"``.
    ilub_relaxation : float, optional
        Richardson damping of ``"ilub"``.
    ilu_fill : int, optional
        Level of fill of ``"iluk"``.
    ilu_precision : {"double", "single"}, optional
        Precision in which the factors of the :data:`ILU_KINDS` are stored
        (:class:`BlockILU0`); ``"single"`` halves their memory.
    source : warp.array, optional
        For matrices on a larger pattern (additive Schwarz): ``int32`` index in
        their blocks of every block of ``pattern``.
    ordering : ClusterOrdering, optional
        Ready-made renumbering for ``"ilu0_colored"`` (instead of ``coords``).
    cluster_size : int, optional
        Nodes per cluster of ``"ilu0_colored"`` (not used with ``ordering``).

    Raises
    ------
    ValueError
        For an unknown ``kind``, a line kind without ``coords`` or ``lines``, or :func:`check_ilu_precision`.
    """

    def __init__(self, kind: str, pattern: SparsityPattern, sweeps: int = 3, trisolve_sweeps: int = 3,
                 coords=None, lines: LineSet | None = None, line_aspect: float = 4.0, line_sweeps: int = 1,
                 ilub_sweeps: int = 20, ilub_relaxation: float = 0.4, ilu_fill: int = 1,
                 ilu_precision: str = "double", source: wp.array | None = None,
                 ordering: ClusterOrdering | None = None, cluster_size: int = CLUSTER_SIZE):
        if kind not in KINDS:
            raise ValueError(f"Unknown preconditioner {kind!r}; choose from {sorted(KINDS)}")
        check_ilu_precision(kind, ilu_precision)
        self.kind = kind
        self.pattern = pattern
        self.source = source
        self._matrix: wps.BsrMatrix | None = None  # own storage on the pattern, allocated when first needed
        self._staged: StagedMatrix | None = None
        self.ilu: BlockILU0 | None = None
        self.line: LinePreconditioner | None = None
        self.ilub: BlockILUSmoother | None = None
        if kind in ("line", "line_gs"):
            if lines is None:
                if coords is None:
                    raise ValueError("The line preconditioner needs node coordinates or lines.")
                lines = build_lines(coords, pattern, aspect=line_aspect)
            self.line = LinePreconditioner(pattern, lines, "jacobi" if kind == "line" else "gs", sweeps=line_sweeps)
        elif kind == "ilu0":
            self.ilu = BlockILU0(pattern, "levels", "levels", precision=ilu_precision)
        elif kind == "ilu0_colored":
            if ordering is None:
                ordering = cluster_ordering(pattern.offsets.numpy(), pattern.columns.numpy(), coords, cluster_size)
            dev = pattern.device
            renumbered = SparsityPattern(pattern.n_rows, pattern.nnz, wp.array(ordering.offsets, dtype=wp.int32, device=dev),
                                         wp.array(ordering.columns, dtype=wp.int32, device=dev), {}, dev)
            self.ilu = BlockILU0(renumbered, "levels", "levels", precision=ilu_precision, rows=ordering.rows)
            blocks = ordering.blocks if source is None else source.numpy()[ordering.blocks]
            self.source = wp.array(blocks, dtype=wp.int32, device=dev)
        elif kind == "iluk":
            self.ilu = BlockILUK(pattern, ilu_fill, precision=ilu_precision)
        elif kind == "ilub":
            self.ilub = BlockILUSmoother(pattern, ilub_sweeps, ilub_relaxation, precision=ilu_precision)
        elif kind == "ilu0_iterative":
            self.ilu = BlockILU0(pattern, "iterative", "jacobi", sweeps=sweeps, trisolve_sweeps=trisolve_sweeps,
                                 precision=ilu_precision)

    def _copy(self, A: wps.BsrMatrix) -> wps.BsrMatrix:
        """``A`` on :attr:`pattern`, in the storage of this object."""
        if self._matrix is None:
            self._matrix = self.pattern.make_matrix(mat66d)
        copy_blocks(self._matrix.values, A.values, self.pattern.nnz, self.source)
        return self._matrix

    def _restrict(self, A: wps.BsrMatrix) -> wps.BsrMatrix:
        """``A`` itself if it is on :attr:`pattern`, otherwise a copy of the blocks :attr:`source`."""
        return A if self.source is None else self._copy(A)

    def _inplace(self) -> BlockILU0 | None:
        """The factorization that can start from a matrix in its own storage, if any."""
        ilu = self.ilu if self.ilub is None else self.ilub.ilu
        return ilu if ilu is not None and ilu.factorization == "levels" else None

    def stage(self, A: wps.BsrMatrix, system: bool = False) -> StagedMatrix | None:
        """Copy a matrix to where it will be factored, to be modified there before :meth:`update`.

        ``"ilu0"``, ``"ilu0_colored"``, ``"iluk"`` and ``"ilub"`` factor in place: the copy is in the
        storage of the factors and takes no further memory. The other kinds need
        one more matrix, allocated at the first call.

        Parameters
        ----------
        A : warp.sparse.BsrMatrix
            ``mat66d`` matrix on :attr:`pattern` (or the larger one of :attr:`source`).
        system : bool, optional
            Whether the modified copy also replaces the system matrix, which
            ``"ilub"`` iterates on: that kind then needs one more matrix too.

        Returns
        -------
        StagedMatrix or None
            The copy, for the argument ``P`` of :meth:`update` (``None`` for ``"none"``).
            The operator of the last :meth:`update` is invalid from here on.
        """
        if self.kind == "none":
            return None
        ilu = self._inplace()
        if ilu is not None and not (system and self.ilub is not None):
            self._staged = ilu.load(A, self.source)
        else:
            M = self._copy(A)
            self._staged = StagedMatrix(M.values, self.pattern.diagonal_blocks(), self.pattern.n_rows,
                                        self.pattern.nnz, self.source, matrix=M)
        return self._staged

    def update(self, A: wps.BsrMatrix, P: StagedMatrix | None = None) -> LinearOperator | None:
        """Build the preconditioner of a matrix.

        Parameters
        ----------
        A : warp.sparse.BsrMatrix
            ``mat66d`` matrix on :attr:`pattern` (or the larger one of :attr:`source`).
        P : StagedMatrix, optional
            Matrix to factor instead of ``A``, from :meth:`stage` (dual CFL: the
            Jacobian with a capped pseudo-time term). ``"ilub"`` still iterates on
            ``A``, unless ``P`` was staged as the system matrix.

        Returns
        -------
        warp.optim.linear.LinearOperator or None
            The operator approximating :math:`A^{-1}` (``None`` for ``"none"``). It is marked as linear
            (:func:`rans_warp.linalg.krylov.mark_linear`), except that of ``"ilub"`` with its divergence test.

        Raises
        ------
        ValueError
            If ``P`` is not the matrix of the last :meth:`stage`, or was factored already.
        """
        if self.kind == "none":
            return None
        if P is not None and P is not self._staged:
            raise ValueError("P must come from the last call of stage() and can be factored only once")
        self._staged = None
        ilu = self._inplace()
        if ilu is not None and (P is None or P.matrix is None):  # factor in place
            if P is None:
                ilu.load(A, self.source)
            if self.ilub is not None:
                return self.ilub.factorize_loaded(self._restrict(A)).as_operator()
            return ilu.factorize_loaded().as_operator()
        F = self._restrict(A) if P is None else P.matrix
        if self.ilub is not None:
            return self.ilub.factorize(F).as_operator()
        if self.ilu is not None:
            return self.ilu.factorize(F).as_operator()
        if self.line is not None:
            return self.line.factorize(F).as_operator()
        return mark_linear(preconditioner(F, self.kind))
