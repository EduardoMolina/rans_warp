"""Preconditioners for the block Jacobian (milestone M4).

* :mod:`rans_warp.linalg.precond.ilu` -- block ILU(0), level-scheduled or
  fine-grained iterative.
* :mod:`rans_warp.linalg.precond.iluk` -- block ILU(k), with level-of-fill.
* :mod:`rans_warp.linalg.precond.line` -- line-implicit (block Thomas along
  lines of strongly coupled nodes, :mod:`rans_warp.mesh.lines`).
* :mod:`rans_warp.linalg.precond.ilub` -- damped Richardson iterations on the
  block ILU(0) of a dual-CFL matrix (ILUB, :cite:t:`ahrabi2020`).

:class:`Preconditioner` gives the nonlinear solver one interface for these
and for Warp's own block-Jacobi preconditioners: create it once per
sparsity pattern, call :meth:`Preconditioner.update` with each new matrix.
"""

from __future__ import annotations

import warp.sparse as wps
from warp.optim.linear import LinearOperator, preconditioner

from rans_warp.linalg.precond.ilu import BlockILU0, LevelSchedule, level_schedule
from rans_warp.linalg.precond.ilub import BlockILUSmoother
from rans_warp.linalg.precond.iluk import BlockILUK, fill_pattern
from rans_warp.linalg.precond.line import LinePreconditioner
from rans_warp.mesh.connectivity import SparsityPattern
from rans_warp.mesh.lines import LineSet, build_lines

__all__ = ["KINDS", "BlockILU0", "BlockILUK", "BlockILUSmoother", "LevelSchedule", "LinePreconditioner", "Preconditioner",
           "fill_pattern", "level_schedule"]

#: Accepted preconditioner names and what they build.
KINDS: dict[str, str] = {
    "none": "no preconditioning",
    "diag": "Warp: scalar Jacobi",
    "block_jacobi_direct": "Warp: inverse of the 6x6 diagonal blocks",
    "ilu0": "block ILU(0), level-scheduled factorization and triangular solves (exact)",
    "ilu0_iterative": "block ILU(0), fine-grained iterative factorization and Jacobi triangular solves (GPU)",
    "iluk": "block ILU(k), level-scheduled, with level of fill k = ilu_fill (more memory, fewer iterations)",
    "line": "line Jacobi: block Thomas along geometric lines, block Jacobi elsewhere",
    "line_gs": "multicolor symmetric line Gauss-Seidel along geometric lines",
    "ilub": "damped Richardson iterations on the block ILU(0) of a dual-CFL matrix (Ahrabi-Mavriplis ILUB)",
}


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
        Node coordinates, from which ``"line"`` builds its lines.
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

    Raises
    ------
    ValueError
        For an unknown ``kind``, or a line kind without ``coords`` or ``lines``.
    """

    def __init__(self, kind: str, pattern: SparsityPattern, sweeps: int = 3, trisolve_sweeps: int = 3,
                 coords=None, lines: LineSet | None = None, line_aspect: float = 4.0, line_sweeps: int = 1,
                 ilub_sweeps: int = 20, ilub_relaxation: float = 0.4, ilu_fill: int = 1):
        if kind not in KINDS:
            raise ValueError(f"Unknown preconditioner {kind!r}; choose from {sorted(KINDS)}")
        self.kind = kind
        self.pattern = pattern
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
            self.ilu = BlockILU0(pattern, "levels", "levels")
        elif kind == "iluk":
            self.ilu = BlockILUK(pattern, ilu_fill)
        elif kind == "ilub":
            self.ilub = BlockILUSmoother(pattern, ilub_sweeps, ilub_relaxation)
        elif kind == "ilu0_iterative":
            self.ilu = BlockILU0(pattern, "iterative", "jacobi", sweeps=sweeps, trisolve_sweeps=trisolve_sweeps)

    def update(self, A: wps.BsrMatrix, P: wps.BsrMatrix | None = None) -> LinearOperator | None:
        """Build the preconditioner of a matrix.

        Parameters
        ----------
        A : warp.sparse.BsrMatrix
            ``mat66d`` matrix on :attr:`pattern`.
        P : warp.sparse.BsrMatrix, optional
            Matrix to factor instead of ``A`` (dual CFL: the Jacobian with a capped
            pseudo-time term). ``"ilub"`` still iterates on ``A``.

        Returns
        -------
        warp.optim.linear.LinearOperator or None
            The operator approximating :math:`A^{-1}` (``None`` for ``"none"``).
        """
        if self.kind == "none":
            return None
        if self.ilub is not None:
            return self.ilub.factorize(A, P).as_operator()
        F = A if P is None else P
        if self.ilu is not None:
            return self.ilu.factorize(F).as_operator()
        if self.line is not None:
            return self.line.factorize(F).as_operator()
        return preconditioner(F, self.kind)
