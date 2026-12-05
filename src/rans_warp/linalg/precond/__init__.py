"""Preconditioners for the block Jacobian (milestone M4).

* :mod:`rans_warp.linalg.precond.ilu` -- block ILU(0), level-scheduled or
  fine-grained iterative.

:class:`Preconditioner` gives the nonlinear solver one interface for these
and for Warp's own block-Jacobi preconditioners: create it once per
sparsity pattern, call :meth:`Preconditioner.update` with each new matrix.
"""

from __future__ import annotations

import warp.sparse as wps
from warp.optim.linear import LinearOperator, preconditioner

from rans_warp.linalg.precond.ilu import BlockILU0, LevelSchedule, level_schedule
from rans_warp.mesh.connectivity import SparsityPattern

__all__ = ["KINDS", "BlockILU0", "LevelSchedule", "Preconditioner", "level_schedule"]

#: Accepted preconditioner names and what they build.
KINDS: dict[str, str] = {
    "none": "no preconditioning",
    "diag": "Warp: scalar Jacobi",
    "block_jacobi_direct": "Warp: inverse of the 6x6 diagonal blocks",
    "ilu0": "block ILU(0), level-scheduled factorization and triangular solves (exact)",
    "ilu0_iterative": "block ILU(0), fine-grained iterative factorization and Jacobi triangular solves (GPU)",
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

    Raises
    ------
    ValueError
        For an unknown ``kind``.
    """

    def __init__(self, kind: str, pattern: SparsityPattern, sweeps: int = 3, trisolve_sweeps: int = 3):
        if kind not in KINDS:
            raise ValueError(f"Unknown preconditioner {kind!r}; choose from {sorted(KINDS)}")
        self.kind = kind
        self.pattern = pattern
        self.ilu: BlockILU0 | None = None
        if kind == "ilu0":
            self.ilu = BlockILU0(pattern, "levels", "levels")
        elif kind == "ilu0_iterative":
            self.ilu = BlockILU0(pattern, "iterative", "jacobi", sweeps=sweeps, trisolve_sweeps=trisolve_sweeps)

    def update(self, A: wps.BsrMatrix) -> LinearOperator | None:
        """Build the preconditioner of a matrix.

        Parameters
        ----------
        A : warp.sparse.BsrMatrix
            ``mat66d`` matrix on :attr:`pattern`.

        Returns
        -------
        warp.optim.linear.LinearOperator or None
            The operator approximating :math:`A^{-1}` (``None`` for ``"none"``).
        """
        if self.kind == "none":
            return None
        if self.ilu is not None:
            return self.ilu.factorize(A).as_operator()
        return preconditioner(A, self.kind)
