"""Where the time of a step on several GPUs goes (environment variable ``RANS_WARP_TIMING=1``).

At its third step a partitioned run then times the main operations twice: on the first
partition alone, and on all partitions. If the GPUs work at the same time, both take
about as long; if they work in turn, the second takes as many times longer as there are
GPUs. The comparison takes a few seconds and does not change the results.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable

import warp as wp

from rans_warp.linalg.graph import launch_together

__all__ = ["StepTiming", "timing_requested"]


def timing_requested() -> bool:
    """Whether ``RANS_WARP_TIMING`` asks for the comparison."""
    return os.environ.get("RANS_WARP_TIMING", "").strip() not in ("", "0")


def _seconds(run: Callable[[], object], repeat: int = 1) -> float:
    """Wall time of ``run``, with all devices idle before and after."""
    wp.synchronize()
    begin = time.perf_counter()
    for _ in range(repeat):
        run()
    wp.synchronize()
    return (time.perf_counter() - begin) / repeat


class StepTiming:
    """Times of single operations of a partitioned step.

    Parameters
    ----------
    disc : DistributedDiscretization
        The discretization.

    Attributes
    ----------
    rows : list of tuple
        ``(operation, seconds on the first partition alone or None, seconds on all)``.
    """

    def __init__(self, disc):
        self.disc = disc
        self.rows: list[tuple[str, float | None, float]] = []

    def assembly(self, U, coeffs, A) -> None:
        """Time residual and Jacobian; ``A`` is overwritten with the Jacobian.

        Parameters
        ----------
        U : DistributedVector
            State.
        coeffs : list
            Coefficients per partition.
        A : DistributedMatrix
            Matrix for the Jacobian.
        """
        d, u, c = self.disc.parts[0], U.parts[0], coeffs[0]
        self.rows.append(("residual", _seconds(lambda: d.residual(u, c)), _seconds(lambda: self.disc.residual(U, coeffs))))
        self.rows.append(("Jacobian", _seconds(lambda: d.jacobian(u, c, out=A.mats[0])),
                          _seconds(lambda: self.disc.jacobian(U, coeffs, out=A))))

    def factorization(self, update: Callable[[], object]):
        """Time the factorization.

        Parameters
        ----------
        update : callable
            Builds the preconditioner.

        Returns
        -------
        object
            What ``update`` returns.
        """
        out = []
        self.rows.append(("factorization", None, _seconds(lambda: out.append(update()))))
        return out[0]

    def solve(self, A, M, b, restart: int) -> None:
        """Time what every Krylov vector needs.

        Parameters
        ----------
        A : DistributedMatrix
            System matrix.
        M : object or None
            Preconditioner.
        b : DistributedVector
            A vector (not modified).
        restart : int
            Stored Krylov vectors.
        """
        space = b.layout
        z = space.zeros_like(b)
        ops = getattr(M, "ops", None)
        if ops and all(hasattr(op, "start") for op in ops):
            sizes = M.owner.sizes

            def start(n: int) -> None:
                with launch_together():
                    for op, x, k in zip(ops[:n], b.parts, sizes):
                        op.start(x[:k])

            start(len(ops))  # the first two calls are not replays of the graph
            start(len(ops))
            self.rows.append(("triangular solves", _seconds(lambda: start(1), 5), _seconds(lambda: start(len(ops)), 5)))
        if M is not None:
            self.rows.append(("preconditioner", None, _seconds(lambda: M.matvec(b, z, z, 1.0, 0.0), 5)))
        self.rows.append(("matrix product", None, _seconds(lambda: A.matvec(b, z, z, 1.0, 0.0), 5)))
        self.rows.append(("halo exchange", None, _seconds(z.exchange, 5)))
        basis = []
        self.rows.append((f"memory for {restart + 1} vectors", None, _seconds(lambda: basis.append(space.basis(b, restart + 1)))))
        V, k = basis[0], max(1, restart // 2)

        def orthonormalize() -> None:
            space.copy(V[k], b)
            space.orthonormalize(V, k)

        orthonormalize()
        self.rows.append((f"orthonormalization, {k} vectors", None, _seconds(orthonormalize, 5)))

    def table(self, phases: dict[str, float]) -> str:
        """The comparison as text.

        Parameters
        ----------
        phases : dict of str to float
            Parts of the step that was timed (:attr:`rans_warp.solver.ptc.PTCStep.phases`).

        Returns
        -------
        str
            One line per operation, times in ms.
        """
        n = len({d.device.alias for d in self.disc.parts})
        lines = [f"timing on {n} device(s), ms{'':15} first partition alone       all"]
        for name, alone, together in self.rows:
            first = "-" if alone is None else f"{1e3 * alone:.1f}"
            lines.append(f"  {name:<32} {first:>20} {1e3 * together:>9.1f}")
        lines.append("  this step, with the timing: " + ", ".join(f"{k} {v:.2f} s" for k, v in phases.items()))
        return "\n".join(lines)
