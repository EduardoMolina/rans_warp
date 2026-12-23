"""Why does the line search reject every step of a stalled run?

Continues a run from its restart file by one linear solve (assembled Jacobian) and
studies the steady residual at that state and along the update. The files are only read.

1. Repeatability: the residual of the same state, evaluated several times. Differences
   above round-off mean an evaluation error (e.g. between devices), not the flow.
2. Residual along the update, :math:`\\|R(U + w\\,\\Delta U) - R(U)\\|` for decreasing
   ``w``. It is proportional to ``w`` where the residual is smooth; a value that stays
   the same as ``w`` shrinks is a jump. The second column keeps the SUPG and time-scale
   coefficients of ``U``: a jump that disappears there comes from the coefficients.
3. The nodes behind the residual, and behind its change at the smallest ``w`` that still
   shows the jump (or at the smallest ``w``).

Norms are the solver's: the turbulence residual is divided by ``turbulence_scale``.

Usage::

    python scripts/residual_check.py cases/HLPW6-TC1/case.toml \\
        --restart cases/HLPW6-TC1/output/tc1_4a_a10_restart.h5 [--cfl 100]
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from rans_warp.config.case import CaseError, load_case
from rans_warp.io.mesh_io import read_mesh
from rans_warp.io.restart import RestartError
from rans_warp.mesh.ordering import rcm_order, renumber_nodes
from rans_warp.runtime import initialize
from rans_warp.solver.driver import build_discretization, build_distributed_discretization, load_restart
from rans_warp.solver.ptc import solve_ptc

FRACTIONS = (1.0, 0.5, 0.25, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8)
EQUATIONS = ("mass", "x-mom", "y-mom", "z-mom", "energy", "SA")


def to_host(disc, v) -> np.ndarray:
    """Global host array of a serial or distributed nodal vector."""
    return disc.layout.to_global(v) if hasattr(disc, "layout") else v.numpy()


def to_device(disc, a, like):
    """The inverse of :func:`to_host`."""
    import warp as wp

    return disc.from_global(a) if hasattr(disc, "layout") else wp.array(a, dtype=like.dtype, device=like.device)


def newton_update(disc, solver, U0, start):
    """The update of one linear solve from ``U0`` (global array) and its attempt record."""
    trials = []
    residual = disc.residual

    def record(U, *args, **kwargs):
        if len(trials) < 2:  # the state itself, then the first point of the line search
            trials.append(to_host(disc, U).copy())
        return residual(U, *args, **kwargs)

    disc.residual = record
    try:
        res = solve_ptc(disc, U0, replace(solver, jfnk=False, max_iterations=1, rel_tol=0.0, abs_tol=0.0,
                                          verbose=False), restart=start)
    finally:
        del disc.residual  # back to the method of the class
    a = res.history[0].attempts[-1]
    if len(trials) < 2 or len(a.samples) < 2:
        return None, a
    return (trials[1] - trials[0]) / a.samples[1][0], a


def worst_nodes(disc, U, D, n) -> None:
    """Table of the nodes with the largest rows of ``D``."""
    size = np.linalg.norm(D, axis=1)
    total = max(float(np.sum(size**2)), 1e-300)
    wd = getattr(disc, "wall_distance", None)
    wd = np.full(len(U), np.nan) if wd is None else np.asarray(wd)
    order = np.argsort(size)[::-1]
    print(f"   10 nodes hold {np.sum(size[order[:10]]**2) / total:.0%} of the square, "
          f"1000 nodes {np.sum(size[order[:1000]]**2) / total:.0%}")
    print("   by equation: " + "  ".join(f"{e} {v:.2e}" for e, v in zip(EQUATIONS, np.linalg.norm(D, axis=0))))
    print("| node | x | y | z | wall distance | equation | value | state (p u v w T nu_t, or conservative) |")
    print("|" + " --- |" * 8)
    for i in order[:n]:
        k = int(np.argmax(np.abs(D[i])))
        x = disc.mesh.coords[i]
        print(f"| {i} | {x[0]:.5g} | {x[1]:.5g} | {x[2]:.5g} | {wd[i]:.4g} | {EQUATIONS[k]} | {D[i, k]:.2e} | "
              + " ".join(f"{v:.5g}" for v in U[i]) + " |")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("case", type=Path)
    ap.add_argument("--restart", type=Path, required=True, help="restart file of a run of this case and mesh")
    ap.add_argument("--cfl", type=float, default=None, help="CFL number of the step (default: the saved one)")
    ap.add_argument("--repeats", type=int, default=10, help="evaluations of the repeatability test (default 10)")
    ap.add_argument("--nodes", type=int, default=12, help="nodes listed (default 12)")
    ap.add_argument("--partitions", type=int, default=None, help="default: the case's")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    if not args.restart.is_file():
        ap.error(f"no restart file {args.restart}")
    initialize()
    try:
        case = load_case(args.case)
        if args.device:
            case = replace(case, device=args.device)
        if args.partitions:
            case = replace(case, parallel=replace(case.parallel, partitions=args.partitions))
        mesh = read_mesh(case.mesh.file, fix=case.mesh.fix, device=case.device)
        if case.mesh.reorder == "rcm":
            mesh = renumber_nodes(mesh, rcm_order(mesh))
        build = build_distributed_discretization if case.parallel.partitions > 1 else build_discretization
        disc = build(case, mesh)
        U0, start, _ = load_restart(args.restart, disc, case.flow.equations, args.cfl)
    except (CaseError, RestartError) as exc:
        print(f"error: {exc}")
        return 2
    weight = np.array([1.0] * 5 + [1.0 / case.solver.turbulence_scale])
    U = to_host(disc, U0).copy()

    def residual(a, coeffs=None):
        return to_host(disc, disc.residual(to_device(disc, a, U0), coeffs)) * weight

    R0 = residual(U)
    print(f"{args.restart}: step {start.iteration}, CFL {start.cfl:.4g}, residual {np.linalg.norm(R0):.6e}")

    print(f"\n1. Repeatability ({args.repeats} evaluations of the same state)")
    diffs = [float(np.linalg.norm(residual(U) - R0)) for _ in range(args.repeats)]
    print("   change of the residual: " + " ".join(f"{d:.1e}" for d in diffs), flush=True)

    dU, a = newton_update(disc, case.solver, U0, start)
    print(f"\n2. Along the update (linear residual {a.linear_relative:.2e}, {a.linear.iterations} vectors, "
          f"{'accepted' if a.accepted else 'rejected: ' + a.reason})")
    if dU is None:
        print("   no line search was made (the linear solve was rejected): choose a smaller --cfl")
    else:
        print("   largest change of each unknown: " + " ".join(f"{v:.2e}" for v in np.abs(dU).max(axis=0)))
        frozen = disc.coefficients(to_device(disc, U, U0))
        print("| w | change of R | change / w | frozen coefficients |")
        print("|" + " --- |" * 4)
        rows = []
        for w in FRACTIONS:
            D = residual(U + w * dU) - R0
            c = float(np.linalg.norm(D))
            f = float(np.linalg.norm(residual(U + w * dU, frozen) - R0))
            rows.append((w, c, D))
            print(f"| {w:g} | {c:.3e} | {c / w:.3e} | {f:.3e} |", flush=True)
        # the smallest w whose change is still a good part of the one at 0.25
        reference = next(c for w, c, _ in rows if w == 0.25)
        w, _, D = next(((w, c, D) for w, c, D in reversed(rows) if c > 0.3 * reference), rows[-1])
        print(f"\n3a. Nodes behind the change at w = {w:g}")
        worst_nodes(disc, U, D, args.nodes)
    print("\n3b. Nodes behind the residual itself")
    worst_nodes(disc, U, R0, args.nodes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
