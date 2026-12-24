"""Why does the line search reject every step of a stalled run?

Continues a run from its restart file by one linear solve (assembled Jacobian) and
studies the steady residual at that state and along the update. The files are only read.

1. Repeatability: the residual of the same state, evaluated several times. Differences
   above round-off mean an evaluation error (e.g. between devices), not the flow.
2. Residual along the update, :math:`\\|R(U + w\\,\\Delta U) - R(U)\\|` for decreasing
   ``w``. It is proportional to ``w`` where the residual is smooth; a value that stays
   the same as ``w`` shrinks is a jump. The second column keeps the SUPG and time-scale
   coefficients of ``U``: a jump that disappears there comes from the coefficients.
3. The jump: the interval of ``w`` where the residual changes fastest is bisected, and the nodes
   behind the change are listed. The cells around the first of them are then computed alone, on
   the CPU and on the device of the case (does the jump come back, and in which part of the
   coefficients?), and written to ``--save``, a small file that is enough to study the jump
   elsewhere.
4. The nodes behind the residual itself.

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
from rans_warp.mesh.mesh import UnstructuredMesh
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


def locate_jump(rows, change, bisections, noise=0.0):
    """Bisect the interval of the sweep with the fastest change; ``None`` if no rate stands out.

    The state itself (``w = 0``) is the first end: a stalled run can sit right at the jump. Changes
    below 10 times ``noise`` (the repeatability) are not a jump.

    ``rows`` are ``(w, R(w) - R(0))``, ``change`` evaluates the second item. Returns the two ends.
    """
    ends = [r for r in sorted(rows, key=lambda r: r[0]) if r[0] >= 1e-3]  # below, round-off
    ends.insert(0, (0.0, np.zeros_like(ends[0][1])))
    size = [np.linalg.norm(b[1] - a[1]) for a, b in zip(ends, ends[1:])]
    rate = [np.linalg.norm(b[1] - a[1]) / (b[0] - a[0]) for a, b in zip(ends, ends[1:])]
    k = int(np.argmax(rate))
    if size[k] <= 10.0 * noise or rate[k] < 3.0 * np.median(rate):
        return None
    lo, hi = ends[k], ends[k + 1]
    for _ in range(bisections):
        w = 0.5 * (lo[0] + hi[0])
        mid = (w, change(w))
        if np.linalg.norm(mid[1] - lo[1]) > np.linalg.norm(hi[1] - mid[1]):
            hi = mid
        else:
            lo = mid
    return lo, hi


def study_patch(case, disc, nodes, Ua, Ub, D, weight, save) -> None:
    """Recompute the jump on the cells around ``nodes`` only, and write them to ``save``."""
    import warp as wp

    from rans_warp.types import vec6d

    pick = np.zeros(disc.mesh.n_nodes, dtype=bool)
    pick[nodes] = True
    cells = {ct: cn[pick[cn].any(axis=1)] for ct, cn in disc.mesh.cells.items()}
    cells = {ct: cn for ct, cn in cells.items() if len(cn)}
    ids = np.unique(np.concatenate([cn.ravel() for cn in cells.values()]))
    local = {ct: np.searchsorted(ids, cn) for ct, cn in cells.items()}
    wd = getattr(disc, "wall_distance", None)
    wd = None if wd is None else np.asarray(wd)[ids]
    here = np.searchsorted(ids, nodes)
    np.savez_compressed(save, coords=disc.mesh.coords[ids], wall_distance=np.nan if wd is None else wd, nodes=here,
                        U_before=Ua[ids], U_after=Ub[ids], jump=D[ids],
                        **{f"cells_{ct.name}": cn for ct, cn in local.items()})
    print(f"   cells around the first {len(nodes)} nodes written to {save}")
    mesh = UnstructuredMesh(disc.mesh.coords[ids], local)
    kw = {} if wd is None else {"wall_distance": wd}
    # the patch has no walls: leave out the rows that a wall condition replaces (only round-off in the run)
    free = np.abs(D[nodes]) > 1e-6 * np.abs(D[nodes]).max()
    print(f"   change over these nodes in the run: {np.linalg.norm(D[nodes]):.3e}")
    for device in dict.fromkeys(["cpu", str(wp.get_device(case.device))]):
        small = build_discretization(replace(case, boundaries={}, device=device), mesh, device, **kw)
        a, b = (wp.array(U[ids], dtype=vec6d, device=device) for U in (Ua, Ub))
        ca, cb = small.coefficients(a), small.coefficients(b)

        def change(U, coeffs):
            d = (small.residual(U, coeffs).numpy() - small.residual(a, ca).numpy()) * weight
            return np.linalg.norm(d[here] * free)

        parts = {"all": change(b, cb), "tau only": change(a, replace(ca, tau=cb.tau)), "state only": change(b, ca)}
        if ca.strong_source is not None:
            parts["source in the SUPG term only"] = change(a, replace(ca, strong_source=cb.strong_source))
        print(f"   recomputed on {device}: " + ", ".join(f"{k} {v:.3e}" for k, v in parts.items()))
    rows = []
    for ct, cn in local.items():
        ta, tb = ca.tau[ct].numpy(), cb.tau[ct].numpy()
        for e in range(len(cn)):
            size = max(np.abs(ta[e]).max(), 1e-300)
            rows.append((np.abs(tb[e] - ta[e]).max() / size, ct.name, cn[e], ta[e, 5, 5], tb[e, 5, 5]))
    print("| cell | centre | tau change (relative) | tau SA before | after | nu_t at its nodes, before | after |")
    print("|" + " --- |" * 7)
    for r, name, cn, ta, tb in sorted(rows, key=lambda r: -r[0])[:5]:
        x = mesh.coords[cn].mean(axis=0)
        before, after = (" ".join(f"{v:.5g}" for v in U[ids][cn, 5]) for U in (Ua, Ub))
        print(f"| {name} | {x[0]:.5g} {x[1]:.5g} {x[2]:.5g} | {r:.2e} | {ta:.4e} | {tb:.4e} | {before} | {after} |")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("case", type=Path)
    ap.add_argument("--restart", type=Path, required=True, help="restart file of a run of this case and mesh")
    ap.add_argument("--cfl", type=float, default=None, help="CFL number of the step (default: the saved one)")
    ap.add_argument("--repeats", type=int, default=10, help="evaluations of the repeatability test (default 10)")
    ap.add_argument("--nodes", type=int, default=12, help="nodes listed (default 12)")
    ap.add_argument("--bisections", type=int, default=20, help="halvings of the interval of the jump (default 20)")
    ap.add_argument("--save", type=Path, default=Path("residual_jump.npz"), help="file for the cells of the jump")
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
        ends = locate_jump([(w, D) for w, _, D in rows], lambda w: residual(U + w * dU) - R0, args.bisections,
                           max(diffs))
        if ends is None:
            print("\n3. No jump: the residual changes at an even rate along the update")
        else:
            (wa, Da), (wb, Db) = ends
            D = Db - Da
            print(f"\n3. Fastest change: {np.linalg.norm(D):.3e} between w = {wa:.8g} and {wb:.8g} "
                  f"(width {wb - wa:.1e})")
            worst_nodes(disc, U + wa * dU, D, args.nodes)
            first = np.argsort(np.linalg.norm(D, axis=1))[::-1][:min(args.nodes, 12)]
            study_patch(case, disc, first, U + wa * dU, U + wb * dU, D, weight, args.save)
    print("\n4. Nodes behind the residual itself")
    worst_nodes(disc, U, R0, args.nodes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
