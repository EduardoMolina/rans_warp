"""Strong scaling of the partitioned solver: one case on 1, 2, 4, ... GPUs.

Runs the same case on several partition counts, one partition per GPU, and
tabulates the force coefficients against the first run, the nonlinear steps
and Krylov vectors, and the speedup. The default case is the DPW-8 wing W1
(``cases/DPW8-W1/case.toml``, grid Level 1, 150k nodes); use ``--mesh`` for the
finer levels.

Each run is a separate process, so a failed run cannot disturb the next one.
The first step of every run is left out of the timings: it loads kernels and
captures graphs. Speedups are relative to the first partition count:

``speedup``
    ratio of the solver times. It includes the extra Krylov vectors that the
    additive-Schwarz preconditioner needs on more partitions.
``per vector``
    ratio of the solver times per Krylov vector: how well the devices are used.
    It mixes in the work done once per step (Jacobian, factorization), so it
    depends on the number of vectors per step; the two ``fit`` columns separate
    them (least squares over the steps without a rejected attempt).

The runs may take different nonlinear paths: compare the Krylov vectors before
reading ``speedup`` as parallel efficiency.

Forces are judged only between runs that converged or reduced the residual by
``--judge-drop`` (W1 ends its 150 steps above its tolerance); otherwise they are
listed only. ``--steps`` stops early, to time larger grids; ``--resume`` continues
finished runs from their restart files.

Usage::

    python scripts/gpu_scaling.py --steps 30             # W1 Level 1 on 1, 2, 4 GPUs, timing only
    python scripts/gpu_scaling.py                        # all its steps: forces and timing
    python scripts/gpu_scaling.py --mesh cases/DPW8-W1/L2.cgns --steps 30
    python scripts/gpu_scaling.py --partitions 4 --resume  # further steps of the 4-GPU run
    python scripts/gpu_scaling.py --schwarz-overlap 0    # block Jacobi over the partitions
    python scripts/gpu_scaling.py cases/onera_m6/turb_hexa.toml   # small, converges fully

The W1 grids are not in git: copy them next to the case file. The ONERA M6 grid
comes from ``scripts/download_onera_m6.py --turbulent``.

Results go to ``<out>/<case>/`` (``<case>_<grid>`` with ``--mesh``): ``scaling.json``, ``scaling.md`` (the table) and
one directory per run with its log and solution files.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASE = ROOT / "cases" / "DPW8-W1" / "case.toml"


# ----------------------------------------------------------------------------
# one run (child process)
# ----------------------------------------------------------------------------
def cost_split(vectors, seconds) -> tuple[float, float] | tuple[None, None]:
    """Least-squares split of the step times into seconds per step and per Krylov vector.

    ``(None, None)`` if the steps do not determine it (fewer than three, or all
    with the same number of vectors).
    """
    import numpy as np

    if len(vectors) < 3 or len(set(vectors)) < 2:
        return None, None
    M = np.column_stack([np.ones(len(vectors)), vectors])
    fixed, per_vector = np.linalg.lstsq(M, np.asarray(seconds, dtype=float), rcond=None)[0]
    return float(fixed), float(per_vector)


def summarize_steps(history) -> dict:
    """Steps, Krylov vectors (rejected attempts included) and times of a PTC history."""
    vectors = [sum(a.linear.iterations for a in h.attempts) if h.attempts else h.linear.iterations for h in history]
    # rejected attempts add residual evaluations: fit the clean steps only
    clean = [(n, h.seconds) for n, h in list(zip(vectors, history))[1:] if all(a.accepted for a in h.attempts)]
    fixed, per_vector = cost_split([n for n, _ in clean], [t for _, t in clean])
    return {
        "fixed_seconds_per_step": fixed,
        "seconds_per_vector": per_vector,
        "steps": len(history),
        "rejected_steps": sum(h.relaxation == 0.0 for h in history),
        "krylov": sum(vectors),
        "first_step_seconds": history[0].seconds if history else 0.0,
        "timed_steps": max(len(history) - 1, 0),
        "timed_krylov": sum(vectors[1:]),
        "timed_seconds": sum(h.seconds for h in history[1:]),
    }


def _halo_milliseconds(disc, repeat: int = 50) -> float:
    """Mean time of one halo exchange of a state vector."""
    import time

    import warp as wp

    v = disc.layout.zeros()
    devices = {str(d): d for d in disc.layout.devices}.values()

    def sync():
        for d in devices:
            wp.synchronize_device(d)

    v.exchange()  # allocates the buffers
    sync()
    t0 = time.perf_counter()
    for _ in range(repeat):
        v.exchange()
    sync()
    return 1e3 * (time.perf_counter() - t0) / repeat


def run_one(args) -> int:
    """Run the case on ``args.worker`` partitions and write ``run.json``."""
    from dataclasses import replace

    import warp as wp

    from rans_warp.config.case import RestartConfig, load_case
    from rans_warp.runtime import initialize
    from rans_warp.solver.driver import run_case

    initialize(quiet=True)
    p = args.worker
    names = args.devices.split(",") if args.devices else [d.alias for d in wp.get_cuda_devices()]
    if not args.devices and len(names) < p:
        print(f"error: {p} partitions need {p} GPUs, found {len(names)} (or name the devices with --devices)")
        return 2
    names = names[:p]
    out = args.out / f"p{p}"
    case = load_case(args.case)
    solver = case.solver
    if args.steps:
        solver = replace(solver, max_iterations=args.steps)
    if args.schwarz_overlap is not None:
        solver = replace(solver, schwarz_overlap=args.schwarz_overlap)
    case = replace(
        case, solver=solver, device=names[0], restart=None,
        mesh=replace(case.mesh, file=args.mesh) if args.mesh else case.mesh,
        output=replace(case.output, directory=out, force_interval=0, restart_interval=0),
        parallel=replace(case.parallel, partitions=p, devices=names, method=args.method or case.parallel.method))
    if args.resume:
        file = case.output.restart_file
        if not file.is_file():
            print(f"error: --resume needs the restart file of an earlier run, {file}")
            return 2
        case = replace(case, restart=RestartConfig(file))
    res = run_case(case)

    devs = [wp.get_device(n) for n in names]
    r = {
        "partitions": p,
        "devices": names,
        "device_names": [d.name for d in devs],
        "warp": wp.config.version,
        "first_step": res.solution.first_iteration,
        "nodes": res.mesh.n_nodes,
        "converged": bool(res.solution.converged),
        "residual_drop": res.solution.residual / res.solution.initial_residual,
        "total_seconds": res.seconds,
        "forces": res.forces.as_dict() if res.forces else None,
        **summarize_steps(res.solution.history),
    }
    if all(d.is_cuda for d in devs):
        r["memory_gb"] = max((d.total_memory - d.free_memory) / 1e9 for d in devs)
    if p > 1:
        parts = res.discretization.pmesh.parts
        r["owned_max"] = max(q.n_owned for q in parts)
        r["halo_max"] = max(q.n_halo for q in parts)
        r["cell_layers"] = res.discretization.pmesh.overlap
        r["halo_ms"] = _halo_milliseconds(res.discretization)
        if all(d.is_cuda for d in devs):
            r["peer_access"] = all(wp.is_peer_access_supported(a, b) for a in devs for b in devs if a != b)
    else:
        r["owned_max"], r["halo_max"] = res.mesh.n_nodes, 0
    (out / "run.json").write_text(json.dumps(r, indent=2))
    return 0


# ----------------------------------------------------------------------------
# table
# ----------------------------------------------------------------------------
def _per(r, key):
    return r["timed_seconds"] / r[key] if r[key] else float("nan")


def compare(runs: list[dict], force_tol: float, judge_drop: float = 0.0) -> list[dict]:
    """Add speedups and force differences relative to the first run.

    Parameters
    ----------
    runs : list of dict
        Contents of the ``run.json`` files, reference first.
    force_tol : float
        Largest force difference, relative to the reference's largest force
        coefficient, that counts as equal.
    judge_drop : float, optional
        Runs that did not converge are judged too if they reduced the residual
        at least to this fraction of the initial one.

    Returns
    -------
    list of dict
        Copies with ``speedup``, ``efficiency``, ``speedup_per_vector``,
        ``force_difference`` and ``forces_match`` (``None`` if one of
        the two runs is not converged enough).
    """
    def settled(r):
        return r["converged"] or r["residual_drop"] <= judge_drop

    ref = runs[0]
    out = []
    for r in runs:
        r = dict(r)
        r["speedup"] = ref["timed_seconds"] / r["timed_seconds"] if r["timed_seconds"] else float("nan")
        r["efficiency"] = r["speedup"] * ref["partitions"] / r["partitions"]
        r["speedup_per_vector"] = _per(ref, "timed_krylov") / _per(r, "timed_krylov") if r["timed_seconds"] else float("nan")
        r["force_difference"] = r["forces_match"] = None
        if ref["forces"] and r["forces"]:
            keys = [k for k in ("CL", "CD", "CM") if k in ref["forces"]]
            scale = max(abs(ref["forces"][k]) for k in keys) or 1.0
            r["force_difference"] = max(abs(r["forces"][k] - ref["forces"][k]) for k in keys) / scale
            if settled(ref) and settled(r):
                r["forces_match"] = r["force_difference"] <= force_tol
        out.append(r)
    return out


def table(rows: list[dict]) -> str:
    """Markdown tables of :func:`compare`'s rows."""
    def line(cells):
        return "| " + " | ".join(str(c) for c in cells) + " |"

    def num(x, fmt):
        return "—" if x is None else format(x, fmt)

    verdict = {None: "not converged", True: "yes", False: "NO"}
    a = [line(["partitions", "steps", "Krylov vectors", "residual drop", "CL", "CD", "CM", "max difference", "forces equal"]),
         line(["---"] * 9)]
    b = [line(["partitions", "solve [s]", "s/step", "ms/vector", "speedup", "efficiency", "speedup per vector",
               "fit: fixed s/step", "fit: s/vector", "nodes/GPU + halo", "halo exchange [ms]", "memory [GB]"]),
         line(["---"] * 12)]
    for k, r in enumerate(rows):
        f = r["forces"] or {}
        a.append(line([r["partitions"], r["steps"], r["krylov"], f"{r['residual_drop']:.1e}",
                       *(num(f.get(c), ".6f") for c in ("CL", "CD", "CM")),
                       "reference" if k == 0 else num(r["force_difference"], ".1e"),
                       "—" if k == 0 or not f else verdict[r["forces_match"]]]))
        b.append(line([r["partitions"], f"{r['timed_seconds']:.1f}", f"{_per(r, 'timed_steps'):.3f}",
                       f"{1e3 * _per(r, 'timed_krylov'):.2f}", f"{r['speedup']:.2f}", f"{r['efficiency']:.0%}",
                       f"{r['speedup_per_vector']:.2f}", num(r.get("fixed_seconds_per_step"), ".3f"),
                       num(r.get("seconds_per_vector"), ".4f"), f"{r['owned_max']} + {r['halo_max']}",
                       num(r.get("halo_ms"), ".3f"), num(r.get("memory_gb"), ".1f")]))
    return "\n".join(a) + "\n\n" + "\n".join(b) + "\n"


# ----------------------------------------------------------------------------
# driver
# ----------------------------------------------------------------------------
def _spawn(p: int, argv: list[str], out: Path, resume: bool = False) -> int:
    """Run one partition count in a child process; copy its output to a log file."""
    d = out / f"p{p}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "run.json").unlink(missing_ok=True)  # never report an earlier run
    cmd = [sys.executable, "-u", str(Path(__file__).resolve()), *argv, "--worker", str(p)]
    with open(d / "log.txt", "a" if resume else "w") as log, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                                           text=True, errors="replace") as proc:
        for text in proc.stdout:
            sys.stdout.write(text)
            sys.stdout.flush()
            log.write(text)
    return proc.returncode


def main(argv=None) -> int:
    """Command-line entry point; returns 0 if every run finished and no judged forces differ."""
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("case", nargs="?", type=Path, default=DEFAULT_CASE, help="case TOML file (default: DPW-8 W1)")
    ap.add_argument("--partitions", default="1,2,4", help="partition counts; the first one is the reference")
    ap.add_argument("--devices", help="comma-separated Warp devices (default: every GPU); "
                                      "N partitions use the first N, or share them if there are fewer")
    ap.add_argument("--mesh", type=lambda s: Path(s).resolve(), help="grid file to use instead of the case's")
    ap.add_argument("--steps", type=int, default=0, help="limit the nonlinear steps (default: those of the case)")
    ap.add_argument("--resume", action="store_true",
                    help="continue every run from its restart file, for the case's (or --steps) further steps; "
                         "the table covers the new steps, the history file all of them")
    ap.add_argument("--schwarz-overlap", type=int, help="overlap levels of the preconditioner (default: the case's)")
    ap.add_argument("--method", choices=("rcb", "metis"), help="node partitioner (default: the case's)")
    ap.add_argument("--force-tol", type=float, default=1e-4, help="relative force difference accepted as equal")
    ap.add_argument("--judge-drop", type=float, default=1e-4,
                    help="residual drop from which the forces of an unconverged run are judged")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "gpu_scaling")
    ap.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    name = args.case.resolve().parent.name if args.case.stem == "case" else args.case.stem
    args.out = (args.out / (f"{name}_{args.mesh.stem}" if args.mesh else name)).resolve()
    if args.worker:
        return run_one(args)

    try:
        counts = [int(s) for s in args.partitions.split(",")]
    except ValueError:
        counts = []
    if not counts or min(counts) < 1 or len(set(counts)) != len(counts):
        ap.error(f"--partitions needs distinct positive integers, got {args.partitions!r}")
    if not args.case.is_file():
        ap.error(f"case file not found: {args.case}")
    with open(args.case, "rb") as fh:
        grid = args.mesh or args.case.resolve().parent / tomllib.load(fh)["mesh"]["file"]
    if not grid.is_file():
        hint = "; run: python scripts/download_onera_m6.py --turbulent" if "ONERAM6_turb" in grid.name else ""
        ap.error(f"grid not found: {grid}{hint}")

    args.out.mkdir(parents=True, exist_ok=True)
    runs, failed, rows = [], [], []
    for p in counts:
        print(f"\n=== {p} partition{'s' if p > 1 else ''} ===", flush=True)
        code = _spawn(p, argv, args.out, args.resume)
        if code or not (args.out / f"p{p}" / "run.json").is_file():
            failed.append(p)
            print(f"run failed (exit code {code}), see {args.out / f'p{p}' / 'log.txt'}", flush=True)
            if p == counts[0]:
                break  # no reference
            continue
        runs.append(json.loads((args.out / f"p{p}" / "run.json").read_text()))
        rows = compare(runs, args.force_tol, args.judge_drop)
        # after every run: an interrupted study keeps what it has
        (args.out / "scaling.json").write_text(json.dumps({"case": str(args.case), "arguments": argv, "runs": rows}, indent=2))
        (args.out / "scaling.md").write_text(table(rows))
    if rows:
        r = rows[0]
        print(f"\n{args.case.name}: {r['nodes']} nodes, {r['device_names'][0]}, Warp {r['warp']}\n\n{table(rows)}")
        if any(q.get("peer_access") is False for q in rows):
            print("note: these GPUs have no direct peer access")
        print(f"written to {args.out}")
    if failed:
        print(f"failed partition counts: {failed}")
    return 1 if failed or any(q["forces_match"] is False for q in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
