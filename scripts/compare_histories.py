"""Compare convergence histories: steps and time to reach given residual drops, and rejected steps.

Reads the ``*_history.csv`` files written by ``rans-warp run`` or
``scripts/gpu_scaling.py``; nothing is run. A setting that makes steps cheaper
only helps if the residual also gets there sooner. The first step is not
timed (it loads kernels and captures graphs).

Usage::

    python scripts/compare_histories.py results/gpu_scaling/*/p4      # files or directories
    python scripts/compare_histories.py --failures results/gpu_scaling/case_hybrid/p4

``--failures`` adds, per run, the failed attempts against the CFL number: how many
Krylov vectors they used and the relative linear residual they ended with.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path

DROPS = (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8, 1e-10)
_REASON = re.compile(r"(jfnk|assembled): ([a-z ]+) \(lin ([^/]+)/(\d+)")


def find_histories(paths) -> list[Path]:
    """The history files named by the arguments (directories are searched, not recursively)."""
    files = []
    for p in map(Path, paths):
        files += sorted(p.glob("*_history.csv")) if p.is_dir() else [p]
    return files


def analyze(path: Path) -> dict:
    """Steps and seconds to each residual drop, the best drop and the rejections of one history."""
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    r0 = float(rows[0]["residual"])
    steps = [r for r in rows if r["seconds"]]
    reached, t, best, best_step = {}, 0.0, 1.0, 0
    reasons, rejected, by_cfl = Counter(), 0, {}
    used = lost = 0
    for k, r in enumerate(steps):
        t += float(r["seconds"]) if k else 0.0
        drop = float(r["residual"]) / r0
        for d in DROPS:
            if drop <= d and d not in reached:
                reached[d] = (int(r["iteration"]), t)
        if drop < best:
            best, best_step = drop, int(r["iteration"])
        rejected += float(r["relaxation"]) == 0.0
        failed = _REASON.findall(r["rejections"])
        reasons.update(f"{op} {why}" for op, why, _, _ in failed)
        c = by_cfl.setdefault(f"{float(r['cfl']):.3g}", {"steps": 0, "rejected": 0, "failed": Counter(), "vectors": 0,
                                                         "linear": []})
        c["steps"] += 1
        c["rejected"] += float(r["relaxation"]) == 0.0
        c["failed"].update(f"{op} {why}" for op, why, _, _ in failed)
        n = sum(int(k) for *_, k in failed)
        c["vectors"] += n
        c["linear"] += [float(rel) for _, why, rel, _ in failed if why == "linear"]
        lost += n
        # linear_iterations is that of the last attempt, which is among the failed ones of a rejected step
        used += n if float(r["relaxation"]) == 0.0 else n + int(r["linear_iterations"])
    return {"steps": len(steps), "seconds": t, "reached": reached, "best": best, "best_step": best_step,
            "rejected": rejected, "reasons": reasons, "vectors": used, "lost_vectors": lost, "by_cfl": by_cfl, "last_cfl": float(steps[-1]["cfl"]) if steps else 0.0}


def report(names, data) -> str:
    """Text report of several analyzed histories."""
    drops = [d for d in DROPS if any(d in a["reached"] for a in data)]
    out = ["step / seconds to reach a residual drop:", ""]
    out += ["| run | " + " | ".join(f"{d:.0e}" for d in drops) + " |", "|" + " --- |" * (len(drops) + 1)]
    for n, a in zip(names, data):
        cells = [f"{a['reached'][d][0]} / {a['reached'][d][1]:.0f}" if d in a["reached"] else "—" for d in drops]
        out.append(f"| {n} | " + " | ".join(cells) + " |")
    out += ["", "| run | steps | seconds | best drop (step) | rejected steps | failed attempts | "
            "vectors (in failed attempts) | last CFL |", "|" + " --- |" * 8]
    for n, a in zip(names, data):
        why = ", ".join(f"{k} {v}" for k, v in a["reasons"].most_common()) or "none"
        out.append(f"| {n} | {a['steps']} | {a['seconds']:.0f} | {a['best']:.1e} ({a['best_step']}) | {a['rejected']} | "
                   f"{why} | {a['vectors']} ({a['lost_vectors']}) | {a['last_cfl']:.3g} |")
    return "\n".join(out)


def failure_table(name, a) -> str:
    """Failed attempts of one run against the CFL number."""
    out = [f"{name}: failed attempts by CFL number", "",
           "| CFL | steps | rejected | failed attempts | their vectors | relative linear residual |", "|" + " --- |" * 6]
    for cfl, c in sorted(a["by_cfl"].items(), key=lambda kv: float(kv[0])):
        if c["failed"]:
            lin = f"{min(c['linear']):.2g} to {max(c['linear']):.2g}" if c["linear"] else "—"
            why = ", ".join(f"{k} {v}" for k, v in c["failed"].most_common())
            out.append(f"| {cfl} | {c['steps']} | {c['rejected']} | {why} | {c['vectors']} | {lin} |")
    return "\n".join(out if len(out) > 4 else [f"{name}: no failed attempts"])


def main(argv=None) -> int:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("paths", nargs="+", help="history CSV files, or directories holding them")
    ap.add_argument("--failures", action="store_true", help="also list the failed attempts by CFL number")
    args = ap.parse_args(argv)
    files = find_histories(args.paths)
    missing = [str(f) for f in files if not f.is_file()]
    if missing or not files:
        ap.error("no history found: " + ", ".join(missing or args.paths))
    # results/gpu_scaling/<case>/p4/x_history.csv -> <case>/p4
    names = ["/".join(f.resolve().parts[-3:-1]) for f in files]
    if len(set(names)) < len(names):
        names = [f"{n}/{f.stem.removesuffix('_history')}" for n, f in zip(names, files)]
    data = [analyze(f) for f in files]
    print(report(names, data))
    if args.failures:
        for n, a in zip(names, data):
            print("\n" + failure_table(n, a))
    return 0


if __name__ == "__main__":
    sys.exit(main())
