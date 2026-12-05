"""Order-of-accuracy study of the Euler discretization (milestone M3).

Runs :func:`rans_warp.verification.euler_mms.euler_convergence_study` on every
cell type, without and with YZbeta shock capturing, and writes

* ``<out>/data/euler_mms.csv`` -- one row per (variant, mesh kind, mesh);
* ``<out>/figures/euler_mms_{light,dark}.png`` -- error vs mesh size.

Usage::

    python scripts/verify_euler_mms.py                  # full study (a few minutes on CPU)
    python scripts/verify_euler_mms.py --ns 4 8         # quicker
    python scripts/verify_euler_mms.py --plot-only      # redraw from the CSV
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_scalar_supg import KINDS, THEMES, plot  # noqa: E402  (shared figure style)

VARIANTS = {"supg": False, "supg_sc": True}
TITLES = {"supg": "SUPG", "supg_sc": "SUPG + YZβ shock capturing"}
FIELDS = ("variant", "kind", "n", "n_nodes", "h", "error", "order", "steps")


def run_study(ns, kinds=KINDS, device=None, verbose=True) -> list[dict]:
    """Run the MMS study and return one row (dict) per solve."""
    from rans_warp.mesh.generators import box_mesh
    from rans_warp.runtime import initialize
    from rans_warp.verification.euler_mms import euler_convergence_study

    initialize()
    rows = []
    for variant, sc in VARIANTS.items():
        for kind in kinds:
            t0 = time.perf_counter()
            r = euler_convergence_study(kind, ns, shock_capturing=sc, device=device)
            seconds = time.perf_counter() - t0
            orders = [float("nan"), *r.orders]
            for k, n in enumerate(r.n):
                rows.append({
                    "variant": variant, "kind": kind, "n": n, "n_nodes": box_mesh(kind, n).n_nodes,
                    "h": r.h[k], "error": r.errors[k], "order": orders[k], "steps": r.iterations[k],
                })
            if verbose:
                print(f"{variant:8s} {kind:8s} errors={['%.3e' % e for e in r.errors]} "
                      f"orders={np.round(r.orders, 3).tolist()} ({seconds:.1f} s)", flush=True)
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    """Write the study rows to a CSV file (numbers with 4 significant digits)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({**r, "h": f"{r['h']:.4g}", "error": f"{r['error']:.4e}",
                        "order": "" if np.isnan(r["order"]) else f"{r['order']:.3f}"})


def read_csv(path: Path) -> list[dict]:
    """Read rows written by :func:`write_csv`."""
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["h"], r["error"] = float(r["h"]), float(r["error"])
        r["order"] = float(r["order"]) if r["order"] else float("nan")
        for k in ("n", "n_nodes", "steps"):
            r[k] = int(r[k])
    return rows


def main(argv=None) -> int:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ns", type=int, nargs="+", default=[4, 8, 16], help="divisions per direction")
    p.add_argument("--kinds", nargs="+", default=list(KINDS), choices=KINDS)
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "docs" / "verification")
    p.add_argument("--plot-only", action="store_true", help="redraw the figures from the existing CSV")
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)

    csv_path = args.out / "data" / "euler_mms.csv"
    if args.plot_only:
        rows = read_csv(csv_path)
    else:
        rows = run_study(args.ns, args.kinds, device=args.device)
        write_csv(rows, csv_path)
    for mode in THEMES:
        plot(rows, args.out / "figures" / f"euler_mms_{mode}.png", mode, titles=TITLES, group="variant",
             ylabel="discrete L₂ error (ρ, ρu, ρE)")
    print(f"wrote {csv_path} and figures in {args.out / 'figures'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
