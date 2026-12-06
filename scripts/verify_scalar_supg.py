"""Order-of-accuracy study of the scalar SUPG prototype (milestone M2).

Runs the manufactured-solution study of
:func:`rans_warp.verification.mms.scalar_convergence_study` on every cell type,
in the advection-dominated and the diffusion-dominated regime, and writes

* ``<out>/data/scalar_supg_mms.csv`` -- one row per (regime, mesh kind, mesh);
* ``<out>/figures/scalar_supg_mms_{light,dark}.png`` -- error vs mesh size.

Usage::

    python scripts/verify_scalar_supg.py                  # full study (several minutes on CPU)
    python scripts/verify_scalar_supg.py --ns 4 8 16      # quicker
    python scripts/verify_scalar_supg.py --plot-only      # redraw from the CSV
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

KINDS = ("tet", "hex", "prism", "pyramid", "mixed")
REGIMES = {"advective": 1e-3, "diffusive": 1.0}
VELOCITY = (1.0, 0.6, 0.3)
PERTURB = 0.15
FIELDS = ("regime", "diffusivity", "kind", "n", "n_nodes", "h", "error", "order", "iterations")

# Reference palette (dataviz skill), categorical slots 1-5 in their fixed order;
# chrome inks for each mode. Marker shapes give a second, colour-free encoding.
THEMES = {
    "light": {
        "series": ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"),
        "surface": "#ffffff", "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2",
    },
    "dark": {
        "series": ("#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"),
        "surface": "#191919", "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#303030", "axis": "#474747",
    },
}
MARKERS = ("o", "s", "^", "D", "v")
REGIME_TITLES = {"advective": "Advection-dominated, κ = 10⁻³", "diffusive": "Diffusion-dominated, κ = 1"}


def run_study(ns, kinds=KINDS, regimes=REGIMES, device=None, verbose=True) -> list[dict]:
    """Run the MMS study and return one row (dict) per solve."""
    from rans_warp.discretization.scalar_supg import AdvectionDiffusion
    from rans_warp.mesh.generators import box_mesh
    from rans_warp.runtime import initialize
    from rans_warp.verification.mms import scalar_convergence_study

    initialize()
    rows = []
    for regime, kappa in regimes.items():
        problem = AdvectionDiffusion(velocity=VELOCITY, diffusivity=kappa)
        for kind in kinds:
            t0 = time.perf_counter()
            r = scalar_convergence_study(kind, ns, problem=problem, perturb=PERTURB, device=device)
            seconds = time.perf_counter() - t0
            orders = [float("nan"), *r.orders]
            for k, n in enumerate(r.n):
                rows.append({
                    "regime": regime, "diffusivity": kappa, "kind": kind, "n": n,
                    "n_nodes": box_mesh(kind, n).n_nodes, "h": r.h[k], "error": r.errors[k],
                    "order": orders[k], "iterations": r.iterations[k],
                })
            if verbose:
                print(f"{regime:9s} {kind:8s} errors={['%.3e' % e for e in r.errors]} "
                      f"orders={np.round(r.orders, 3).tolist()} ({seconds:.1f} s)", flush=True)
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    """Write the study rows to a CSV file (numbers with 4 significant digits)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({
                **r,
                "diffusivity": f"{r['diffusivity']:g}", "h": f"{r['h']:.4g}", "error": f"{r['error']:.4e}",
                "order": "" if np.isnan(r["order"]) else f"{r['order']:.3f}",
            })


def read_csv(path: Path) -> list[dict]:
    """Read rows written by :func:`write_csv`."""
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ("diffusivity", "h", "error"):
            r[k] = float(r[k])
        r["order"] = float(r["order"]) if r["order"] else float("nan")
        for k in ("n", "n_nodes", "iterations"):
            r[k] = int(r[k])
    return rows


def plot(rows: list[dict], path: Path, mode: str = "light", titles: dict | None = None, group: str = "regime",
         ylabel: str = "discrete L₂ error", sharey: bool = True) -> None:
    """Log-log error vs mesh size, one panel per group (``titles`` order), one line per cell type.

    ``sharey=False`` gives each panel its own error range (groups of very different magnitude).
    """
    titles = titles or REGIME_TITLES
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

    th = THEMES[mode]
    regimes = [g for g in titles if any(r[group] == g for r in rows)]
    kinds = [k for k in KINDS if any(r["kind"] == k for r in rows)]
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11})
    fig, axes = plt.subplots(1, len(regimes), figsize=(4.4 * len(regimes), 4.2), sharey=sharey, squeeze=False)
    fig.patch.set_facecolor(th["surface"])
    e_floor = 0.45 * 0.35 * min(r["error"] for r in rows if r[group] in regimes)  # shared y axis
    for ax, regime in zip(axes[0], regimes, strict=True):
        ax.set_facecolor(th["surface"])
        sel = [r for r in rows if r[group] == regime]
        for i, kind in enumerate(kinds):
            pts = sorted((r["h"], r["error"]) for r in sel if r["kind"] == kind)
            if not pts:  # not every panel has every cell type
                continue
            h, e = np.array(pts).T
            ax.loglog(h, e, color=th["series"][i], lw=1.5, marker=MARKERS[i], ms=6.5,
                      markeredgecolor=th["surface"], markeredgewidth=1.0, label=kind, zorder=3)
        # slope-2 reference triangle below the data, at the fine end
        h_all = np.array([r["h"] for r in sel])
        e_all = np.array([r["error"] for r in sel])
        h1 = h_all.min() * 1.15
        h0 = h1 * 2.0
        e1 = e_all.min() * 0.45
        e0 = e1 * (h0 / h1) ** 2
        ax.plot([h1, h0, h0, h1], [e1, e1, e0, e1], color=th["ink2"], lw=1.0, zorder=2)
        ax.text(h0 * 1.06, np.sqrt(e0 * e1), "2", color=th["ink2"], va="center", ha="left")
        ax.text(np.sqrt(h0 * h1), e1 * 0.82, "1", color=th["ink2"], va="top", ha="center")
        ax.set_ylim(bottom=e_floor if sharey else 0.45 * 0.35 * e_all.min())
        ax.xaxis.set_major_locator(FixedLocator([0.02, 0.03, 0.05, 0.1, 0.2, 0.3]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(h_all.min() / 1.25, h_all.max() * 1.25)
        ax.set_title(titles[regime], color=th["ink"], loc="left")
        ax.set_xlabel("mesh size h", color=th["ink2"])
        ax.grid(True, which="major", color=th["grid"], lw=0.6)
        ax.tick_params(colors=th["ink2"], which="both")
        for side, sp in ax.spines.items():
            sp.set_visible(side in ("left", "bottom"))
            sp.set_color(th["axis"])
    axes[0, 0].set_ylabel(ylabel, color=th["ink2"])
    leg = fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=len(kinds),
                     frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=2.2)
    for t in leg.get_texts():
        t.set_color(th["ink"])
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=th["surface"])
    plt.close(fig)


def main(argv=None) -> int:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ns", type=int, nargs="+", default=[4, 8, 16, 32], help="divisions per direction")
    p.add_argument("--kinds", nargs="+", default=list(KINDS), choices=KINDS)
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "docs" / "verification")
    p.add_argument("--plot-only", action="store_true", help="redraw the figures from the existing CSV")
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)

    csv_path = args.out / "data" / "scalar_supg_mms.csv"
    if args.plot_only:
        rows = read_csv(csv_path)
    else:
        rows = run_study(args.ns, args.kinds, device=args.device)
        write_csv(rows, csv_path)
    for mode in THEMES:
        plot(rows, args.out / "figures" / f"scalar_supg_mms_{mode}.png", mode)
    print(f"wrote {csv_path} and figures in {args.out / 'figures'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
