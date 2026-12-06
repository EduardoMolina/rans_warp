"""Verification and validation of the laminar Navier-Stokes discretization (milestone M5).

Writes to ``<out>/data`` and ``<out>/figures``:

* ``ns_mms.csv`` and ``ns_mms_{light,dark}.png`` -- manufactured solution on
  every cell type at Re = 100 (with and without the reconstructed viscous
  strong residual) and at Re = 10;
* ``couette.csv`` and ``couette_{light,dark}.png`` -- compressible Couette flow
  between isothermal walls, the upper one moving;
* ``flat_plate_cf.csv``, ``flat_plate_profile.csv`` and
  ``flat_plate_{light,dark}.png`` -- laminar flat plate against Blasius.

Usage::

    python scripts/verify_navier_stokes.py                 # everything (about 20 min on CPU)
    python scripts/verify_navier_stokes.py --only couette  # one study: mms, couette or plate
    python scripts/verify_navier_stokes.py --plot-only     # redraw from the CSV files
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_scalar_supg import KINDS, MARKERS, THEMES, plot  # noqa: E402  (shared figure style)

MMS_VARIANTS = {"re100": (100.0, True), "re100_no_recon": (100.0, False), "re10": (10.0, True)}
MMS_TITLES = {"re100": "Re = 100", "re100_no_recon": "Re = 100, no viscous strong residual",
              "re10": "Re = 10"}
MMS_FIELDS = ("variant", "kind", "n", "n_nodes", "h", "error", "order", "steps")
COUETTE_CASES = {"hex": 1, "tet": 1, "prism": 2, "pyramid": 1}  # wall-normal axis (prisms: boundary-layer layout)
COUETTE_TITLES = {"couette": "Compressible Couette flow",
                  "couette_prism_across": "Prisms, triangles across the channel"}
COUETTE_FIELDS = ("variant", "kind", "normal_axis", "n", "h", "error", "order", "steps")


def _write(path: Path, fields, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4e}" if isinstance(v, float) and not np.isnan(v) else ("" if isinstance(v, float)
                            else v)) for k, v in r.items()})


def _read(path: Path) -> list[dict]:
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = int(v)
            except ValueError:
                try:
                    r[k] = float(v) if v != "" else float("nan")
                except ValueError:
                    pass
    return rows


def mms_study(ns, device=None) -> list[dict]:
    """Manufactured-solution study, one row per solve."""
    from rans_warp.discretization import navier_stokes as nsm
    from rans_warp.mesh.generators import box_mesh
    from rans_warp.physics.viscous import ViscousGas
    from rans_warp.verification.ns_mms import NavierStokesManufacturedSolution, ns_convergence_study

    rows = []
    for variant, (re, recon) in MMS_VARIANTS.items():
        orig = nsm.NavierStokesDiscretization.__init__

        def init(self, *a, _orig=orig, _recon=recon, **k):
            k.setdefault("viscous_strong_residual", _recon)
            _orig(self, *a, **k)

        nsm.NavierStokesDiscretization.__init__ = init
        try:
            for kind in KINDS:
                t0 = time.perf_counter()
                r = ns_convergence_study(kind, ns, NavierStokesManufacturedSolution(gas=ViscousGas(reynolds=re)),
                                         device=device)
                orders = [float("nan"), *r.orders]
                for k, n in enumerate(r.n):
                    rows.append({"variant": variant, "kind": kind, "n": n, "n_nodes": box_mesh(kind, n).n_nodes,
                                 "h": r.h[k], "error": r.errors[k], "order": orders[k], "steps": r.iterations[k]})
                print(f"mms {variant:15s} {kind:8s} orders={np.round(r.orders, 2).tolist()} "
                      f"({time.perf_counter() - t0:.0f} s)", flush=True)
        finally:
            nsm.NavierStokesDiscretization.__init__ = orig
    return rows


def couette_study(ns, device=None) -> list[dict]:
    """Couette-flow study, one row per solve (plus prisms with their triangles across the channel)."""
    from rans_warp.verification.ns_mms import couette_convergence_study

    rows = []
    cases = [("couette", k, a) for k, a in COUETTE_CASES.items()] + [("couette_prism_across", "prism", 1)]
    for variant, kind, axis in cases:
        r = couette_convergence_study(kind, ns, normal_axis=axis, device=device)
        orders = [float("nan"), *r.orders]
        for k, n in enumerate(r.n):
            rows.append({"variant": variant, "kind": kind, "normal_axis": axis, "n": n, "h": r.h[k],
                         "error": r.errors[k], "order": orders[k], "steps": r.iterations[k]})
        print(f"couette {variant:22s} {kind:8s} orders={np.round(r.orders, 2).tolist()}", flush=True)
    return rows


def plate_study(device=None):
    """Laminar flat plate at Re_L = 1e4, Mach 0.2."""
    from rans_warp.verification.blasius import blasius_cf, blasius_profile, flat_plate_case

    t0 = time.perf_counter()
    r = flat_plate_case("hex", (16, 32, 32), reynolds=1.0e4, mach=0.2, device=device)
    print(f"flat plate: converged={r.converged} steps={r.steps} nodes={r.n_nodes} "
          f"({time.perf_counter() - t0:.0f} s)", flush=True)
    sel = r.x > 0.0
    cf_rows = [{"x": float(x), "re_x": float(rx), "cf": float(c), "cf_blasius": float(blasius_cf(rx))}
               for x, rx, c in zip(r.x[sel], r.re_x[sel], r.cf[sel], strict=True)]
    prof_rows = [{"x": r.x_profile, "eta": float(e), "u": float(u), "u_blasius": float(blasius_profile(e))}
                 for e, u in zip(r.eta, r.u, strict=True)]
    return cf_rows, prof_rows


def plot_plate(cf_rows, prof_rows, path: Path, mode: str) -> None:
    """Skin friction and velocity profile against Blasius."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    th = THEMES[mode]
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.9))
    fig.patch.set_facecolor(th["surface"])
    rx = np.array([r["re_x"] for r in cf_rows])
    cf = np.array([r["cf"] for r in cf_rows])
    eta = np.array([r["eta"] for r in prof_rows])
    u = np.array([r["u"] for r in prof_rows])
    e_ref = np.linspace(0.0, max(8.0, eta.max()), 200)
    from rans_warp.verification.blasius import BLASIUS_FPP0, blasius_profile

    panels = (
        (axes[0], rx, cf * np.sqrt(rx), np.array([rx.min(), rx.max()]), np.full(2, 2 * BLASIUS_FPP0),
         "Reₓ", "C_f √Reₓ", "Skin friction"),
        (axes[1], u, eta, blasius_profile(e_ref), e_ref, "u / U∞", "η = y √(U∞ / νx)",
         f"Velocity profile, x = {prof_rows[0]['x']:.2f}"),
    )
    for ax, xd, yd, xr, yr, xl, yl, title in panels:
        ax.set_facecolor(th["surface"])
        ax.plot(xr, yr, color=th["ink2"], lw=1.2, ls="--", label="Blasius", zorder=2)
        ax.plot(xd, yd, color=th["series"][0], lw=0, marker=MARKERS[0], ms=5, markeredgecolor=th["surface"],
                label="rans_warp", zorder=3)
        ax.set_xlabel(xl, color=th["ink2"])
        ax.set_ylabel(yl, color=th["ink2"])
        ax.set_title(title, color=th["ink"], loc="left")
        ax.grid(color=th["grid"], lw=0.8)
        ax.tick_params(colors=th["ink2"])
        for sp in ax.spines.values():
            sp.set_color(th["axis"])
        ax.legend(frameon=False, labelcolor=th["ink"])
    axes[0].set_xscale("log")
    axes[0].set_ylim(0.55, 0.75)
    axes[1].set_ylim(0.0, 8.0)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=th["surface"])
    plt.close(fig)


def main(argv=None) -> int:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ns", type=int, nargs="+", default=[4, 8, 16], help="mesh divisions")
    p.add_argument("--only", choices=("mms", "couette", "plate"), default=None)
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "docs" / "verification")
    p.add_argument("--plot-only", action="store_true")
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)
    data, figs = args.out / "data", args.out / "figures"
    if not args.plot_only:
        from rans_warp.runtime import initialize

        initialize(quiet=True)
    studies = [args.only] if args.only else ["mms", "couette", "plate"]
    if "mms" in studies:
        rows = _read(data / "ns_mms.csv") if args.plot_only else mms_study(args.ns, args.device)
        if not args.plot_only:
            _write(data / "ns_mms.csv", MMS_FIELDS, rows)
        for mode in THEMES:
            plot(rows, figs / f"ns_mms_{mode}.png", mode, titles=MMS_TITLES, group="variant",
                 ylabel="discrete L₂ error (ρ, ρu, ρE)")
    if "couette" in studies:
        rows = _read(data / "couette.csv") if args.plot_only else couette_study(args.ns, args.device)
        if not args.plot_only:
            _write(data / "couette.csv", COUETTE_FIELDS, rows)
        for mode in THEMES:
            plot(rows, figs / f"couette_{mode}.png", mode, titles=COUETTE_TITLES,
                 group="variant", ylabel="discrete L₂ error (ρ, ρu, ρE)")
    if "plate" in studies:
        if args.plot_only:
            cf_rows, prof_rows = _read(data / "flat_plate_cf.csv"), _read(data / "flat_plate_profile.csv")
        else:
            cf_rows, prof_rows = plate_study(args.device)
            _write(data / "flat_plate_cf.csv", ("x", "re_x", "cf", "cf_blasius"), cf_rows)
            _write(data / "flat_plate_profile.csv", ("x", "eta", "u", "u_blasius"), prof_rows)
        for mode in THEMES:
            plot_plate(cf_rows, prof_rows, figs / f"flat_plate_{mode}.png", mode)
    print(f"wrote data to {data} and figures to {figs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
