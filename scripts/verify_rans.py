"""Verification and validation of the SA-neg RANS discretization (milestone M6).

Writes to ``<out>/data`` and ``<out>/figures``:

* ``rans_mms.csv`` and ``rans_mms_{light,dark}.png`` -- manufactured solution
  on every cell type, with a positive :math:`\\tilde\\nu` field (with and
  without the reconstructed viscous strong residual, and with pressure-primitive
  unknowns), with a field that changes sign (negative SA branch), and both
  fields with the RC and QCR2000 corrections (SA-neg-RC-QCR2000);
* ``turbulent_plate_cf.csv`` and ``turbulent_plate_{light,dark}.png`` -- the
  TMR zero-pressure-gradient flat plate against the TMR SA value and a
  turbulent skin-friction correlation.

Usage::

    python scripts/verify_rans.py                 # everything (about 1 h on CPU)
    python scripts/verify_rans.py --only mms      # one study: mms or plate
    python scripts/verify_rans.py --only mms --variants rc_qcr sign_change_rc_qcr
                                                  # some MMS variants, merged into the existing table
    python scripts/verify_rans.py --plot-only     # redraw from the CSV files
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_navier_stokes import _read, _write  # noqa: E402
from verify_scalar_supg import KINDS, MARKERS, THEMES, plot  # noqa: E402  (shared figure style)

MMS_TITLES = {"positive": "ν̃ > 0", "positive_no_recon": "ν̃ > 0, no viscous strong residual",
              "positive_primitive": "ν̃ > 0, primitive unknowns (p, u, T, ν̃)",
              "sign_change": "ν̃ changes sign (SA-neg branch)",
              "rc_qcr": "ν̃ > 0, SA-neg-RC-QCR2000", "sign_change_rc_qcr": "ν̃ changes sign, SA-neg-RC-QCR2000"}
MMS_FIELDS = ("variant", "kind", "n", "n_nodes", "h", "error", "order", "steps")
PLATE_FIELDS = ("x", "re_x", "cf", "cf_correlation")


def _variants():
    from rans_warp.physics.sa_neg import SAModel
    from rans_warp.physics.viscous import ViscousGas
    from rans_warp.verification.rans_mms import RANSManufacturedSolution

    gas = ViscousGas(reynolds=100.0)
    sign_field = {"nut_mean": 0.5, "nut_amplitude": 2.0, "nut_frequency": 2.0}
    rc_qcr = SAModel(rc=True, qcr2000=True)
    positive = RANSManufacturedSolution(gas=gas)
    sign = RANSManufacturedSolution(gas=gas, **sign_field)
    return {"positive": (positive, True, "conservative"), "positive_no_recon": (positive, False, "conservative"),
            "positive_primitive": (positive, True, "primitive"), "sign_change": (sign, True, "conservative"),
            "rc_qcr": (RANSManufacturedSolution(gas=gas, turbulence=rc_qcr), True, "conservative"),
            "sign_change_rc_qcr": (RANSManufacturedSolution(gas=gas, turbulence=rc_qcr, **sign_field), True,
                                   "conservative")}


def mms_study(ns, device=None, variants=None) -> list[dict]:
    """Manufactured-solution study, one row per solve (``variants``: names to run, default all)."""
    from rans_warp.mesh.generators import box_mesh
    from rans_warp.verification.rans_mms import rans_convergence_study

    rows = []
    for variant, (ms, recon, variables) in _variants().items():
        if variants and variant not in variants:
            continue
        for kind in KINDS:
            t0 = time.perf_counter()
            r = rans_convergence_study(kind, ns, ms, viscous_strong_residual=recon, device=device, variables=variables)
            orders = [float("nan"), *r.orders]
            for k, n in enumerate(r.n):
                rows.append({"variant": variant, "kind": kind, "n": n, "n_nodes": box_mesh(kind, n).n_nodes,
                             "h": r.h[k], "error": r.errors[k], "order": orders[k], "steps": r.iterations[k]})
            print(f"mms {variant:18s} {kind:8s} orders={np.round(r.orders, 2).tolist()} "
                  f"({time.perf_counter() - t0:.0f} s)", flush=True)
    return rows


def plate_study(device=None) -> tuple[list[dict], dict]:
    """TMR turbulent flat plate (Mach 0.2, Re 5e6 per unit length)."""
    from rans_warp.verification.turbulent_plate import cf_correlation, turbulent_plate_case

    t0 = time.perf_counter()
    r = turbulent_plate_case(device=device)
    info = {"converged": r.converged, "steps": r.steps, "nodes": r.nodes, "cf_097": r.cf_097, "y_plus": r.y_plus,
            "cd": r.cd, "seconds": time.perf_counter() - t0,
            "residual_drop": r.solution.residual / r.solution.initial_residual}
    print("turbulent plate: " + " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                                         for k, v in info.items()), flush=True)
    sel = r.x > 0.0
    rows = [{"x": float(x), "re_x": float(x * 5.0e6), "cf": float(c), "cf_correlation": float(cf_correlation(x * 5e6))}
            for x, c in zip(r.x[sel], r.cf[sel], strict=True)]
    return rows, info


def plot_plate(rows, path: Path, mode: str) -> None:
    """Skin friction along the plate against the correlation and the TMR value at x = 0.97."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from rans_warp.verification.turbulent_plate import TMR_SA_CF_097

    th = THEMES[mode]
    fig, ax = plt.subplots(figsize=(5.6, 3.9))
    fig.patch.set_facecolor(th["surface"])
    ax.set_facecolor(th["surface"])
    x = np.array([r["x"] for r in rows])
    cf = np.array([r["cf"] for r in rows])
    ref = np.array([r["cf_correlation"] for r in rows])
    ax.plot(x, ref * 1e3, color=th["ink2"], lw=1.2, ls="--", label="0.455 / ln²(0.06 Reₓ)", zorder=2)
    ax.plot(x, cf * 1e3, color=th["series"][0], lw=0, marker=MARKERS[0], ms=4, markeredgecolor=th["surface"],
            label="rans_warp (SA-neg)", zorder=3)
    ax.plot([0.97], [TMR_SA_CF_097 * 1e3], color=th["series"][1], lw=0, marker=MARKERS[1], ms=8,
            markeredgecolor=th["surface"], label="TMR SA, x = 0.97", zorder=4)
    ax.set_xlabel("x", color=th["ink2"])
    ax.set_ylabel("C_f × 10³", color=th["ink2"])
    ax.set_title("Turbulent flat plate, M 0.2, Re 5×10⁶", color=th["ink"], loc="left")
    ax.set_ylim(0.0, 6.0)
    ax.grid(color=th["grid"], lw=0.8)
    ax.tick_params(colors=th["ink2"])
    for sp in ax.spines.values():
        sp.set_color(th["axis"])
    ax.legend(frameon=False, labelcolor=th["ink"])
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=th["surface"])
    plt.close(fig)


def main(argv=None) -> int:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ns", type=int, nargs="+", default=[4, 8, 16], help="mesh divisions")
    p.add_argument("--only", choices=("mms", "plate"), default=None)
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "docs" / "verification")
    p.add_argument("--plot-only", action="store_true")
    p.add_argument("--device", default=None)
    p.add_argument("--variants", nargs="+", default=None, choices=list(MMS_TITLES),
                   help="MMS variants to run; the other rows of the existing table are kept")
    args = p.parse_args(argv)
    data, figs = args.out / "data", args.out / "figures"
    if not args.plot_only:
        from rans_warp.runtime import initialize

        initialize(quiet=True)
    studies = [args.only] if args.only else ["mms", "plate"]
    if "mms" in studies:
        if args.plot_only:
            rows = _read(data / "rans_mms.csv")
        else:
            rows = mms_study(args.ns, args.device, args.variants)
            if args.variants:  # keep the other variants, in table order
                rows = [r for r in _read(data / "rans_mms.csv") if r["variant"] not in args.variants] + rows
                rows.sort(key=lambda r: list(MMS_TITLES).index(r["variant"]))
            _write(data / "rans_mms.csv", MMS_FIELDS, rows)
        for mode in THEMES:
            plot(rows, figs / f"rans_mms_{mode}.png", mode, titles=MMS_TITLES, group="variant",
                 ylabel="discrete L₂ error (all six variables)", sharey=False)
    if "plate" in studies:
        if args.plot_only:
            rows = _read(data / "turbulent_plate_cf.csv")
        else:
            rows, _ = plate_study(args.device)
            _write(data / "turbulent_plate_cf.csv", PLATE_FIELDS, rows)
        for mode in THEMES:
            plot_plate(rows, figs / f"turbulent_plate_{mode}.png", mode)
    print(f"wrote data to {data} and figures to {figs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
