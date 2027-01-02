"""Verification and validation of the SA-neg RANS discretization (milestone M6).

Writes to ``<out>/data`` and ``<out>/figures``:

* ``rans_mms.csv`` and ``rans_mms_{light,dark}.png`` -- manufactured solution
  on every cell type, with a positive :math:`\\tilde\\nu` field (with and
  without the reconstructed viscous strong residual, and with pressure-primitive
  unknowns), with a field that changes sign (negative SA branch), and both
  fields with the RC and QCR2000 corrections (SA-neg-RC-QCR2000);
* ``turbulent_plate_cf.csv`` and ``turbulent_plate_{light,dark}.png`` -- the
  TMR zero-pressure-gradient flat plate against the TMR SA value and a
  turbulent skin-friction correlation;
* ``wall_function_plate.csv``, ``wall_function_plate_cf.csv`` and ``wall_function_plate_{light,dark}.png`` -- the
  same plate on grids whose first nodes lie at :math:`y^+` from 1 to 300, with the wall function and with a no-slip wall.

Usage::

    python scripts/verify_rans.py                 # everything (more than 1 h on CPU)
    python scripts/verify_rans.py --only mms      # one study: mms, plate or wall_function
    python scripts/verify_rans.py --only wall_function --jobs 4     # four runs at a time on the CPU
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
WALL_FIELDS = ("wall", "y_plus", "ny", "n_nodes", "cf_097", "error_percent", "cd", "converged", "steps", "seconds")
WALL_CF_FIELDS = ("wall", "y_plus", "x", "cf", "cf_correlation")
WALL_SPACING = {1: 5.4e-6, 3: 1.6e-5, 10: 5.4e-5, 30: 1.6e-4, 100: 5.4e-4, 300: 1.6e-3}  # nominal y+: first spacing
WALL_NAMES = {"wall_function": "wall function", "no_slip_adiabatic": "no-slip wall"}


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


def _wall_case(args) -> tuple[dict, list[dict]]:
    """One run of :func:`wall_function_study`: a row of the table and the skin friction along the plate."""
    from rans_warp.discretization.euler import EulerSettings
    from rans_warp.runtime import initialize
    from rans_warp.solver.ptc import PTCSettings
    from rans_warp.verification.turbulent_plate import TMR_SA_CF_097, cf_correlation, turbulent_plate_case

    wall, yp, ratio, device = args
    initialize(quiet=True)
    h1 = WALL_SPACING[yp]
    ny = round(np.log(1.0 + (ratio - 1.0) / h1) / np.log(ratio))  # cells of a geometric series of height 1
    st = PTCSettings(rel_tol=1e-9, max_iterations=300, preconditioner="iluk", cfl_initial=10.0, cfl_growth_min=1.2,
                     cfl_floor_above=1e-7, linear_tol=1e-3, linear_restart=80, linear_maxiter=400, jfnk=False,
                     turbulence_scale=1000.0, verbose=False)
    t0 = time.perf_counter()
    r = turbulent_plate_case((12, 48, ny), h1, settings=st, wall=wall, device=device,
                             discretization=EulerSettings(shock_capturing=False, variables="primitive"))
    row = {"wall": wall, "y_plus": yp, "ny": ny, "n_nodes": r.nodes, "cf_097": r.cf_097,
           "error_percent": 100.0 * (r.cf_097 / TMR_SA_CF_097 - 1.0), "cd": r.cd, "converged": int(r.converged),
           "steps": r.steps, "seconds": round(time.perf_counter() - t0)}
    print("  ".join(f"{k} {v:.5g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()), flush=True)
    sel = r.x > 0.0
    return row, [{"wall": wall, "y_plus": yp, "x": float(x), "cf": float(c), "cf_correlation": float(cf_correlation(x * 5e6))}
                 for x, c in zip(r.x[sel], r.cf[sel], strict=True)]


def wall_function_study(device=None, jobs: int = 1, ratio: float = 1.15) -> tuple[list[dict], list[dict]]:
    """The turbulent flat plate with the wall function and with a no-slip wall over a range of first spacings.

    All grids have 48 cells along the plate and a wall-normal growth of 15 %; they differ in the first cell only.
    """
    cases = [(wall, yp, ratio, device) for wall in WALL_NAMES for yp in WALL_SPACING]
    if jobs > 1:
        import multiprocessing

        with multiprocessing.get_context("spawn").Pool(jobs) as pool:
            res = pool.map(_wall_case, cases, chunksize=1)
    else:
        res = [_wall_case(c) for c in cases]
    return [r[0] for r in res], [row for r in res for row in r[1]]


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


def plot_wall_functions(table, rows, path: Path, mode: str) -> None:
    """Skin friction at x = 0.97 over y+ of the first node (left) and along the plate with the wall function (right)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from rans_warp.verification.turbulent_plate import TMR_SA_CF_097

    th = THEMES[mode]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.6, 3.9))
    fig.patch.set_facecolor(th["surface"])
    ax.axhline(TMR_SA_CF_097 * 1e3, color=th["ink2"], lw=1.2, ls="--", zorder=1)
    ax.text(330.0, TMR_SA_CF_097 * 1e3 - 0.15, "TMR SA", color=th["ink2"], ha="right", va="top", fontsize=9)
    for i, (wall, name) in enumerate(WALL_NAMES.items()):
        pts = [(r["y_plus"], r["cf_097"] * 1e3) for r in table if r["wall"] == wall and r["converged"]]
        y, cf = np.array(sorted(pts)).T
        ax.plot(y, cf, color=th["series"][i], lw=1.5, marker=MARKERS[i], ms=6.5, markeredgecolor=th["surface"], label=name,
                zorder=3 - i)
    ax.set_xscale("log")
    ax.set_ylim(0.0, 9.0)
    ax.set_xlabel("y⁺ of the first node above the wall", color=th["ink2"])
    ax.set_ylabel("C_f × 10³ at x = 0.97", color=th["ink2"])
    ax.legend(frameon=False, labelcolor=th["ink"], loc="upper left")
    ax.set_title("Skin friction over the first spacing", color=th["ink"], loc="left")
    sel = [r for r in rows if r["wall"] == "wall_function"]
    x, ref = np.array([(r["x"], r["cf_correlation"]) for r in sel if r["y_plus"] == 1]).T
    bx.plot(x, ref * 1e3, color=th["ink2"], lw=1.2, ls="--", label="0.455 / ln²(0.06 Reₓ)", zorder=1)
    for i, yp in enumerate((1, 30, 300)):
        x, cf = np.array([(r["x"], r["cf"]) for r in sel if r["y_plus"] == yp]).T
        bx.plot(x, cf * 1e3, color=th["series"][2 + i], lw=1.5, marker=MARKERS[2 + i], ms=4.5, markevery=(3 * i, 9),
                markeredgecolor=th["surface"], label=f"wall function, y⁺ = {yp}", zorder=2 + i)
    bx.set_ylim(0.0, 6.0)
    bx.set_xlabel("x", color=th["ink2"])
    bx.set_ylabel("C_f × 10³", color=th["ink2"])
    bx.legend(frameon=False, labelcolor=th["ink"])
    bx.set_title("Along the plate, M 0.2, Re 5×10⁶", color=th["ink"], loc="left")
    for a in (ax, bx):
        a.set_facecolor(th["surface"])
        a.grid(color=th["grid"], lw=0.8)
        a.tick_params(colors=th["ink2"])
        for sp in a.spines.values():
            sp.set_color(th["axis"])
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=th["surface"])
    plt.close(fig)


def main(argv=None) -> int:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ns", type=int, nargs="+", default=[4, 8, 16], help="mesh divisions")
    p.add_argument("--only", choices=("mms", "plate", "wall_function"), default=None)
    p.add_argument("--jobs", type=int, default=1, help="runs of the wall-function study at the same time")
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
    studies = [args.only] if args.only else ["mms", "plate", "wall_function"]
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
    if "wall_function" in studies:
        if args.plot_only:
            table, rows = _read(data / "wall_function_plate.csv"), _read(data / "wall_function_plate_cf.csv")
        else:
            table, rows = wall_function_study(args.device, args.jobs)
            _write(data / "wall_function_plate.csv", WALL_FIELDS, table)
            _write(data / "wall_function_plate_cf.csv", WALL_CF_FIELDS, rows)
        for mode in THEMES:
            plot_wall_functions(table, rows, figs / f"wall_function_plate_{mode}.png", mode)
    print(f"wrote data to {data} and figures to {figs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
