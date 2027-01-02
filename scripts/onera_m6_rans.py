#!/usr/bin/env python
"""Turbulent ONERA M6 wing on generated grids with a chosen y+: wall function against a resolved boundary layer.

The flow is case 2308 of the NASA Turbulence Modeling Resource (cases/onera_m6/wall_function.toml). The grids are C-grids of
hexahedra around the wing with a sharp trailing edge and a round tip (:func:`rans_warp.mesh.wing.viscous_wing_mesh`). Grids of
one size have the same surface mesh and the same growth away from the wall for every y+; only the first cell differs.

    python scripts/onera_m6_rans.py --size medium --y-plus 1 50 100 --device cuda:0
    python scripts/onera_m6_rans.py --size coarse --y-plus 50 --grid-only      # the grid of the case file

``--wall auto`` takes a no-slip wall for y+ below 5 and the wall function above; ``both`` runs both. Finished runs are kept in
--out and used again unless the grid settings changed; --fresh repeats them. The printed table compares the forces with the codes of the TMR and the pressure
with the measurements (cases/onera_m6/experiment.json); ``--figures`` draws the pressure at the seven measured stations.

y+ is nominal: the first cell is y+ / (Re sqrt(c_f / 2)) root chords with c_f = 0.003; the median found is about half of it.
The table shows the range found in the flow with the wall function.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "cases" / "onera_m6"
#: Cells and spacings; ``growth`` is the ratio of successive cells away from the wall, ``interior`` the cells around the tip.
SIZES = {
    "coarse": {"around": 80, "wake": 14, "span": 18, "interior": 8, "growth": 1.4, "tip_step": 1e-2, "nose_step": 1.5e-3,
               "trailing_step": 6e-3},
    "medium": {"around": 160, "wake": 28, "span": 36, "interior": 16, "growth": 1.2, "tip_step": 5e-3, "nose_step": 8e-4,
               "trailing_step": 3e-3},
    "fine": {"around": 320, "wake": 56, "span": 72, "interior": 32, "growth": 1.1, "tip_step": 2.5e-3, "nose_step": 4e-4,
             "trailing_step": 1.5e-3},
}
FAR = 25.0  # distance of the far field in chords
WAKE_SPREAD = 2e-3  # smallest thickness of the cells in the wake per distance behind the trailing edge
WALLS = {"wall_function": "wall function", "no_slip_adiabatic": "no-slip wall"}


def first_spacing(y_plus: float, reynolds: float = 14.6e6, friction: float = 0.003) -> float:
    """First cell in root chords for a nominal y+."""
    return y_plus / (reynolds * np.sqrt(0.5 * friction))


def make_grid(size: str, y_plus: float, data: dict | None = None) -> "UnstructuredMesh":  # noqa: F821
    """The grid of a size of :data:`SIZES`, in root chords."""
    from rans_warp.mesh.wing import WingPlanform, viscous_wing_mesh

    data = data or json.loads((CASE / "experiment.json").read_text())
    s, h = dict(SIZES[size]), first_spacing(y_plus)
    growth = s.pop("growth")
    layers = round(np.log(1.0 + (growth - 1.0) * FAR / h) / np.log(growth))  # cells of a geometric series up to the far field
    plan = WingPlanform(data["root_chord"], data["tip_chord"], data["semispan"],
                        data["semispan"] * np.tan(np.radians(data["leading_edge_sweep_deg"])))
    x, z = np.array(data["airfoil"]).T
    return viscous_wing_mesh(plan, x, z, data["nose_radius"], wall_spacing=h, layers=layers, far=FAR, tip="round",
                             wake_spread=WAKE_SPREAD, **s)


def sections(walls: Path, data: dict) -> dict:
    """Pressure at the measured stations: ``{eta: {side: (x / c, Cp)}}``, side 1 for the upper and -1 for the lower surface."""
    import pyvista as pv

    from rans_warp.post.sections import select_markers, surface_section

    wing, out = select_markers(pv.read(walls), ["wing"]), {}
    for eta in data["stations"]:
        s = surface_section(wing, origin=(0.0, eta * data["semispan"], 0.0))
        z, out[eta] = s.points[:, 2], {}
        for side in (1, -1):
            on = side * z >= -1e-12
            order = np.argsort(s.x_c[on])
            out[eta][side] = s.x_c[on][order], s.values[on][order]
    return out


def pressure_difference(secs: dict, data: dict) -> float:
    """Root mean square of the difference in Cp from the measurements, over all pressure taps."""
    d = [np.interp(x, *secs[eta][int(side)]) - cp for eta, taps in zip(data["stations"], data["pressure"], strict=True)
         for x, side, cp in taps]
    return float(np.sqrt(np.mean(np.square(d))))


def plot(runs: list[dict], data: dict, path: Path, mode: str) -> None:
    """Pressure of the runs at the seven stations, with the measurements."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from verify_scalar_supg import THEMES

    th = THEMES[mode]
    fig, axes = plt.subplots(2, 4, figsize=(13.0, 6.2), sharex=True, sharey=True)
    fig.patch.set_facecolor(th["surface"])
    lines = [sections(Path(r["walls"]), data) for r in runs]
    for ax, eta, taps in zip(axes.ravel(), data["stations"], data["pressure"]):
        t = np.array(taps)
        for k, (r, secs) in enumerate(zip(runs, lines)):
            for side in (1, -1):
                ax.plot(*secs[eta][side], color=th["series"][k], lw=1.5, ls=("-", "--", "-.", ":")[k % 4],
                        label=f"{WALLS[r['wall']]}, y⁺ {r['y_plus']:g}, {r['size']}" if side == 1 else None)
        ax.plot(t[:, 0], t[:, 2], ls="", marker="o", ms=4, mfc="none", mec=th["ink2"], label="measured (AGARD AR-138)")
        ax.set_title(f"η = {eta:.2f}", color=th["ink"], loc="left")
    axes[0, 0].invert_yaxis()
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[1, 3].legend(handles, labels, frameon=False, labelcolor=th["ink"], loc="center")
    for ax in axes.ravel()[:7]:
        ax.set_facecolor(th["surface"])
        ax.grid(True, color=th["grid"], lw=0.6)
        ax.tick_params(colors=th["ink2"], labelbottom=True)
        for side, sp in ax.spines.items():
            sp.set_visible(side in ("left", "bottom"))
            sp.set_color(th["axis"])
        ax.set_xlabel("x/c", color=th["ink2"])
    axes[1, 3].axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("Cp", color=th["ink2"])
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=th["surface"])
    plt.close(fig)


def run(size: str, y_plus: float, wall: str, args, data: dict) -> dict:
    """One run, or its result from an earlier call."""
    from rans_warp.config.case import load_case
    from rans_warp.discretization.euler import BCKind
    from rans_warp.solver.driver import run_case

    grid = args.out / f"m6_{size}_y{y_plus:g}.su2"
    name = f"{grid.stem}_{wall}"
    result = args.out / f"{name}_result.json"
    settings = {**SIZES[size], "tip": "round", "wake_spread": WAKE_SPREAD}
    if result.exists() and not args.fresh:
        row = json.loads(result.read_text())
        if row.get("grid") == settings:  # not one of another version of the grids
            return row
    write_grid(size, y_plus, grid, data)
    case = load_case(CASE / "wall_function.toml")
    solver = case.solver if args.rel_tol is None else replace(case.solver, rel_tol=args.rel_tol)
    parallel = replace(case.parallel, partitions=args.partitions) if args.partitions else case.parallel
    case = replace(case, mesh=replace(case.mesh, file=grid), boundaries={**case.boundaries, "wing": BCKind[wall.upper()]},
                   solver=solver, parallel=parallel, device=args.device or case.device,
                   output=replace(case.output, directory=args.out, name=name))
    t0 = time.perf_counter()
    r = run_case(case, verbose=not args.quiet)
    yp = r.discretization.wall_y_plus(r.solution.U)
    f = r.forces
    row = {"size": size, "y_plus": y_plus, "wall": wall, "nodes": r.mesh.n_nodes, "converged": bool(r.solution.converged),
           "steps": len(r.solution.history), "seconds": round(time.perf_counter() - t0), "CL": f.CL, "CD": f.CD,
           "CD_pressure": f.CD_pressure, "CD_viscous": f.CD_viscous, "CM": f.CM, "walls": str(r.files["walls"]),
           "y_plus_found": [float(v) for v in np.percentile(yp, [0, 50, 100])] if len(yp) else None, "grid": settings}
    row["cp_rms"] = pressure_difference(sections(r.files["walls"], data), data)
    result.write_text(json.dumps(row, indent=1) + "\n")
    return row


def write_grid(size: str, y_plus: float, path: Path, data: dict) -> None:
    """Generate a grid and write it."""
    from rans_warp.io.mesh_io import write_mesh

    mesh = make_grid(size, y_plus, data)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_mesh(path, mesh)
    print(f"{path}: {mesh.n_nodes} nodes, first cell {first_spacing(y_plus):.3g} root chords", flush=True)


def table(rows: list[dict], data: dict) -> str:
    """The runs and the codes of the TMR; fits a terminal of 120 columns."""
    out = [f"{'':30s} {'nodes':>9s} {'y+ min/median/max':>17s} {'steps':>6s} {'s':>6s} {'CL':>7s} {'CD':>8s} {'CDp':>8s} {'CDv':>8s} "
           f"{'CM':>8s} {'dCp':>6s}"]
    for r in rows:
        y = "/".join(f"{v:.0f}" for v in r["y_plus_found"]) if r["y_plus_found"] else "-"
        name = f"{r['size']} y+ {r['y_plus']:g} {WALLS[r['wall']]}"
        out.append(f"{name:30s} {r['nodes']:9d} {y:>17s} {r['steps']:5d}{' ' if r['converged'] else '!'} {r['seconds']:6d} {r['CL']:7.4f} "
                   f"{r['CD']:8.5f} {r['CD_pressure']:8.5f} {r['CD_viscous']:8.5f} {r['CM']:8.4f} {r['cp_rms']:6.3f}")
    for code, v in data["computed"].items():
        if code != "columns":
            out.append(f"{code:30s} {v[0]:9d} {'':17s} {'':6s} {'':6s} {v[1]:7.4f} {v[2]:8.5f} {v[3]:8.5f} {v[4]:8.5f} {v[5]:8.4f}")
    if any(not r["converged"] for r in rows):
        out.append("! not converged")
    out.append("dCp: root mean square difference from the measured pressure coefficients")
    return "\n".join(out)


def main(argv=None) -> int:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", nargs="+", choices=tuple(SIZES), default=["coarse"], help="grid sizes (default: coarse)")
    ap.add_argument("--y-plus", type=float, nargs="+", default=[50.0], help="nominal y+ of the first nodes (default: 50)")
    ap.add_argument("--wall", choices=("auto", *WALLS, "both"), default="auto")
    ap.add_argument("--grid-only", action="store_true", help="write the grids next to the case file and stop")
    ap.add_argument("--out", type=Path, default=CASE / "output")
    ap.add_argument("--figures", type=Path, help="folder for the figures onera_m6_rans_cp_{light,dark}.png")
    ap.add_argument("--device")
    ap.add_argument("--partitions", type=int, help="parts of the grid, on all GPUs")
    ap.add_argument("--rel-tol", type=float, help="residual relative to the initial one (default: that of the case)")
    ap.add_argument("--fresh", action="store_true", help="repeat finished runs")
    ap.add_argument("--quiet", action="store_true", help="do not print every step")
    args = ap.parse_args(argv)
    data = json.loads((CASE / "experiment.json").read_text())
    if args.grid_only:
        for size in args.size:
            for y in args.y_plus:
                write_grid(size, y, CASE / f"m6_{size}_y{y:g}.su2", data)
        return 0
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for size in args.size:
        for y in args.y_plus:
            auto = "no_slip_adiabatic" if y < 5.0 else "wall_function"
            for wall in {"auto": [auto], "both": list(WALLS)}.get(args.wall, [args.wall]):
                rows.append(run(size, y, wall, args, data))
                print("\n" + table(rows, data), flush=True)
    if args.figures:
        for mode in ("light", "dark"):
            plot(rows, data, args.figures / f"onera_m6_rans_cp_{mode}.png", mode)
    return 0 if all(r["converged"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
