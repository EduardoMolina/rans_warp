"""Forces and surface pressure of the adapted ONERA M6 wing against published results.

Reads the output directory of ``rans-warp adapt cases/onera_m6/adapted.toml`` and writes
``<out>/figures/onera_m6_adapted_{forces,cp}_{light,dark}.png``. The references are those of ``onera_m6_compare.py`` and, for the
pressure, the files of the Turbulence Modeling Resource (``CFL3D_OM6_A3p06_CPCF.dat`` and ``case_2308.dat``).

Usage::

    python scripts/plot_onera_m6_adapted.py --reference DIR [--run cases/onera_m6/output/adapted] [--cycle -1]

``DIR`` is the folder ``Onerawingnumerics_val`` of https://github.com/TMBWG/turbmodels.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from onera_m6_compare import REFERENCE  # noqa: E402
from plot_onera_m6 import sections  # noqa: E402
from verify_scalar_supg import THEMES  # noqa: E402  (shared figure style)

ROOT = Path(__file__).resolve().parents[1]
SPAN = 1.47601797621980  # root chords
COARSEST = 0.042  # end of the axis (number of nodes)^(-1/3)
STATIONS = {0.20: 1, 0.44: 2, 0.65: 3, 0.80: 4, 0.90: 5, 0.96: 6}  # y/b: section number of the experiment
WALLS = [f"{part}_{side}" for part in ("wing", "te", "tip", "tip_nose", "tip_te") for side in ("upper", "lower")]


def _style(ax, th) -> None:
    ax.set_facecolor(th["surface"])
    ax.grid(True, color=th["grid"], lw=0.6)
    ax.tick_params(colors=th["ink2"])
    for side, sp in ax.spines.items():
        sp.set_visible(side in ("left", "bottom"))
        sp.set_color(th["axis"])


def _figure(shape, size, th, **kwargs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(*shape, figsize=size, squeeze=False, **kwargs)
    fig.patch.set_facecolor(th["surface"])
    for ax in axes.ravel():
        _style(ax, th)
    return fig, axes


def _save(fig, path: Path, th) -> None:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=th["surface"])
    plt.close(fig)


def plot_forces(rows: np.ndarray, wanted: list[str], path: Path, mode: str) -> None:
    """CL, CD and CM against N^(-1/3); ``rows`` holds nodes, CL, CD and CM of the meshes of the run, ``wanted`` their sizes asked for.

    The line joins the last meshes of the sizes, the others are small dots. Meshes too coarse for the axis are left out."""
    th = THEMES[mode]
    seen = rows[:, 0] ** (-1 / 3) < COARSEST
    last = np.array([k + 1 == len(wanted) or wanted[k + 1] != w for k, w in enumerate(wanted)])
    before, rows = rows[seen & ~last], rows[seen & last]
    fig, axes = _figure((1, 3), (12.0, 4.7), th)
    series = {
        "rans-warp, adapted, last mesh of each size": (rows, th["series"][0], "o", "-"),
        "FUN3D finite elements, adapted": (np.array(REFERENCE["FUN3D finite elements, adapted (read off a figure)"]), th["series"][1], "s", "-"),
        "FUN3D finite elements, fixed grids": (np.array(REFERENCE["FUN3D finite elements, fixed grids"]), th["ink2"], "s", "--"),
        "CFL3D, structured grids": (np.array(REFERENCE["CFL3D, structured grids"]), th["ink2"], "^", ":"),
    }
    for k, (ax, name, limits) in enumerate(zip(axes[0], ("CL", "CD", "CM"), ((0.24, 0.28), (0.016, 0.031), (-0.20, -0.165))), 1):
        for label, (r, color, marker, line) in series.items():
            ax.plot(r[:, 0] ** (-1 / 3), r[:, k], line, color=color, marker=marker, ms=6, lw=1.8, label=label)
        ax.plot(before[:, 0] ** (-1 / 3), before[:, k], ".", color=th["series"][0], ms=5, label="earlier meshes of the same size")
        ax.set_xlim(0.0, COARSEST)
        ax.set_ylim(*limits)
        ax.set_title(name, color=th["ink"], loc="left")
        ax.set_xlabel("(number of nodes)$^{-1/3}$; finer to the left", color=th["ink2"])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, labelcolor=th["ink"])
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    _save(fig, path, th)


def _tecplot(path: Path) -> dict[str, np.ndarray]:
    """Zones of numbers of a Tecplot text file by title."""
    zones, title = {}, None
    for line in path.read_text().splitlines():
        if line.lstrip().upper().startswith("ZONE"):
            title = re.search(r'"([^"]*)"', line).group(1)
            zones[title] = []
        elif title is not None and re.match(r"\s*[-+.\d]", line):
            zones[title].append([float(v) for v in line.split()])
    return {k: np.array(v) for k, v in zones.items()}


def plot_pressure(walls: Path, reference: Path, path: Path, mode: str, nodes: int) -> None:
    """Cp at six span stations, next to CFL3D on its finest grid and the experiment."""
    th = THEMES[mode]
    cfl3d = _tecplot(reference / "SA" / "CFL3D_OM6_A3p06_CPCF.dat")
    test = _tecplot(reference / "case_2308.dat")
    fig, axes = _figure((2, 3), (12.0, 7.2), th, sharex=True, sharey=True)
    for ax, (eta, sec) in zip(axes.ravel(), sections(walls, WALLS, SPAN, tuple(STATIONS)).items()):
        r = next(v for k, v in cfl3d.items() if "L1" in k and k.endswith(f"eta={eta:.2f}"))
        ax.plot(r[:, 7], r[:, 3], color=th["ink2"], lw=1.5, label="CFL3D, 69 million nodes")
        ax.plot(np.append(sec.x_c, sec.x_c[0]), np.append(sec.values, sec.values[0]), color=th["series"][0], lw=1.5,
                label=f"rans-warp, adapted, {nodes:,} nodes")
        e = next(v for k, v in test.items() if k.endswith(f"Section {STATIONS[eta]}"))
        ax.plot(e[:, 2], e[:, 4], "o", mfc="none", mec=th["ink"], ms=4, mew=0.9, label="experiment (Re 11.7e6)")
        ax.set_title(f"y/b = {eta:.2f}", color=th["ink"], loc="left")
    axes[0, 0].invert_yaxis()
    for ax in axes[:, 0]:
        ax.set_ylabel("Cp", color=th["ink2"])
    for ax in axes[-1]:
        ax.set_xlabel("x/c", color=th["ink2"])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, labelcolor=th["ink"])
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    _save(fig, path, th)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--run", type=Path, default=ROOT / "cases" / "onera_m6" / "output" / "adapted")
    p.add_argument("--cycle", type=int, default=-1, help="mesh whose pressure is drawn (default: the last)")
    p.add_argument("--out", type=Path, default=ROOT / "docs" / "verification")
    args = p.parse_args(argv)
    with open(args.run / "om6_adaptation.csv", newline="") as f:
        table = list(csv.DictReader(f))
    rows = np.array([[float(r[k]) for k in ("nodes", "CL", "CD", "CM")] for r in table])
    last = table[args.cycle]
    walls = args.run / f"cycle_{int(last['index']):02d}" / "om6_walls.vtp"
    for mode in THEMES:
        plot_forces(rows, [r["wanted"] for r in table], args.out / "figures" / f"onera_m6_adapted_forces_{mode}.png", mode)
        plot_pressure(walls, args.reference, args.out / "figures" / f"onera_m6_adapted_cp_{mode}.png", mode, int(last["nodes"]))
    print(f"wrote figures in {args.out / 'figures'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
