"""Forces of the adapted HLPW-6 test case 1 at 10 degrees against the submissions to the workshop.

Reads the output directory of ``rans-warp adapt cases/HLPW6-TC1/adapted.toml`` and writes
``<out>/figures/hlpw6_tc1_adapted_forces_{light,dark}.png``. The references are those of ``hlpw6_tc1_compare.py``.

Usage::

    python scripts/plot_hlpw6_tc1_adapted.py [--run cases/HLPW6-TC1/output/adapted]
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hlpw6_tc1_compare import FINE, REFERENCE  # noqa: E402
from plot_onera_m6_adapted import _figure, _save  # noqa: E402
from verify_scalar_supg import THEMES  # noqa: E402  (shared figure style)

ROOT = Path(__file__).resolve().parents[1]
#: Start of the name in ``REFERENCE``: label, marker, line and color (None: gray) of the figure.
SERIES = {
    "HEMLAB": ("HEMLAB, adapted to the Mach number", "s", "-", 1),
    "CODA": ("CODA, adapted with an adjoint (unknowns)", "D", "-", 2),
    "FUN3D": ("FUN3D, HeldenMesh family", "^", "--", None),
}


def plot_forces(rows: np.ndarray, wanted: list[str], path: Path, mode: str, coarsest: float = 0.026) -> None:
    """CL, CD and CM against N^(-1/3); ``rows`` holds nodes, CL, CD and CM of the meshes of the run, ``wanted`` their sizes asked for.

    The line joins the last meshes of the sizes, the others are small dots. Meshes with N^(-1/3) above ``coarsest`` are left out."""
    th = THEMES[mode]
    seen = rows[:, 0] ** (-1 / 3) < coarsest
    last = np.array([k + 1 == len(wanted) or wanted[k + 1] != w for k, w in enumerate(wanted)])
    before, rows = rows[seen & ~last], rows[seen & last]
    fig, axes = _figure((1, 3), (12.0, 4.7), th)
    for k, (ax, name) in enumerate(zip(axes[0], ("CL", "CD", "CM")), 1):
        ax.axhspan(*FINE[name], color=th["ink2"], alpha=0.25, lw=0, label="finest meshes of the workshop's codes")
        ax.plot(rows[:, 0] ** (-1 / 3), rows[:, k], "-", color=th["series"][0], marker="o", ms=6, lw=1.8, label="rans-warp, adapted, last mesh of each size")
        ax.plot(before[:, 0] ** (-1 / 3), before[:, k], ".", color=th["series"][0], ms=5, label="earlier meshes of the same size")
        for start, (label, marker, line, color) in SERIES.items():
            r = np.array(next(v for n, v in REFERENCE.items() if n.startswith(start)))
            ax.plot(r[:, 0] ** (-1 / 3), r[:, k], line, color=th["ink2"] if color is None else th["series"][color], marker=marker, ms=6, lw=1.8, label=label)
        ax.set_xlim(0.0, coarsest)
        ax.set_title(name, color=th["ink"], loc="left")
        ax.set_xlabel("(number of nodes)$^{-1/3}$; finer to the left", color=th["ink2"])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, labelcolor=th["ink"])
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    _save(fig, path, th)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", type=Path, default=ROOT / "cases" / "HLPW6-TC1" / "output" / "adapted")
    p.add_argument("--out", type=Path, default=ROOT / "docs" / "verification")
    args = p.parse_args(argv)
    with open(args.run / "tc1_a10_adaptation.csv", newline="") as f:
        table = [r for r in csv.DictReader(f) if r["wanted"]]  # without the first mesh, which is not adapted
    rows = np.array([[float(r[k]) for k in ("nodes", "CL", "CD", "CM")] for r in table])
    for mode in THEMES:
        plot_forces(rows, [r["wanted"] for r in table], args.out / "figures" / f"hlpw6_tc1_adapted_forces_{mode}.png", mode)
    print(f"wrote figures in {args.out / 'figures'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
