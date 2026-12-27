"""Surface pressure and section of an airfoil before and after ``rans-warp design``.

Reads ``<name>_walls.vtp`` and ``<name>_design_walls.vtp`` from the output directory of a case with a mesh of one layer of
cells and writes ``<out>/figures/<name>_design_{light,dark}.png``.

Usage::

    python scripts/plot_airfoil_design.py cases/naca0012/output naca0012 --marker airfoil
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_scalar_supg import THEMES  # noqa: E402  (shared figure style)

ROOT = Path(__file__).resolve().parents[1]
LABELS = ("start", "design")


def section(walls: Path, marker: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed curves ``x, z, cp`` of the airfoil at mid-span."""
    import pyvista as pv

    from rans_warp.post.sections import select_markers, surface_section

    wall = select_markers(pv.read(walls), [marker])
    b = wall.bounds
    s = surface_section(wall, origin=(0.0, 0.5 * (b[2] + b[3]), 0.0))
    p = np.vstack([s.points, s.points[:1]])
    return p[:, 0], p[:, 2], np.append(s.values, s.values[0])


def plot(curves, path: Path, mode: str = "light") -> None:
    """Cp (suction up) above the section."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    th = THEMES[mode]
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 6.2), sharex=True, height_ratios=(2.6, 1.0))
    fig.patch.set_facecolor(th["surface"])
    for (x, z, cp), color, label in zip(curves, th["series"], LABELS):
        axes[0].plot(x, cp, color=color, lw=2.0, label=label)
        axes[1].plot(x, z, color=color, lw=2.0)
    for ax in axes:
        ax.set_facecolor(th["surface"])
        ax.grid(True, color=th["grid"], lw=0.6)
        ax.tick_params(colors=th["ink2"])
        for side, sp in ax.spines.items():
            sp.set_visible(side in ("left", "bottom"))
            sp.set_color(th["axis"])
    axes[0].invert_yaxis()
    axes[0].set_ylabel("Cp", color=th["ink2"])
    axes[0].legend(frameon=False, labelcolor=th["ink"], loc="upper right")
    axes[1].set_aspect("equal", adjustable="datalim")
    axes[1].set_ylabel("z/c", color=th["ink2"])
    axes[1].set_xlabel("x/c", color=th["ink2"])
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=th["surface"])
    plt.close(fig)


def main(argv=None) -> int:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("directory", type=Path, help="output directory of the case")
    p.add_argument("name", help="output name of the case")
    p.add_argument("--marker", default="airfoil")
    p.add_argument("--figure", default=None, help="name of the figures (default: that of the case)")
    p.add_argument("--out", type=Path, default=ROOT / "docs" / "verification")
    args = p.parse_args(argv)
    curves = [section(args.directory / f"{args.name}{s}_walls.vtp", args.marker) for s in ("", "_design")]
    for label, (x, z, cp) in zip(LABELS, curves):
        print(f"{label}: thickness {np.ptp(z):.4f} (height), Cp in [{cp.min():.3f}, {cp.max():.3f}]")
    for mode in THEMES:
        plot(curves, args.out / "figures" / f"{args.figure or args.name}_design_{mode}.png", mode)
    print(f"wrote figures in {args.out / 'figures'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
