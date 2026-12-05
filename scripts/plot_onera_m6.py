"""Surface pressure of the inviscid ONERA M6 wing at the standard span stations.

Reads the wall surface written by ``rans-warp run cases/onera_m6/case.toml``
and draws :math:`C_p` against :math:`x/c` at
:math:`\\eta = y/b = 0.20, 0.44, 0.65, 0.80, 0.90, 0.95` (semi-span
:math:`b = 1.1963`), writing ``<out>/figures/onera_m6_cp_{light,dark}.png``.

Usage::

    python scripts/plot_onera_m6.py [--walls cases/onera_m6/output/onera_m6_walls.vtp]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_scalar_supg import THEMES  # noqa: E402  (shared figure style)

ROOT = Path(__file__).resolve().parents[1]
STATIONS = (0.20, 0.44, 0.65, 0.80, 0.90, 0.95)
SPAN = 1.1963
WING = ("LOWER_SIDE", "UPPER_SIDE", "TIP")


def sections(walls: Path, markers=WING, span: float = SPAN, stations=STATIONS):
    """Cp sections ``{eta: Section}`` of the wing surface."""
    import pyvista as pv

    from rans_warp.post.sections import select_markers, surface_section

    wing = select_markers(pv.read(walls), markers)
    return {eta: surface_section(wing, origin=(0.0, eta * span, 0.0)) for eta in stations}


def plot(secs: dict, path: Path, mode: str = "light") -> None:
    """One panel per station, Cp axis pointing down (suction up)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    th = THEMES[mode]
    ncol = 3
    nrow = int(np.ceil(len(secs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.0 * ncol, 3.2 * nrow), sharex=True, sharey=True, squeeze=False)
    fig.patch.set_facecolor(th["surface"])
    for ax in axes.ravel()[len(secs):]:
        ax.set_visible(False)
    for ax, (eta, sec) in zip(axes.ravel(), secs.items()):
        ax.set_facecolor(th["surface"])
        x, cp = np.append(sec.x_c, sec.x_c[0]), np.append(sec.values, sec.values[0])
        ax.plot(x, cp, color=th["series"][0], lw=1.5)
        ax.set_title(f"η = {eta:.2f}", color=th["ink"], loc="left")
        ax.grid(True, color=th["grid"], lw=0.6)
        ax.tick_params(colors=th["ink2"])
        for side, sp in ax.spines.items():
            sp.set_visible(side in ("left", "bottom"))
            sp.set_color(th["axis"])
    axes[0, 0].invert_yaxis()
    for ax in axes[:, 0]:
        ax.set_ylabel("Cp", color=th["ink2"])
    for ax in axes[-1, :]:
        ax.set_xlabel("x/c", color=th["ink2"])
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=th["surface"])
    plt.close(fig)


def main(argv=None) -> int:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--walls", type=Path, default=ROOT / "cases" / "onera_m6" / "output" / "onera_m6_walls.vtp")
    p.add_argument("--markers", nargs="+", default=list(WING))
    p.add_argument("--span", type=float, default=SPAN)
    p.add_argument("--out", type=Path, default=ROOT / "docs" / "verification")
    args = p.parse_args(argv)
    secs = sections(args.walls, args.markers, args.span)
    for eta, s in secs.items():
        print(f"eta = {eta:.2f}: {len(s.x_c)} points, Cp in [{s.values.min():.3f}, {s.values.max():.3f}]")
    for mode in THEMES:
        plot(secs, args.out / "figures" / f"onera_m6_cp_{mode}.png", mode)
    print(f"wrote figures in {args.out / 'figures'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
