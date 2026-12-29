"""Cut the state of a small region out of a restart file, to study a failed run elsewhere.

Lists the nodes with the lowest and highest temperature and density and the largest speed and
turbulence variable, of the whole flow and of the region; this fits on one screen. Then writes the
region (node positions and unknowns) and the convergence history to a small file. The restart file
is only read, so it can be used while the run goes on. It needs neither the grid nor a GPU.

Usage::

    python scripts/extract_region.py cases/DPW8-CRM/output/crm_wb_L1_a250_restart.h5 \\
        --center 1221 120.85 120.35 [--size 30 12 12] [--save region.npz]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from rans_warp.io.restart import RestartError, read_restart
from rans_warp.physics.gas import GAMMA
from rans_warp.physics.variables import from_conservative


def primitives(state: np.ndarray, variables: str) -> dict[str, np.ndarray]:
    """Temperature, density, pressure (over their free-stream values), speed and turbulence variable of the nodes."""
    X = state if variables == "primitive" else from_conservative(state, "primitive")
    p, T = GAMMA * X[:, 0], X[:, 4]
    return {"T": T, "rho": p / T, "p": p, "speed": np.linalg.norm(X[:, 1:4], axis=1), "nu_tilde": X[:, 5]}


def table(title: str, x: np.ndarray, q: dict[str, np.ndarray], nodes: np.ndarray, count: int) -> None:
    """Print the extreme nodes among ``nodes``."""
    print(f"\n{title} ({len(nodes)} nodes)")
    print("  extreme           node           x           y           z          T        rho      p/pinf      speed   nu_tilde")
    for name, sign in (("T", 1), ("T", -1), ("rho", 1), ("rho", -1), ("speed", -1), ("nu_tilde", -1)):
        for i in nodes[np.argsort(sign * q[name][nodes], kind="stable")[:count]]:
            print(f"  {'low' if sign > 0 else 'high':4s} {name:8s} {i:9d} " + " ".join(f"{c:11.4f}" for c in x[i])
                  + "".join(f" {q[k][i]:10.3e}" for k in ("T", "rho", "p", "speed", "nu_tilde")))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("restart", type=Path)
    ap.add_argument("--center", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"), help="grid units")
    ap.add_argument("--size", type=float, nargs=3, default=(30.0, 12.0, 12.0), metavar=("DX", "DY", "DZ"),
                    help="half widths of the box (default 30 12 12)")
    ap.add_argument("--count", type=int, default=2,
                    help="nodes per list (default 2: the output fits on one screen)")
    ap.add_argument("--save", type=Path, default=Path("region.npz"), help="output file (default region.npz)")
    args = ap.parse_args(argv)
    try:
        data = read_restart(args.restart)
    except RestartError as err:
        print(err, file=sys.stderr)
        return 2
    x = data.coords
    inside = np.nonzero(np.all(np.abs(x - np.array(args.center)) <= np.array(args.size), axis=1))[0]
    if len(inside) == 0:
        print("no nodes in the box", file=sys.stderr)
        return 2
    q = primitives(data.state, data.variables)
    print(f"{args.restart}: step {data.iteration}, next CFL {data.cfl:.4g}, residual {data.residual:.4g}, first residual "
          f"{data.initial_residual:.4g}")
    table("Whole flow", x, q, np.arange(len(x)), args.count)
    table("Region", x, q, inside, args.count)
    np.savez_compressed(args.save, nodes=inside, coords=x[inside], state=data.state[inside], variables=data.variables,
                        iteration=data.iteration, cfl=data.cfl, initial_residual=data.initial_residual,
                        history=data.history)
    print(f"\nwritten: {args.save} ({args.save.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
