"""Forces of the adapted ONERA M6 wing next to published results, on one screen.

Usage::

    python scripts/onera_m6_compare.py [cases/onera_m6/output/adapted/om6_adaptation.csv] [--all]

Of the adapted meshes the last one of each size is shown, with the change of the drag from the mesh before; ``--all`` shows every mesh.

Fixed grids: ``combined_forces_pitchmom_maxmut.dat`` of the Turbulence Modeling Resource, Case 2308, alpha 3.06 deg, SA-neg.
Adapted: FUN3D-SFE (stabilized finite elements, L4 norm of the Mach number, as here), read off figure 3 of Balan et al. (AIAA Journal
2020, NTRS 20200003084): CL and CM to about 0.001, CD to about 0.0001.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

CSV = Path(__file__).resolve().parents[1] / "cases" / "onera_m6" / "output" / "adapted" / "om6_adaptation.csv"

#: name: rows of nodes, CL, CD, CM
REFERENCE = {
    "FUN3D finite elements, fixed grids": [
        (15.7e3, 0.244181, 0.025362, -0.172697), (122e3, 0.263215, 0.018330, -0.18518), (960e3, 0.270826, 0.017088, -0.19169),
        (7.63e6, 0.271195, 0.016979, -0.19187)],
    "FUN3D finite volumes, fixed grids": [
        (122e3, 0.258629, 0.020075, -0.181220), (960e3, 0.265853, 0.017227, -0.186835), (60.8e6, 0.269546, 0.016947, -0.190665)],
    "CFL3D, structured grids": [
        (135e3, 0.261198, 0.019046, -0.184332), (1.08e6, 0.266033, 0.017352, -0.186608), (8.65e6, 0.266410, 0.016917, -0.186594),
        (69.2e6, 0.269315, 0.016956, -0.189760)],
    "FUN3D finite elements, adapted (read off a figure)": [
        (78e3, 0.2665, 0.0178, -0.190), (135e3, 0.272, 0.0178, -0.194), (249e3, 0.271, 0.0175, -0.193), (466e3, 0.271, 0.0174, -0.192),
        (864e3, 0.271, 0.0172, -0.192), (1.63e6, 0.271, 0.0172, -0.192)],
}
#: Range of the finest fixed grids of all codes.
FINE = {"CL": (0.2693, 0.2712), "CD": (0.01695, 0.01705), "CM": (-0.1919, -0.1898)}


def _row(nodes: float, cl: float, cd: float, cm: float, note: str = "") -> str:
    return f"  {nodes:11,.0f} {cl:9.5f} {cd:9.6f} {cm:9.5f}{note}"


def adapted(table: list[dict], every: bool = False) -> list[str]:
    """Lines of the adapted meshes: the last of each size asked for, or all."""
    out = []
    for k, r in enumerate(table):
        if not every and k + 1 < len(table) and table[k + 1]["wanted"] == r["wanted"]:
            continue
        off, y = r.get("wall_faces"), r.get("y_plus")
        note = f"  {r['steps']:>4} steps" + (f", walls within {float(off):.1e}" if off else "") + (f", y+ {float(y):.3g}" if y else "")
        if k and table[k - 1]["wanted"] == r["wanted"]:
            note += f", CD {100 * (float(r['CD']) / float(table[k - 1]['CD']) - 1):+.1f} % from the mesh before"
        note += "" if r["converged"] == "True" else ", NOT converged"
        out.append(_row(*(float(r[c]) for c in ("nodes", "CL", "CD", "CM")), note))
    return out


def main(argv: list[str]) -> int:
    paths = [a for a in argv if a != "--all"]
    path = Path(paths[0]) if paths else CSV
    print(f"  {'nodes':>11} {'CL':>9} {'CD':>9} {'CM':>9}   ONERA M6, M 0.84, alpha 3.06 deg, Re 14.6e6")
    for name, rows in REFERENCE.items():
        print(name)
        for r in rows:
            print(_row(*r))
    print("finest fixed grids: " + ", ".join(f"{k} {a:g} to {b:g}" for k, (a, b) in FINE.items()))
    if not path.is_file():
        print(f"{path} not found")
        return 1
    print(f"rans-warp, adapted: {path}")
    with open(path, newline="") as f:
        print("\n".join(adapted(list(csv.DictReader(f)), "--all" in argv)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
