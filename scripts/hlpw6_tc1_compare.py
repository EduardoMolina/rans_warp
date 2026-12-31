"""Forces of the adapted HLPW-6 test case 1 at 10 degrees next to the workshop's results, on one screen.

Usage::

    python scripts/hlpw6_tc1_compare.py [cases/HLPW6-TC1/output/adapted/tc1_a10_adaptation.csv] [--all]

Of the adapted meshes the last one of each size is shown, with the change of the drag from the mesh before; ``--all`` shows every mesh.

The published results are preliminary submissions to the workshop with the model SA-neg, from
https://github.com/High-Lift-Prediction-Workshop/HLPW6-TC1 (files ``gridconvergence_FM.dat`` and ``FM.dat`` of 2026-12-30):
022_TC1_R_01 (HEMLAB, refine with the Hessian of the Mach number, the last of up to four meshes of each size), 019_TC1_R_03 (CODA,
adapted with an adjoint, number of unknowns), 016_TC1_R_03 (FUN3D) and 005_TC1_R_01 (USM3D, cell centered: nodes of the same grid).
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from onera_m6_compare import _row, adapted  # noqa: E402

CSV = Path(__file__).resolve().parents[1] / "cases" / "HLPW6-TC1" / "output" / "adapted" / "tc1_a10_adaptation.csv"

#: name: rows of nodes, CL, CD, CM
REFERENCE = {
    "HEMLAB (Istanbul TU), adapted to the Mach number as here": [
        (517304, 1.051623, 0.144897, -0.063528), (954021, 1.143416, 0.146187, -0.082920), (2237019, 1.226458, 0.153027, -0.106423),
        (4378323, 1.233789, 0.154246, -0.108548), (8502657, 1.238339, 0.154769, -0.109989), (20624775, 1.241736, 0.155199, -0.111289),
        (40277431, 1.242810, 0.155395, -0.111527)],
    "CODA (DLR, ONERA), adapted with an adjoint": [
        (619793, 1.236007, 0.155555, -0.108054), (1808468, 1.240739, 0.155589, -0.110091), (6923695, 1.244117, 0.155711, -0.111970)],
    "FUN3D (NASA), HeldenMesh family R.1.TC1.02": [
        (1113311, 1.185355, 0.155116, -0.100924), (4605475, 1.222162, 0.155870, -0.110643), (30840679, 1.241320, 0.155996, -0.112344)],
    "USM3D (NASA), finest grid of this family": [(107e6, 1.244303, 0.155715, -0.112043)],
    "rans-warp, coarsest grid of this family (case.toml)": [(1113311, 1.18715, 0.15568, -0.10154)],
}
#: Range of the finest meshes above.
FINE = {"CL": (1.2413, 1.2443), "CD": (0.1554, 0.1560), "CM": (-0.1123, -0.1115)}


def main(argv: list[str]) -> int:
    paths = [a for a in argv if a != "--all"]
    path = Path(paths[0]) if paths else CSV
    print(f"  {'nodes':>11} {'CL':>9} {'CD':>9} {'CM':>9}   HLPW-6 TC1, M 0.2, alpha 10 deg, Re 3.55e6, SA-neg")
    for name, rows in REFERENCE.items():
        print(name)
        for r in rows:
            print(_row(*r))
    print("finest meshes: " + ", ".join(f"{k} {a:g} to {b:g}" for k, (a, b) in FINE.items()))
    if not path.is_file():
        print(f"{path} not found")
        return 1
    print(f"rans-warp, adapted: {path}")
    with open(path, newline="") as f:
        print("\n".join(adapted(list(csv.DictReader(f)), "--all" in argv)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
