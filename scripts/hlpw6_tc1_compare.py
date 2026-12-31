"""Forces of the adapted HLPW-6 test case 1 next to the workshop's results at the same angle of attack, on one screen.

Usage::

    python scripts/hlpw6_tc1_compare.py [cases/HLPW6-TC1/output/adapted/tc1_a10_adaptation.csv] [--all]

Of the adapted meshes the last one of each size is shown, with the change of the drag from the mesh before; ``--all`` shows every mesh.
The angle is that of the ``_adaptation.json`` file next to the table; 10 degrees without it.

The published results are preliminary submissions to the workshop with the model SA-neg, from
https://github.com/High-Lift-Prediction-Workshop/HLPW6-TC1 (files ``gridconvergence_FM.dat`` and ``FM.dat`` of 2026-12-30):
022_TC1_R_01 (HEMLAB, refine with the Hessian of the Mach number, the last of up to four meshes of each size), 019_TC1_R_03 (CODA,
adapted with an adjoint, number of unknowns), 016_TC1_R_03 (FUN3D) and 005_TC1_R_01 (USM3D, cell centered: nodes of the same grid).
"""

from __future__ import annotations

import csv
import json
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
#: Range of the finest meshes above, 10 degrees.
FINE = {"CL": (1.2413, 1.2443), "CD": (0.1554, 0.1560), "CM": (-0.1123, -0.1115)}


#: Angle: the same at higher angles, up to three grids per code. CODA swept the angle up from 15 degrees, each from the solution before.
#: From 25 degrees on the codes find different flows, also on their finest grids.
HIGHER = {
    15: {"CODA": [(7078536, 1.556123, 0.215715, -0.081992)],
         "FUN3D": [(1113311, 1.482223, 0.215200, -0.068223), (4605475, 1.528768, 0.216285, -0.079857), (30840679, 1.553102, 0.216072, -0.082765)],
         "USM3D": [(107e6, 1.557417, 0.215932, -0.082113)]},
    20: {"HEMLAB": [(8542974, 1.853542, 0.289864, -0.067215), (20701528, 1.860311, 0.291046, -0.068874), (40397673, 1.862406, 0.291423, -0.069390)],
         "CODA": [(6955455, 1.865121, 0.292103, -0.070236)],
         "FUN3D": [(1113311, 1.784233, 0.293553, -0.052177), (4605475, 1.831700, 0.293193, -0.065260), (30840679, 1.861193, 0.292656, -0.069767)],
         "USM3D": [(107e6, 1.866861, 0.292238, -0.070551)]},
    25: {"HEMLAB": [(8519743, 1.910260, 0.387654, -0.007122), (20651729, 1.913899, 0.388256, -0.007767), (40294386, 1.914954, 0.388688, -0.008036)],
         "CODA": [(6988073, 2.137863, 0.375494, -0.058578)],
         "FUN3D": [(1113311, 1.865521, 0.395218, -0.001349), (4605475, 2.100502, 0.377736, -0.051275), (30840679, 2.132684, 0.376300, -0.057745)],
         "USM3D": [(107e6, 2.140028, 0.375937, -0.059671)]},
    30: {"FUN3D": [(1113311, 1.948911, 0.482651, 0.028196), (4605475, 1.986488, 0.478359, -0.025100), (30840679, 1.948066, 0.473654, 0.027683)],
         "USM3D": [(107e6, 2.091493, 0.468836, 0.017038)]},
    35: {"FUN3D": [(1113311, 1.801769, 0.586069, 0.122608), (4605475, 1.774054, 0.591872, 0.117566), (30840679, 1.675863, 0.597451, 0.100660)],
         "USM3D": [(107e6, 1.646810, 0.608433, 0.093271)]},
}


def references(alpha: float) -> dict[str, list[tuple]]:
    """Published results at an angle; empty if there are none."""
    if alpha == 10.0:
        return REFERENCE
    return {next(name for name in REFERENCE if name.startswith(code)): rows for code, rows in HIGHER.get(alpha, {}).items()}


def main(argv: list[str]) -> int:
    paths = [a for a in argv if a != "--all"]
    path = Path(paths[0]) if paths else CSV
    state = path.with_suffix(".json")
    alpha = json.loads(state.read_text())["flow"]["alpha"] if state.is_file() else 10.0
    print(f"  {'nodes':>11} {'CL':>9} {'CD':>9} {'CM':>9}   HLPW-6 TC1, M 0.2, alpha {alpha:g} deg, Re 3.55e6, SA-neg")
    for name, rows in references(alpha).items():
        print(name)
        for r in rows:
            print(_row(*r))
    if alpha == 10.0:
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
