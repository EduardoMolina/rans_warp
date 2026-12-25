#!/usr/bin/env python
"""Flutter boundary of the AGARD wing 445.6 against the experiment (gate of milestone M16).

For every Mach number of the experiment (weakened model 3 in air, cases/agard445/experiment.json): steady inviscid flow,
generalized forces of the structural modes from the linearized solver, and the p-k flutter point at the density of the test.
The speed index is V / (b_s omega_alpha sqrt(mu)) with half the root chord b_s and the measured torsion frequency.

    python scripts/agard_445_6.py [--mach 0.678,0.901] [--around 80 --layers 24 --span 16 --beyond 10] [--device cuda:0]

Finished parts are kept in --out and used again; --fresh repeats them. The options of the flow are those of
cases/agard445/case.toml. The reduced frequencies are 0, 0.5, 1, 1.5 and 2 times that of the flutter point of the test, and in
supersonic flow also 3, 4 and 6 times, for the second bending mode. A flutter point beyond them, or a steady flow that did not
converge, is a failure.
"""

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from rans_warp.aeroelastic.flutter import flutter_sweep
from rans_warp.aeroelastic.gaf import load_gaf, run_gaf
from rans_warp.aeroelastic.structure import StructuralModel, load_structure
from rans_warp.config.case import load_case
from rans_warp.io.mesh_io import read_mesh, write_mesh
from rans_warp.mesh.ordering import rcm_order, renumber_nodes
from rans_warp.mesh.wing import WingPlanform, wing_mesh
from rans_warp.solver.driver import run_case

CASE = Path(__file__).resolve().parents[1] / "cases" / "agard445"
#: Frequencies calculated with the finite-element model of the report.
CALCULATED = (9.5992, 38.1650, 48.3482, 91.5448, 118.1132)


def make_grid(data: dict, args) -> "UnstructuredMesh":  # noqa: F821
    """The grid, in root chords."""
    c = data["root_chord_in"]
    plan = WingPlanform(1.0, data["tip_chord_in"] / c, data["semispan_in"] / c, data["tip_leading_edge_in"] / c)
    x, z = np.array(data["airfoil"]).T
    return wing_mesh(plan, x, z, data["nose_radius"], args.around, args.layers, args.span, args.beyond, args.interior,
                     args.tip_step, args.far)


def flutter_point(structure, gaf, data: dict, mass_ratio: float) -> dict:
    """Speed index and frequency ratio of the lowest flutter point at the density of a mass ratio."""
    bs, bt, span = 0.5 * data["root_chord_in"], 0.5 * data["tip_chord_in"], data["semispan_in"]
    volume = np.pi / 3.0 * span * (bs * bs + bs * bt + bt * bt)
    density = data["panel_mass_slug"] / 12.0 / (mass_ratio * volume)  # lbf s2/in4
    wa = data["torsion_frequency_rad_s"]
    q = 0.5 * density * (np.linspace(0.05, 1.2, 116) * bs * wa * np.sqrt(mass_ratio)) ** 2
    sweep = flutter_sweep(structure, gaf.reduced_frequencies, gaf.matrices, gaf.length, q, density=density)
    out = {"warnings": sweep.warnings}
    if sweep.flutter:
        p = sweep.flutter[0]
        out |= {"speed_index": p.velocity / (bs * wa * np.sqrt(mass_ratio)), "frequency_ratio": p.omega / wa, "mode": p.mode,
                "reduced_frequency": p.reduced_frequency, "roots": {}}
        for p in sweep.flutter:  # the first point of every root
            out["roots"].setdefault(p.mode, {"speed_index": p.velocity / (bs * wa * np.sqrt(mass_ratio)),
                                             "frequency_ratio": p.omega / wa, "reduced_frequency": p.reduced_frequency})
    return out


def variant(structure: StructuralModel, n: int, frequencies=None, damping: float = 0.0) -> StructuralModel:
    """The first modes of the structure, with other frequencies or a structural damping (fraction of the critical one)."""
    w = 2.0 * np.pi * np.array(frequencies[:n]) if frequencies else np.sqrt(np.diag(structure.stiffness)[:n])
    return StructuralModel(structure.names[:n], structure.shapes[:n], np.eye(n), np.diag(2.0 * damping * w), np.diag(w**2),
                           structure.points)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mach", help="comma-separated Mach numbers of the experiment (default: all)")
    ap.add_argument("--around", type=int, default=80, help="cells around the section")
    ap.add_argument("--layers", type=int, default=24, help="cells away from the wing")
    ap.add_argument("--span", type=int, default=16, help="cells along the span")
    ap.add_argument("--beyond", type=int, default=10, help="cells from the tip to the far field")
    ap.add_argument("--interior", type=int, default=2, help="cells across the tip")
    ap.add_argument("--tip-step", type=float, default=0.02, help="span of the cells at the tip in root chords")
    ap.add_argument("--far", type=float, default=15.0, help="distance of the far field in root chords")
    ap.add_argument("--out", type=Path, default=CASE / "output")
    ap.add_argument("--device")
    ap.add_argument("--grid-only", action="store_true", help="write the grid of cases/agard445/case.toml and stop")
    ap.add_argument("--rel-tol", type=float, help="residual of the steady flows relative to the initial one (default: that of the case). "
                    "On the default grid Newton's method stalls near 1e-5 at Mach 0.499 and 1.072")
    ap.add_argument("--fresh", action="store_true", help="repeat finished parts")
    ap.add_argument("--verbose", action="store_true", help="print every linear solve")
    ap.add_argument("--tolerance", type=float, help="fail if a subsonic speed index is off by more than this fraction")
    args = ap.parse_args(argv)
    data = json.loads((CASE / "experiment.json").read_text())
    case = load_case(CASE / "case.toml")
    if args.grid_only:
        mesh = make_grid(data, args)
        write_mesh(case.mesh.file, mesh)
        print(f"{case.mesh.file}: {mesh.n_nodes} nodes")
        return 0
    if args.rel_tol is not None:
        case = replace(case, solver=replace(case.solver, rel_tol=args.rel_tol))
    args.out.mkdir(parents=True, exist_ok=True)
    name = f"grid_{args.around}x{args.layers}x{args.span}+{args.beyond}"
    grid = args.out / f"{name}.su2"
    if args.fresh or not grid.exists():
        write_mesh(grid, make_grid(data, args))
    case = replace(case, mesh=replace(case.mesh, file=grid), device=args.device or case.device)
    wanted = [float(m) for m in args.mach.split(",")] if args.mach else [r[0] for r in data["flutter"]]
    structure, rows, results = load_structure(case.aeroelastic.structure), [], []
    mesh, ok = read_mesh(grid, device=case.device), True
    if case.mesh.reorder == "rcm":
        mesh = renumber_nodes(mesh, rcm_order(mesh))
    print(f"{grid}: {mesh.n_nodes} nodes")
    for mach, mu, omega, speed, _, index in data["flutter"]:
        if not any(abs(mach - w) < 1e-6 for w in wanted):
            continue
        k = omega * data["root_chord_in"] / 12.0 / (2.0 * speed)
        # in supersonic flow the second bending mode, at four times the reduced frequency of the first, loses its damping too
        factors = np.array([0.0, 0.5, 1.0, 1.5, 2.0] + ([3.0, 4.0, 6.0] if mach > 1.0 else []))
        run = replace(case, flow=replace(case.flow, mach=mach),
                      aeroelastic=replace(case.aeroelastic, reduced_frequencies=tuple(np.round(k * factors, 3))),
                      output=replace(case.output, directory=args.out, name=f"{name}_M{mach:.3f}"))
        path = args.out / f"{run.output.name}_gaf.json"
        t0 = time.perf_counter()
        summary = args.out / f"{run.output.name}_summary.json"
        done = not args.fresh and summary.exists() and json.loads(summary.read_text())["converged"]
        if not done or not path.exists() or len(load_gaf(path).reduced_frequencies) < len(factors):
            if not done:
                res = run_case(run, mesh=mesh, verbose=args.verbose)
                print(f"M {mach}: steady flow {'converged' if res.solution.converged else 'NOT converged'}, "
                      f"{time.perf_counter() - t0:.0f} s", flush=True)
                if not res.solution.converged:  # a linearization about it means nothing
                    ok = False
                    rows.append(f"| {mach} | {index:.4f} | steady flow not converged | | {omega / data['torsion_frequency_rad_s']:.4f} | | | |")
                    continue
            t0 = time.perf_counter()
            run_gaf(run, mesh=mesh, verbose=args.verbose)
            print(f"M {mach}: generalized forces, {time.perf_counter() - t0:.0f} s", flush=True)
        gaf = load_gaf(path)
        ok = ok and gaf.converged
        r = flutter_point(structure, gaf, data, mu)
        others = {"calculated frequencies": flutter_point(variant(structure, 5, CALCULATED), gaf, data, mu),
                  "1 % damping": flutter_point(variant(structure, 5, None, 0.01), gaf, data, mu)}
        for n in (2, 4):
            part = replace(gaf, modes=gaf.modes[:n], matrices=gaf.matrices[:, :n, :n])
            others[f"{n} modes"] = flutter_point(variant(structure, n), part, data, mu)
        results.append({"mach": mach, "experiment": {"speed_index": index, "frequency_ratio": omega / data["torsion_frequency_rad_s"]},
                        "computed": r, "variants": others})
        for w in r["warnings"]:
            if "flutter point" not in w:
                continue  # high modes at low speeds are always above the computed frequencies
            print(f"M {mach}: warning: {w}")
        if "speed_index" not in r:
            ok = False
            rows.append(f"| {mach} | {index:.4f} | none | | {omega / data['torsion_frequency_rad_s']:.4f} | | | |")
            continue
        if r["reduced_frequency"] > gaf.reduced_frequencies[-1]:
            ok = False  # forces held beyond the last computed frequency say nothing about damping
        error = r["speed_index"] / index - 1.0
        if args.tolerance is not None and mach < 1.0 and abs(error) > args.tolerance:
            ok = False
        rows.append(f"| {mach} | {index:.4f} | {r['speed_index']:.4f} ({r['mode']}) | {100 * error:+.1f} % | "
                    f"{omega / data['torsion_frequency_rad_s']:.4f} | {r['frequency_ratio']:.4f} | {r['reduced_frequency']:.3f} | "
                    + "".join(f"root of {m}: {v['speed_index']:.4f}, " for m, v in r["roots"].items() if m != r["mode"])
                    + ", ".join(f"{k}: {v.get('speed_index', float('nan')):.4f}" for k, v in others.items()) + " |")
    (args.out / f"{name}_flutter.json").write_text(json.dumps(results, indent=1))
    print("\n| M | speed index, test | computed | difference | frequency ratio, test | computed | k | speed index of other roots and variants |")
    print("|" + " --- |" * 8)
    print("\n".join(rows))
    if ok and args.tolerance is None:
        print("completed; the differences from the test were not judged (no --tolerance)")
    else:
        print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
