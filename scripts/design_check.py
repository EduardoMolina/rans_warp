"""Exit gate of milestone M14: total gradients of a design problem against converged flows of nearby designs.

Reads a case with a ``[design]`` section and its finished run, goes to a design away from the undeformed shape, and
compares the gradients of the objective and of every constrained force coefficient with central differences
``(C(d + h v) - C(d - h v)) / 2h`` of converged flows. The directions ``v`` are single design variables or random combinations of all
of them. Steps are in scaled variables (1 is the limit of a variable). The Taylor remainder
``|C(d + h v) - C(d) - h dC/dv|`` falls with ``h**2`` if the gradient is right.

The residual is only piecewise smooth (switches in tau, the shock sensor and the far-field flux). If a cell switches within
``h`` of the design, the central difference averages two slopes and disagrees however well the flows converge. Smaller
steps, together with a small ``--flow-tol``, tell this from a wrong gradient.

Usage::

    python scripts/design_check.py cases/naca0012/case.toml --variables alpha,shape_4_0_1 --random 1
    python scripts/design_check.py CASE --design output/NAME_design.json --random 2 --steps 1e-5,5e-6
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from rans_warp.config.case import CaseError, load_case
from rans_warp.design.problem import DesignProblem
from rans_warp.design.sqp import EvaluationError
from rans_warp.io.mesh_io import read_mesh
from rans_warp.io.restart import RestartError
from rans_warp.mesh.ordering import rcm_order, renumber_nodes
from rans_warp.runtime import initialize
from rans_warp.solver.driver import build_discretization, build_distributed_discretization, load_restart


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("case", type=Path)
    ap.add_argument("--state", type=Path, default=None, help="restart file of the undeformed shape (default: the case's)")
    ap.add_argument("--design", type=Path, default=None, help="<name>_design.json of the design to check")
    ap.add_argument("--offset", type=float, default=0.05,
                    help="without --design: random design with scaled variables up to this size (default 0.05)")
    ap.add_argument("--variables", default="", metavar="V1,V2", help="single design variables to check")
    ap.add_argument("--random", type=int, default=2, metavar="N", help="random directions to check (default 2)")
    ap.add_argument("--steps", default="2e-5,1e-5", metavar="H1,H2")
    ap.add_argument("--tol", type=float, default=1e-4, help="largest relative difference at the smallest step (default 1e-4)")
    ap.add_argument("--flow-tol", type=float, default=1e-12,
                    help="residual of the flows, relative to the first; round-off may stop them earlier (default 1e-12)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    initialize()
    try:
        return check(args, ap)
    except EvaluationError as exc:
        print(f"\nFAILED: {exc}")
        return 1


def check(args, ap) -> int:
    log = lambda s: print(s, flush=True)  # noqa: E731
    try:
        case = load_case(args.case)
        if case.design is None:
            raise CaseError("the case has no [design] section")
        case = replace(case, device=args.device or case.device, design=replace(case.design, flow_tol=args.flow_tol))
        mesh = read_mesh(case.mesh.file, fix=case.mesh.fix, device=case.device)
        if case.mesh.reorder == "rcm":
            mesh = renumber_nodes(mesh, rcm_order(mesh))
        build = build_distributed_discretization if case.parallel.partitions > 1 else build_discretization
        X, start, _ = load_restart(args.state or case.output.restart_file, build(case, mesh), case.flow.equations)
    except (CaseError, RestartError) as exc:
        print(f"error: {exc}")
        return 2
    problem = DesignProblem(case, mesh, X.numpy(), start.initial_residual, log)
    rng = np.random.default_rng(args.seed)
    n = len(problem.names)
    if args.design is not None:
        saved = json.loads(args.design.read_text())["design"]["variables"]
        s = np.array([saved[k] for k in problem.names]) / problem.scale
    else:
        s = problem.scaled_start + args.offset * rng.uniform(-1.0, 1.0, n)
    wanted = [v for v in args.variables.split(",") if v]
    if set(wanted) - set(problem.names):
        ap.error(f"unknown variables {sorted(set(wanted) - set(problem.names))}; choose from {problem.names}")
    directions = [(v, np.eye(n)[problem.names.index(v)]) for v in wanted]
    directions += [(f"random {i + 1}", rng.uniform(-1.0, 1.0, n)) for i in range(args.random)]
    steps = sorted((abs(float(h)) for h in args.steps.split(",")), reverse=True)
    names = problem.coefficients

    base = problem.flow(s * problem.scale)
    log(f"design: {base.method}, residual {base.residual:.1e}, " + ", ".join(f"{k} = {base.values[k]:.10g}" for k in names))
    grad = problem.gradients(base, names)  # the design is the first guess of all flows from here on
    table = []
    for label, v in directions:
        for h in steps:
            C = {}
            for sign in (1, -1):
                p = problem.flow((s + sign * h * v) * problem.scale)
                C[sign] = p.values
                log(f"{label} {sign * h:+g}: {p.method}, residual {p.residual:.1e}")
            for k in names:
                g = float(grad[k] @ (v * problem.scale))
                fd = (C[1][k] - C[-1][k]) / (2.0 * h)
                table.append((k, label, h, g, fd, abs(g - fd) / abs(fd), abs(C[1][k] - base.values[k] - h * g)))
    log("\n| coefficient | direction | step | adjoint | converged flows | relative difference | Taylor remainder |")
    log("|" + " --- |" * 7)
    for k, label, h, g, fd, e, t in table:
        log(f"| {k} | {label} | {h:g} | {g:.9g} | {fd:.9g} | {e:.1e} | {t:.2e} |")
    ok = all(r[5] <= args.tol for r in table if r[2] == steps[-1])
    log(f"\n{'passed' if ok else 'FAILED'} (tolerance {args.tol:g} at the smallest step)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
