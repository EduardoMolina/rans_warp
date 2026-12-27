"""Exit gate of milestone M15: the linearized frequency domain against steady derivatives and time integration.

Starts from a finished run, removes what is left of its residual with Newton steps, and checks the modes of ``[lfd]``:

* at zero frequency, pitch of the whole mesh against the derivative in the angle of attack, which does not
  use the derivatives in the mesh (skipped with deforming meshes, where the two problems differ);
* at each frequency, the amplitude and phase of the coefficients against the first harmonic of a BDF2 integration
  of the same motion with a small amplitude, started from the steady flow.

The time integration has an error of second order in the time step. The comparison that decides removes it: there the linearized
solution uses the factor that BDF2 puts in place of i omega (``rans_warp.solver.bdf2.bdf2_symbol``). What is left comes from the
amplitude and from the initial transient, which the change of the harmonic over the last period estimates. The difference
from the response at i omega is the error of the time step itself.

For large cases, ``--from-lfd N`` replaces the periods by N time steps that start from the two states the linearized solution
predicts. If the prediction is right the integration stays on it, so there is no transient to wait for; the check is the
largest difference of any coefficient from its prediction at any step, relative to its amplitude.

A time step whose residual stalls (SA without ft2 has steps in its residual) is accepted below ``--stall-tol`` times its first
residual, and reported. The comparison with the linearized solution then decides.

Usage::

    python scripts/lfd_check.py cases/naca0012/case.toml --frequencies 0.1 --periods 9 --steps 12
    python scripts/lfd_check.py cases/onera_m6/turb_hexa.toml --frequencies 0.1 --steps 12 --from-lfd 12
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from rans_warp.config.case import CaseError, load_case
from rans_warp.io.mesh_io import read_mesh
from rans_warp.io.restart import RestartError
from rans_warp.mesh.ordering import rcm_order, renumber_nodes
from rans_warp.mesh.wall_distance import wall_distance
from rans_warp.post.forces import force_coefficients
from rans_warp.runtime import initialize
from rans_warp.solver.adjoint import flow_partials
from rans_warp.solver.bdf2 import bdf2_symbol, harmonic, solve_bdf2
from rans_warp.solver.driver import build_discretization, build_distributed_discretization, load_restart
from rans_warp.solver.lfd import HarmonicFlow, angular_frequency, mesh_mode
from rans_warp.solver.linearized import LinearizedSettings
from rans_warp.solver.newton import nodal_vector, solve_newton


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("case", type=Path)
    ap.add_argument("--state", type=Path, default=None, help="restart file of a converged run (default: the case's)")
    ap.add_argument("--frequencies", default=None, metavar="K1,K2", help="reduced frequencies (default: the case's, not zero)")
    ap.add_argument("--modes", default=None, metavar="M1,M2", help="default: the case's")
    ap.add_argument("--periods", type=int, default=4)
    ap.add_argument("--steps", type=int, default=24, help="time steps per period")
    ap.add_argument("--from-lfd", type=int, default=0, metavar="N", help="N steps from the predicted states instead")
    ap.add_argument("--skip-steady", action="store_true", help="no check at zero frequency")
    ap.add_argument("--amplitude", type=float, default=1e-5, help="radians or reference lengths (default 1e-5)")
    ap.add_argument("--drop", type=float, default=1e-12,
                    help="residual of the steady state, relative to the start; round-off may stop it earlier (default 1e-12)")
    ap.add_argument("--tol", type=float, default=1e-3, help="largest relative difference accepted (default 1e-3)")
    ap.add_argument("--stall-tol", type=float, default=1e-3,
                    help="accept a stalled time step if its residual has fallen by this factor (default 1e-3)")
    ap.add_argument("--partitions", type=int, default=None, help="default: the case's")
    ap.add_argument("--device", default=None)
    ap.add_argument("--json", type=Path, default=None, help="write the histories and results here")
    args = ap.parse_args(argv)
    initialize()
    try:
        case = load_case(args.case)
        changes = {}
        if args.modes:
            changes["modes"] = tuple(args.modes.split(","))
        if args.frequencies:
            changes["reduced_frequencies"] = tuple(float(v) for v in args.frequencies.split(","))
        case = replace(case, lfd=replace(case.lfd, **changes))
        if args.device:
            case = replace(case, device=args.device)
        if args.partitions:
            case = replace(case, parallel=replace(case.parallel, partitions=args.partitions))
        mesh = read_mesh(case.mesh.file, fix=case.mesh.fix, device=case.device)
        if case.mesh.reorder == "rcm":
            mesh = renumber_nodes(mesh, rcm_order(mesh))
        build = build_distributed_discretization if case.parallel.partitions > 1 else build_discretization
        disc = build(case, mesh)
        X, start, _ = load_restart(args.state or case.output.restart_file, disc, case.flow.equations)
    except (CaseError, RestartError, ValueError) as exc:
        print(f"error: {exc}")
        return 2
    cfg, ref = case.lfd, case.reference
    log = lambda s: print(s, flush=True)  # noqa: E731
    st = LinearizedSettings(linear_tol=1e-5, linear_restart=cfg.linear_restart, linear_maxiter=cfg.linear_maxiter,
                            preconditioner=cfg.preconditioner, ilu_fill=cfg.ilu_fill, ilu_precision=cfg.ilu_precision,
                            turbulence_scale=case.solver.turbulence_scale, schwarz_overlap=case.solver.schwarz_overlap)
    log("steady state")
    base = solve_newton(disc, X.numpy(), args.drop * start.initial_residual, st, log=log)
    X, problems, notes = nodal_vector(disc, base.U), [], []
    if not base.converged:
        problems.append("steady state not converged")
    names = list(cfg.coefficients)
    t0 = time.perf_counter()
    flow = HarmonicFlow(disc, X, names, ref, replace(st, linear_tol=cfg.linear_tol), cfg.shift)
    modes = {m: mesh_mode(m, disc, ref, cfg.pitch_center, cfg.mesh_motion) for m in cfg.modes}
    log(f"linearization: {time.perf_counter() - t0:.0f} s")
    report = {"steady": [], "frequencies": [], "histories": {}}

    def solve(mode, s, label, guess=None):
        r = flow.response(mode, s, guess)
        log(f"  {label}: {'converged' if r.linear.converged else 'NOT converged'}, {r.linear.iterations} vectors, {r.seconds:.0f} s")
        if not r.linear.converged:
            problems.append(f"{mode.name}: linear solve ({label}) not converged")
        return r

    def compare(e, what):
        if not e <= args.tol:
            problems.append(f"{what} differs by {e:.1e}")

    if "pitch" in modes and cfg.mesh_motion == "rigid" and not args.skip_steady:
        log("zero frequency")
        r = solve(modes["pitch"], 0.0, "pitch")
        wd = disc.wall_distance if getattr(disc, "turbulent", False) else None
        dR, dC = flow_partials(case, mesh, base.U, ["alpha"], names, wd)
        x, lin = flow.solver.solve(0.0, -dR["alpha"])
        if not lin.converged:
            problems.append("derivative in alpha: linear solve not converged")
        log("\n| coefficient | pitch at zero frequency | derivative in alpha | relative difference |\n|" + " --- |" * 4)
        for c in names:
            a, b = r.coefficients[c].real, np.degrees(dC[c]["alpha"] + np.sum(flow.state_derivatives[c] * x.real))
            e = abs(a - b) / abs(b)
            compare(e, f"{c} at zero frequency")
            report["steady"].append([c, a, b, e])
            log(f"| {c} | {a:.9g} | {b:.9g} | {e:.1e} |")
        log("")
    table, tracked, deforming = [], [], cfg.mesh_motion != "rigid" and getattr(disc, "turbulent", False)
    for m, mode in modes.items():
        for k in (k for k in cfg.reduced_frequencies if k > 0.0):
            omega = angular_frequency(k, case.flow.mach, ref.length)
            dt = 2.0 * np.pi / omega / args.steps
            log(f"{m}, k = {k:g}")
            exact = solve(mode, 1j * omega, "i omega")
            same = solve(mode, bdf2_symbol(omega, dt), "BDF2 factor", exact.field)
            fl = args.from_lfd > 0  # the motion has always been there, instead of starting at t = 0

            def phase(t, w=omega, fl=fl):
                return args.amplitude * np.sin(w * (t if fl else max(t, 0.0)))

            if m == "pitch" and cfg.mesh_motion == "rigid":  # a rotation, not its linearization
                c0 = np.asarray(ref.moment_center if cfg.pitch_center is None else cfg.pitch_center)

                def motion(t, x=mesh.coords, c0=c0, phase=phase):
                    a = phase(t)
                    Q = np.array([[np.cos(a), 0.0, np.sin(a)], [0.0, 1.0, 0.0], [-np.sin(a), 0.0, np.cos(a)]])
                    return (np.asarray(x) - c0) @ Q.T + c0
            else:
                def motion(t, x=mesh.coords, d=mode.displacement, phase=phase):
                    return x + phase(t) * d

            def center(t, c=mode.center, phase=phase):
                return np.asarray(ref.moment_center) + phase(t) * c

            def predicted(v, t, w=omega):
                return args.amplitude * (v * np.exp(1j * w * t)).imag

            walls = [w for w in getattr(disc, "wall_markers", []) if mesh.marker_face_counts().get(w, 0)]
            t0 = time.perf_counter()
            U0, U1 = (base.U + predicted(same.field, t) if fl else base.U for t in (-dt, 0.0))
            run = solve_bdf2(disc, U1, motion, dt, args.from_lfd or args.periods * args.steps, replace(st, linear_tol=1e-4),
                             ref, center, U0, tol=1e-6, atol=1e-7 * args.amplitude * start.initial_residual,
                             stall_tol=args.stall_tol, log=log,
                             wall_distance=(lambda x: wall_distance(replace(mesh, coords=x), walls, case.device))
                             if deforming else None)
            log(f"  BDF2: {run.iterations} iterations, {run.factorizations} factorizations, {time.perf_counter() - t0:.0f} s")
            if run.stalled:
                notes.append(f"{m}, k = {k:g}: {len(run.stalled)} of {len(run.times)} time steps stalled, "
                             f"at {max(run.stalled.values()):.1e} of their first residual or less")
            if not run.converged:
                problems.append(f"{m}, k = {k:g}: time step {len(run.times)} not converged")
            report["histories"][f"{m}_{k:g}"] = {"omega_t": list(omega * run.times),
                                                 **{c: list(run.coefficient(c)) for c in names}}
            if fl:
                C0 = force_coefficients(disc, X, ref).as_dict()
                for c in names:
                    d = run.coefficient(c) - C0[c] - predicted(same.coefficients[c], run.times)
                    e = float(np.abs(d).max() / (args.amplitude * abs(same.coefficients[c])))
                    tracked.append([m, k, c, abs(same.coefficients[c]), float(np.degrees(np.angle(same.coefficients[c]))), e,
                                    abs(exact.coefficients[c]), float(np.degrees(np.angle(exact.coefficients[c])))])
                    compare(e, f"{m}, k = {k:g}: {c}")
                continue
            n = args.steps
            if len(run.times) < args.periods * n:
                continue
            for c in names:
                # the motion is sin(omega t): -i e^(i omega t)
                h = [harmonic(run.coefficient(c)[a:b], omega * run.times[a:b]) / (-1j * args.amplitude)
                     for a, b in ((-n, None), (-2 * n, -n)) if args.periods * n >= -a]
                size = abs(h[0])
                table.append((m, k, c, same.coefficients[c], h[0], abs(same.coefficients[c] - h[0]) / size,
                              abs(h[0] - h[-1]) / size, exact.coefficients[c], abs(exact.coefficients[c] - h[0]) / size))
    if table:
        def z(v):
            return f"{abs(v):.6g}, {np.degrees(np.angle(v)):.3f}"

        log("\n| mode | k | coefficient | LFD with the BDF2 factor | BDF2 | relative difference | change over the last period | "
            "LFD at i omega | relative difference |\n|" + " --- |" * 9)
        for m, k, c, a, b, e, per, x, ex in table:
            log(f"| {m} | {k:g} | {c} | {z(a)} | {z(b)} | {e:.1e} | {per:.1e} | {z(x)} | {ex:.1e} |")
            compare(e, f"{m}, k = {k:g}: {c}")
            report["frequencies"].append([m, k, c, *([v.real, v.imag] for v in (a, b)), e, per, [x.real, x.imag], ex])
        log("magnitude, phase in degrees ahead of the motion")
    if tracked:
        steps_done = " to ".join(map(str, sorted({len(h["omega_t"]) for h in report["histories"].values()})))
        log(f"\n| mode | k | coefficient | LFD with the BDF2 factor | largest difference in {steps_done} BDF2 steps | "
            "LFD at i omega |\n|" + " --- |" * 6)
        for m, k, c, a, pa, e, b, pb in tracked:
            log(f"| {m} | {k:g} | {c} | {a:.6g}, {pa:.3f} | {e:.1e} | {b:.6g}, {pb:.3f} |")
        log("magnitude, phase in degrees ahead of the motion; differences relative to the magnitude")
        report["tracked"] = tracked
    if args.json:
        args.json.write_text(json.dumps({**report, "passed": not problems, "problems": problems, "notes": notes}, indent=1))
    log("")
    for note in notes:
        log(note)
    log(f"FAILED: {'; '.join(problems)} (tolerance {args.tol:g})" if problems else f"passed (tolerance {args.tol:g})")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
