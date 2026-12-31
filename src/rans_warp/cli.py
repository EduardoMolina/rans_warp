"""Command-line interface: ``rans-warp <command> ...``.

Commands
--------
``mesh-info FILE``
    Read a mesh (CGNS, SU2, UGRID, ``.meshb`` or VTK) and print its size, markers and the
    orientation/boundary consistency checks.
``convert INPUT OUTPUT``
    Convert a mesh between CGNS (``.cgns``), SU2 (``.su2``), UGRID (``.ugrid``), GMF (``.meshb``) and VTK
    (``.vtu``); with ``--boundary FILE.vtp`` also write the boundary surface. A 2-D SU2
    file becomes one layer of cells with ``--width W``.
``run CASE.toml``
    Run a case file (see :mod:`rans_warp.config.case`); ``--device`` overrides
    the case's device; ``--restart FILE`` continues from a restart file (and
    ``--restart-cfl X`` sets the first CFL number), overriding ``[solver]
    restart`` and ``restart_cfl``.
``adapt CASE.toml``
    Repeat solve, remesh and interpolate for the sizes of section ``[adaptation]``
    (:mod:`rans_warp.adaptation.loop`); ``--resume`` continues an interrupted loop or one with more sizes,
    ``--start FILE`` begins with the last mesh and solution of another loop.
``adjoint CASE.toml``
    Adjoint solves about the converged state of a case and gradients of its
    force coefficients (:mod:`rans_warp.solver.adjoint`, section ``[adjoint]``);
    ``--state FILE`` names another restart file than the one the case writes.
``lfd CASE.toml``
    Response of the force coefficients to small pitch and plunge oscillations about the converged state
    (:mod:`rans_warp.solver.lfd`, section ``[lfd]``); ``--state FILE`` as above.
``gaf CASE.toml``
    Generalized aerodynamic forces of the motions of a structure over frequency (:mod:`rans_warp.aeroelastic.gaf`, section
    ``[aeroelastic]``); ``--state FILE`` as above.
``flutter CASE.toml``
    Flutter and divergence from those forces with the p-k method (:mod:`rans_warp.aeroelastic.flutter`, section ``[flutter]``);
    ``--forces FILE`` names another file than the one of ``rans-warp gaf``. Needs no flow solution.
``design CASE.toml``
    Optimize the shape of the walls of a finished run (:mod:`rans_warp.design`, section ``[design]``);
    ``--state FILE`` as above, ``--start FILE`` continues from the ``<name>_design.json`` of an earlier design run.
``devices``
    List the Warp devices.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

__all__ = ["main"]


def _cmd_mesh_info(args) -> int:
    from rans_warp.io.mesh_io import inspect_mesh, read_mesh

    mesh = read_mesh(args.file, fix=False, device=args.device)
    report = inspect_mesh(mesh, device=args.device)
    print(report.text())
    return 0


def _cmd_convert(args) -> int:
    from rans_warp.io.mesh_io import read_mesh, write_mesh
    from rans_warp.io.pyvista_io import write_boundary

    mesh = read_mesh(args.input, device=args.device, **({} if args.width is None else {"width": args.width}))
    write_mesh(args.output, mesh)
    print(f"wrote {args.output}")
    if args.boundary:
        write_boundary(args.boundary, mesh)
        print(f"wrote {args.boundary}")
    return 0


def _cmd_run(args) -> int:
    from dataclasses import replace

    from rans_warp.config.case import load_case
    from rans_warp.solver.driver import run_case

    from rans_warp.config.case import RestartConfig
    from rans_warp.io.restart import RestartError

    case = load_case(args.case)
    if args.device is not None:
        case = replace(case, device=args.device)
    if args.restart is not None:
        case = replace(case, restart=RestartConfig(Path(args.restart).resolve(), args.restart_cfl))
    elif args.restart_cfl is not None:
        if case.restart is None:
            print("error: --restart-cfl needs --restart or [solver] restart", file=sys.stderr)
            return 2
        case = replace(case, restart=replace(case.restart, cfl=args.restart_cfl))
    try:
        result = run_case(case, verbose=not args.quiet)
    except RestartError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0 if result.solution.converged else 1


def _cmd_adapt(args) -> int:
    from dataclasses import replace

    from rans_warp.adaptation.loop import run_adaptation
    from rans_warp.adaptation.remesher import AdaptationError
    from rans_warp.config.case import load_case
    from rans_warp.io.restart import RestartError

    case = load_case(args.case)
    if args.device is not None:
        case = replace(case, device=args.device)
    try:
        result = run_adaptation(case, resume=args.resume, verbose=not args.quiet, start=args.start)
    except (AdaptationError, RestartError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0 if result.finished else 1


def _cmd_adjoint(args) -> int:
    from dataclasses import replace

    from rans_warp.config.case import CaseError, load_case
    from rans_warp.io.restart import RestartError
    from rans_warp.solver.adjoint import run_adjoint

    try:
        case = load_case(args.case)
        if args.device is not None:
            case = replace(case, device=args.device)
        changes = {k: tuple(v.split(",")) for k, v in (("coefficients", args.coefficients), ("parameters", args.parameters))
                   if v is not None}
        if args.shape:
            changes["shape"] = True
        try:
            case = replace(case, adjoint=replace(case.adjoint, **changes))
        except ValueError as exc:
            raise CaseError(str(exc)) from exc
        result = run_adjoint(case, args.state, verbose=not args.quiet)
    except (CaseError, RestartError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0 if result.converged else 1


def _cmd_lfd(args) -> int:
    from dataclasses import replace

    from rans_warp.config.case import CaseError, load_case
    from rans_warp.io.restart import RestartError
    from rans_warp.solver.lfd import run_lfd

    try:
        case = load_case(args.case)
        if args.device is not None:
            case = replace(case, device=args.device)
        changes = {}
        try:
            if args.frequencies is not None:
                changes["reduced_frequencies"] = tuple(float(v) for v in args.frequencies.split(","))
            if args.modes is not None:
                changes["modes"] = tuple(args.modes.split(","))
            case = replace(case, lfd=replace(case.lfd, **changes))
        except ValueError as exc:
            raise CaseError(str(exc)) from exc
        result = run_lfd(case, args.state, verbose=not args.quiet)
    except (CaseError, RestartError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0 if result.converged else 1


def _cmd_aeroelastic(args) -> int:
    from dataclasses import replace

    from rans_warp.aeroelastic.gaf import run_flutter, run_gaf
    from rans_warp.config.case import CaseError, load_case
    from rans_warp.io.restart import RestartError

    try:
        case = load_case(args.case)
        if args.device is not None:
            case = replace(case, device=args.device)
        if args.command == "gaf":
            return 0 if run_gaf(case, args.state, verbose=not args.quiet)[0].converged else 1
        run_flutter(case, args.forces, verbose=not args.quiet)
    except (CaseError, RestartError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def _cmd_design(args) -> int:
    from dataclasses import replace

    from rans_warp.config.case import CaseError, load_case
    from rans_warp.design.run import run_design
    from rans_warp.io.restart import RestartError

    try:
        case = load_case(args.case)
        if args.device is not None:
            case = replace(case, device=args.device)
        result = run_design(case, args.state, args.start, verbose=not args.quiet)
    except (CaseError, RestartError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0 if result.result.converged else 1


def _cmd_devices(args) -> int:
    from rans_warp.runtime import runtime_info

    print(runtime_info().summary())
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point of the ``rans-warp`` command.

    Parameters
    ----------
    argv : list of str, optional
        Arguments (default: ``sys.argv[1:]``).

    Returns
    -------
    int
        Process exit code.
    """
    parser = argparse.ArgumentParser(prog="rans-warp", description="rans_warp command-line tools")
    parser.add_argument("--device", default=None, help="Warp device (default: Warp's default, or the case's device)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("mesh-info", help="summarize and check a mesh file")
    p.add_argument("file")
    p.set_defaults(func=_cmd_mesh_info)

    p = sub.add_parser("convert", help="convert a mesh between CGNS, SU2, UGRID, GMF (.meshb) and VTK")
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--boundary", help="also write the boundary surface to this .vtp file")
    p.add_argument("--width", type=float, help="span of the layer of cells made from a 2-D SU2 file; its plane becomes x-z")
    p.set_defaults(func=_cmd_convert)

    p = sub.add_parser("run", help="run a case file")
    p.add_argument("case")
    p.add_argument("--quiet", action="store_true", help="no progress output")
    p.add_argument("--restart", metavar="FILE", help="continue from this restart file (overrides [solver] restart)")
    p.add_argument("--restart-cfl", metavar="CFL", type=float,
                   help="CFL number of the first step of a restart (default: the saved one)")
    p.set_defaults(func=_cmd_run)

    p = sub.add_parser("adapt", help="adapt the mesh of a case to its solution")
    p.add_argument("case")
    p.add_argument("--resume", action="store_true", help="continue the loop in the output directory of the case")
    p.add_argument("--start", metavar="FILE", help="begin with the last mesh and solution of another loop, "
                                                   "given by its <name>_adaptation.json")
    p.add_argument("--quiet", action="store_true", help="no progress output")
    p.set_defaults(func=_cmd_adapt)

    p = sub.add_parser("adjoint", help="adjoint solves and gradients of the force coefficients of a finished run")
    p.add_argument("case")
    p.add_argument("--state", metavar="FILE", help="restart file of the converged run (default: the one the case writes)")
    p.add_argument("--coefficients", metavar="C1,C2", help="overrides [adjoint] coefficients")
    p.add_argument("--parameters", metavar="P1,P2", help="overrides [adjoint] parameters")
    p.add_argument("--shape", action="store_true", help="gradients with respect to the wall shape too ([adjoint] shape)")
    p.add_argument("--quiet", action="store_true", help="no progress output")
    p.set_defaults(func=_cmd_adjoint)

    p = sub.add_parser("lfd", help="response to small harmonic oscillations about the state of a finished run")
    p.add_argument("case")
    p.add_argument("--state", metavar="FILE", help="restart file of the converged run (default: the one the case writes)")
    p.add_argument("--frequencies", metavar="K1,K2", help="overrides [lfd] reduced_frequencies")
    p.add_argument("--modes", metavar="M1,M2", help="overrides [lfd] modes")
    p.add_argument("--quiet", action="store_true", help="no progress output")
    p.set_defaults(func=_cmd_lfd)

    p = sub.add_parser("gaf", help="generalized aerodynamic forces of the motions of a structure about the state of a finished run")
    p.add_argument("case")
    p.add_argument("--state", metavar="FILE", help="restart file of the converged run (default: the one the case writes)")
    p.add_argument("--quiet", action="store_true", help="no progress output")
    p.set_defaults(func=_cmd_aeroelastic)

    p = sub.add_parser("flutter", help="flutter and divergence from generalized aerodynamic forces (p-k method)")
    p.add_argument("case")
    p.add_argument("--forces", metavar="FILE", help="generalized forces (default: the file rans-warp gaf writes for the case)")
    p.add_argument("--quiet", action="store_true", help="no output but the files")
    p.set_defaults(func=_cmd_aeroelastic)

    p = sub.add_parser("design", help="optimize the wall shape of a finished run")
    p.add_argument("case")
    p.add_argument("--state", metavar="FILE", help="restart file of the converged run (default: the one the case writes)")
    p.add_argument("--start", metavar="FILE", help="continue from the <name>_design.json of an earlier design run")
    p.add_argument("--quiet", action="store_true", help="no progress output")
    p.set_defaults(func=_cmd_design)

    p = sub.add_parser("devices", help="list Warp devices")
    p.set_defaults(func=_cmd_devices)

    args = parser.parse_args(argv)
    from rans_warp.runtime import initialize

    initialize()
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
