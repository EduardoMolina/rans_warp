"""Command-line interface: ``rans-warp <command> ...``.

Commands
--------
``mesh-info FILE``
    Read a mesh (CGNS, SU2 or VTK) and print its size, markers and the
    orientation/boundary consistency checks.
``convert INPUT OUTPUT``
    Convert a mesh between CGNS (``.cgns``), SU2 (``.su2``) and VTK
    (``.vtu``); with ``--boundary FILE.vtp`` also write the boundary surface.
``run CASE.toml``
    Run a case file (see :mod:`rans_warp.config.case`); ``--device`` overrides
    the case's device.
``devices``
    List the Warp devices.
"""

from __future__ import annotations

import argparse
import sys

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

    mesh = read_mesh(args.input, device=args.device)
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

    case = load_case(args.case)
    if args.device is not None:
        case = replace(case, device=args.device)
    result = run_case(case, verbose=not args.quiet)
    return 0 if result.solution.converged else 1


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

    p = sub.add_parser("convert", help="convert a mesh between CGNS, SU2 and VTK")
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--boundary", help="also write the boundary surface to this .vtp file")
    p.set_defaults(func=_cmd_convert)

    p = sub.add_parser("run", help="run a case file")
    p.add_argument("case")
    p.add_argument("--quiet", action="store_true", help="no progress output")
    p.set_defaults(func=_cmd_run)

    p = sub.add_parser("devices", help="list Warp devices")
    p.set_defaults(func=_cmd_devices)

    args = parser.parse_args(argv)
    from rans_warp.runtime import initialize

    initialize()
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
