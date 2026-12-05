"""Compare the preconditioners of the Newton linear systems (milestone M4).

Two studies, written to ``<out>/data/``:

* ``preconditioners_linear.csv`` -- one linear system (pseudo-time Euler
  Jacobian of a smooth flow on a distorted mixed box) at several CFL numbers:
  FGMRES iterations to a relative residual of 1e-8 and wall time;
* ``preconditioners_ptc.csv`` -- whole PTC solves (Euler manufactured
  solution on a mixed box, subsonic bump with shock capturing): nonlinear
  steps, total GMRES iterations and wall time;
* ``preconditioners_stretched.csv`` -- line preconditioners against block
  Jacobi and ILU(0) on wall-clustered prism meshes (cell aspect ratios up to
  about 40 and 1000) at several CFL numbers;
* ``preconditioners_stretched_ptc.csv`` -- one PTC solve on a stretched mesh.

Usage::

    python scripts/compare_preconditioners.py [--n 8] [--out docs/verification] [--device cpu]
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KINDS = ("block_jacobi_direct", "ilu0_iterative", "ilu0")
LINEAR_FIELDS = ("n_nodes", "cfl", "preconditioner", "iterations", "seconds", "levels")
PTC_FIELDS = ("case", "n_nodes", "preconditioner", "converged", "steps", "gmres_iterations", "seconds")
STRETCHED_KINDS = ("block_jacobi_direct", "line", "line_gs", "ilu0")
STRETCHED_FIELDS = ("aspect_ratio", "cfl", "preconditioner", "iterations", "seconds")


def _write(path: Path, fields, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def linear_study(n: int, cfls, device) -> list[dict]:
    """GMRES iterations per preconditioner on one Euler system per CFL number."""
    import warp as wp

    from rans_warp.discretization.euler import EulerDiscretization
    from rans_warp.linalg.krylov import fgmres
    from rans_warp.linalg.precond import Preconditioner
    from rans_warp.mesh.generators import box_mesh
    from rans_warp.physics.gas import FreeStream, primitive_to_conservative
    from rans_warp.solver.ptc import _add_pseudo_time_kernel
    from rans_warp.types import vec6d

    m = box_mesh("mixed", n, perturb=0.15, seed=2)
    disc = EulerDiscretization(m, FreeStream(mach=0.6, alpha=4.0), {mk.name: "farfield" for mk in m.markers},
                               device=device)
    x = m.coords
    U = primitive_to_conservative(1 + 0.1 * np.sin(2 * x[:, 0]), np.stack(
        [0.6 + 0.1 * x[:, 1], 0.05 * np.cos(x[:, 2]), 0.04 + 0 * x[:, 0]], 1), (1 + 0.1 * x[:, 2]) / 1.4, 0 * x[:, 0])
    U = wp.array(U, dtype=vec6d, device=disc.device)
    co = disc.coefficients(U)
    dts = disc.nodal_time_scale(co)
    diag = disc.pattern.diagonal_blocks()
    b = wp.array(np.random.default_rng(0).normal(size=(m.n_nodes, 6)), dtype=vec6d, device=disc.device)
    pcs = {k: Preconditioner(k, disc.pattern) for k in KINDS}
    rows = []
    for cfl in cfls:
        A = disc.jacobian(U, co)
        wp.launch(_add_pseudo_time_kernel, dim=m.n_nodes, inputs=[diag, disc.volumes, dts, wp.float64(1.0 / cfl)],
                  outputs=[A.values], device=disc.device)
        for k, pc in pcs.items():
            t0 = time.perf_counter()
            M = pc.update(A)
            res = fgmres(A, b, wp.zeros_like(b), M=M, tol=1e-8, restart=100, maxiter=1000)
            wp.synchronize_device(disc.device)
            levels = pc.ilu.schedule.n_lower if pc.ilu is not None and pc.ilu.schedule is not None else ""
            rows.append({"n_nodes": m.n_nodes, "cfl": f"{cfl:.0e}", "preconditioner": k,
                         "iterations": res.iterations if res.converged else f">{res.iterations}",
                         "seconds": f"{time.perf_counter() - t0:.3f}", "levels": levels})
    return rows


def ptc_study(n: int, device) -> list[dict]:
    """Whole PTC solves per preconditioner."""
    from rans_warp.discretization.euler import EulerDiscretization, EulerSettings
    from rans_warp.mesh.generators import box_mesh, bump_mesh
    from rans_warp.physics.gas import FreeStream
    from rans_warp.solver.ptc import PTCSettings, solve_ptc
    from rans_warp.verification.euler_mms import euler_mms

    ms = euler_mms()
    m = box_mesh("mixed", n, perturb=0.15, seed=n)
    mms = EulerDiscretization(m, FreeStream(mach=ms.mach), {mk.name: "farfield" for mk in m.markers},
                              EulerSettings(shock_capturing=False), device=device)
    mms.set_boundary_state(ms.state(m.coords))
    mms.set_source(ms.source)
    mb = bump_mesh("hex", (48, 16), bump_height=0.05)
    bump = EulerDiscretization(mb, FreeStream(mach=0.5), {
        "xmin": "farfield", "xmax": "farfield", "ymin": "slip_wall", "ymax": "slip_wall", "zmin": "slip_wall",
        "zmax": "slip_wall"}, device=device)
    cases = {"mms_mixed": (mms, PTCSettings(linear_tol=1e-6)),
             "bump_sc": (bump, PTCSettings(rel_tol=1e-10, max_iterations=60))}
    rows = []
    for name, (disc, st) in cases.items():
        for k in KINDS:
            t0 = time.perf_counter()
            res = solve_ptc(disc, disc.freestream_state(), PTCSettings(**{**st.__dict__, "preconditioner": k}))
            rows.append({"case": name, "n_nodes": disc.mesh.n_nodes, "preconditioner": k,
                         "converged": res.converged, "steps": len(res.history),
                         "gmres_iterations": sum(h.linear.iterations for h in res.history),
                         "seconds": f"{time.perf_counter() - t0:.1f}"})
    return rows


def _stretched_disc(n, beta, device):
    from rans_warp.discretization.euler import EulerDiscretization
    from rans_warp.mesh.generators import box_mesh, cluster_toward_wall
    from rans_warp.physics.gas import FreeStream

    m = cluster_toward_wall(box_mesh("prism", n), beta=beta)
    return EulerDiscretization(m, FreeStream(mach=0.5, alpha=3.0),
                               {mk.name: ("slip_wall" if mk.name == "ymin" else "farfield") for mk in m.markers},
                               device=device)


def stretched_study(cfls, device) -> tuple[list[dict], list[dict]]:
    """Line preconditioners on stretched cells: one system per CFL number, and a PTC solve."""
    import warp as wp

    from rans_warp.linalg.krylov import fgmres
    from rans_warp.linalg.precond import Preconditioner
    from rans_warp.solver.ptc import PTCSettings, _add_pseudo_time_kernel, solve_ptc
    from rans_warp.types import vec6d

    rows = []
    for beta in (3.0, 5.0):
        disc = _stretched_disc((6, 10, 6), beta, device)
        m = disc.mesh
        y = np.unique(m.coords[:, 1])
        ar = f"{(1.0 / 6) / (y[1] - y[0]):.0f}"
        U = disc.freestream_state()
        co = disc.coefficients(U)
        dts, diag = disc.nodal_time_scale(co), disc.pattern.diagonal_blocks()
        b = wp.array(np.random.default_rng(0).normal(size=(m.n_nodes, 6)), dtype=vec6d, device=disc.device)
        pcs = {k: Preconditioner(k, disc.pattern, coords=m.coords) for k in STRETCHED_KINDS}
        for cfl in cfls:
            A = disc.jacobian(U, co)
            wp.launch(_add_pseudo_time_kernel, dim=m.n_nodes, inputs=[diag, disc.volumes, dts, wp.float64(1 / cfl)],
                      outputs=[A.values], device=disc.device)
            for k, pc in pcs.items():
                t0 = time.perf_counter()
                res = fgmres(A, b, wp.zeros_like(b), M=pc.update(A), tol=1e-8, restart=100, maxiter=2000)
                rows.append({"aspect_ratio": ar, "cfl": f"{cfl:.0e}", "preconditioner": k,
                             "iterations": res.iterations if res.converged else f">{res.iterations}",
                             "seconds": f"{time.perf_counter() - t0:.3f}"})
    disc = _stretched_disc((8, 12, 8), 3.0, device)
    U0 = disc.freestream_state().numpy()
    U0[:, 0] *= 1.0 + 0.05 * np.sin(3 * disc.mesh.coords[:, 0])
    ptc_rows = []
    for k in STRETCHED_KINDS:
        t0 = time.perf_counter()
        res = solve_ptc(disc, wp.array(U0, dtype=vec6d, device=disc.device),
                        PTCSettings(preconditioner=k, rel_tol=1e-8, max_iterations=60))
        ptc_rows.append({"case": "stretched_prism", "n_nodes": disc.mesh.n_nodes, "preconditioner": k,
                         "converged": res.converged, "steps": len(res.history),
                         "gmres_iterations": sum(h.linear.iterations for h in res.history),
                         "seconds": f"{time.perf_counter() - t0:.1f}"})
    return rows, ptc_rows


def main(argv=None) -> int:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=8, help="divisions of the mixed box")
    ap.add_argument("--cfl", type=float, nargs="+", default=[10.0, 1e2, 1e3, 1e4, 1e8])
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "verification")
    ap.add_argument("--device", default=None)
    ap.add_argument("--skip-ptc", action="store_true")
    ap.add_argument("--only-stretched", action="store_true")
    args = ap.parse_args(argv)
    from rans_warp.runtime import initialize

    initialize(quiet=True)
    rows, ptc_rows = stretched_study([1e2, 1e4, 1e8], args.device)
    _write(args.out / "data" / "preconditioners_stretched.csv", STRETCHED_FIELDS, rows)
    _write(args.out / "data" / "preconditioners_stretched_ptc.csv", PTC_FIELDS, ptc_rows)
    for r in rows + ptc_rows:
        print(r)
    if args.only_stretched:
        return 0
    rows = linear_study(args.n, args.cfl, args.device)
    _write(args.out / "data" / "preconditioners_linear.csv", LINEAR_FIELDS, rows)
    for r in rows:
        print(r)
    if not args.skip_ptc:
        rows = ptc_study(args.n, args.device)
        _write(args.out / "data" / "preconditioners_ptc.csv", PTC_FIELDS, rows)
        for r in rows:
            print(r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
