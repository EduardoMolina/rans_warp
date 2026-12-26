"""Exit gate of milestone M17: the solver on the stretched tetrahedra of a metric-based remesher.

Runs the loop solve, metric from the Mach number, remesh, interpolate for two cases:

* ``plate``: the turbulent flat plate of :func:`rans_warp.verification.turbulent_plate.turbulent_plate_case` in a thin
  box. The first grid has about 500 nodes, the first of them above :math:`y^+ = 100`; the boundary layer is resolved by the
  metric alone. The skin friction at x = 0.97 is compared with the NASA Turbulence Modeling Resource.
* ``wedge``: inviscid flow at Mach 2.5 over a 10 degree ramp with shock capturing. The pressure behind the shock is
  compared with the exact one.

Every cycle converges the flow, from the free stream on the first grid and from the interpolated solution on the others,
recovers the Hessian of the Mach number, scales it to the wanted number of cells (multiscale metric in the norm
``--norm``, limited sizes and gradation) and remeshes with Tucanos (https://github.com/tucanos/tucanos, LGPL-2.1).
Tucanos is not on PyPI: with Rust installed, ``pip install ./pytucanos`` in a clone of its repository.

With ``--mesh`` the script only runs the flow from the free stream on an existing grid of the case, once per level of
fill of ILU(k), and does not need Tucanos.

Usage::

    python scripts/adaptation_check.py plate --out results/adaptation_check
    python scripts/adaptation_check.py wedge --cells 6000,12000 --out results/adaptation_check
    python scripts/adaptation_check.py plate --mesh results/adaptation_check/plate_3.lb8.ugrid --fill 0,1,2
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

from rans_warp.discretization.euler import EulerDiscretization, EulerSettings
from rans_warp.discretization.rans import RANSDiscretization
from rans_warp.io.mesh_io import read_mesh, write_mesh
from rans_warp.mesh.elements import CellType, FaceType
from rans_warp.mesh.generators import flat_plate_mesh, ramp_mesh
from rans_warp.mesh.mesh import UnstructuredMesh
from rans_warp.mesh.ordering import rcm_order, renumber_nodes
from rans_warp.physics.gas import GAMMA, FreeStream, conservative_to_primitive
from rans_warp.physics.viscous import ViscousGas
from rans_warp.runtime import initialize
from rans_warp.solver.ptc import PTCSettings, solve_ptc
from rans_warp.verification.turbulent_plate import TMR_SA_CF_097


class Plate:
    """Turbulent flat plate, Mach 0.2, Re = 5e6 per unit length."""

    value, reference = "Cf at 0.97", TMR_SA_CF_097
    scale, h_min, cells = 1000.0, 1e-6, "6000,9000,14000,20000"
    solver, restart_cfl = dict(cfl_initial=10.0, turbulence_scale=1000.0), 100.0
    mach, reynolds = 0.2, 5e6

    def first_mesh(self) -> UnstructuredMesh:
        return flat_plate_mesh("tet", (4, 12, 14), length=2.0, upstream=0.33, height=1.0, beta_x=2.0,
                               first_spacing=5e-4, width=0.05)

    def discretize(self, mesh, device):
        return RANSDiscretization(
            mesh, FreeStream(mach=self.mach), ViscousGas(reynolds=self.reynolds, reference_temperature=300.0), None,
            {"outflow": "pressure_outlet", "top": "pressure_outlet"},
            EulerSettings(shock_capturing=False, viscous_strong_residual=False, variables="primitive"), device=device)

    def start(self, disc, U: np.ndarray) -> np.ndarray:
        U = U.copy()
        U[disc.wall_nodes, 1:4] = U[disc.wall_nodes, 5:6] = 0.0  # interpolation does not keep the no-slip values
        return U

    def report(self, disc, U) -> tuple[float, str]:
        q = 0.5 * self.mach**2
        _, F, A = disc.wall_forces(U)
        near = np.abs(disc.mesh.coords[disc.wall_nodes, 0] - 0.97) < 0.17
        cf = float(F[near, 0].sum() / A[near].sum() / q)
        tets = disc.mesh.cells[CellType.TET]
        on_wall = np.isin(tets, disc.wall_nodes).sum(axis=1) == 3
        height = np.median(disc.mesh.coords[tets[on_wall], 1].max(axis=1))
        return cf, (f"CD {F[:, 0].sum() / (q * A.sum()):.6f}, y+ {height * self.reynolds * math.sqrt(abs(cf) / 2):.1f}, "
                    f"{len(disc.wall_nodes)} wall nodes")


class Wedge:
    """Inviscid 10 degree ramp at Mach 2.5 with the pressure switch."""

    value, reference = "p2/p1", 1.86391  # oblique-shock relation, gamma = 1.4
    scale, h_min, cells = 1.0, 1e-3, "6000,12000"
    # the shock switch is frozen in the assembled Jacobian: matrix-free products from the first step
    solver, restart_cfl = dict(cfl_initial=5.0, jfnk_below=math.inf), 10.0  # from CFL 100 the finest grid stalls

    def first_mesh(self) -> UnstructuredMesh:
        return ramp_mesh("tet", (24, 12), length=2.0, height=1.0, ramp_start=0.5, angle=10.0, width=0.15)

    def discretize(self, mesh, device):
        bcs = {"xmin": "supersonic_inflow", "xmax": "supersonic_outflow", "ymin": "slip_wall", "ymax": "farfield",
               "zmin": "slip_wall", "zmax": "slip_wall"}
        return EulerDiscretization(mesh, FreeStream(mach=2.5), bcs, EulerSettings(sc_method="pressure", variables="primitive"),
                                   device=device)

    def start(self, disc, U: np.ndarray) -> np.ndarray:
        return U

    def report(self, disc, U) -> tuple[float, str]:
        p = conservative_to_primitive(disc.conservative(U))[2] * GAMMA
        x, y = disc.mesh.coords[:, 0], disc.mesh.coords[:, 1]
        behind = (x > 1.2) & (x < 1.9) & (y < (x - 0.5) * math.tan(math.radians(10.0)) + 0.1)
        return float(p[behind].mean()), f"p/p1 from {p.min():.3f} to {p.max():.3f}"


CASES = {"plate": Plate, "wedge": Wedge}


def solve(case, mesh, args, fill: int, start: np.ndarray | None = None):
    """Converge the flow from the free stream or from conservative nodal values.

    The target is relative to the residual of the free stream on the same grid, so that a good start does not tighten it.
    The settings are those of the user manual for adapted grids: ILU(k), a large Krylov space and a CFL number that keeps
    growing while the boundary layer develops.
    """
    disc = case.discretize(mesh, args.device)
    free = disc.freestream_state()
    r_free = float(np.linalg.norm(disc.residual(free).numpy() / [1, 1, 1, 1, 1, case.scale]))
    st = dict(rel_tol=1e-300, abs_tol=args.tol * r_free, max_iterations=args.steps, preconditioner="iluk", ilu_fill=fill,
              cfl_growth_min=1.3, cfl_floor_above=1e-9, line_search_residual="unsteady", cfl_omega_keep=0.1,
              linear_tol=1e-2, linear_restart=200, linear_maxiter=400, verbose=args.verbose) | case.solver
    if start is not None:
        st["cfl_initial"] = case.restart_cfl
    t0 = time.perf_counter()
    r = solve_ptc(disc, free if start is None else disc.solver_state(case.start(disc, start)), PTCSettings(**st))
    return disc, r, r.residual / r_free, time.perf_counter() - t0


def ordered(mesh: UnstructuredMesh, values: np.ndarray | None = None):
    """The mesh and nodal values in reverse Cuthill-McKee order."""
    order = rcm_order(mesh)
    return renumber_nodes(mesh, order), None if values is None else values[order]


class Remesher:
    """Tucanos with the surface of the first grid as the geometry (exact here: every side is plane)."""

    def __init__(self, mesh: UnstructuredMesh):
        try:
            import pytucanos
        except ImportError as exc:
            raise SystemExit("remeshing needs Tucanos; the first lines of this script say how to install it") from exc
        self.tuc = pytucanos
        self.markers = mesh.markers
        surface, _ = self._to_tucanos(mesh).boundary()
        surface.fix()
        self.geometry = pytucanos.LinearGeometry3d(surface)

    def _to_tucanos(self, mesh: UnstructuredMesh):
        idx, tets = self.tuc.Idx, mesh.cells[CellType.TET]
        return self.tuc.Mesh3d(
            np.ascontiguousarray(mesh.coords), tets.astype(idx), np.ones(len(tets), dtype=np.int16),
            mesh.faces[FaceType.TRI].astype(idx), (mesh.face_markers[FaceType.TRI] + 1).astype(np.int16))

    def __call__(self, mesh: UnstructuredMesh, U: np.ndarray, cells: int, h_min: float, args):
        """New mesh for the Hessian of the Mach number, and ``U`` interpolated to it."""
        aniso, t = self.tuc.Remesher3dAniso, self._to_tucanos(mesh)
        rho, vel, p, _ = conservative_to_primitive(U)
        mach = np.linalg.norm(vel, axis=1) / np.sqrt(GAMMA * p / rho)
        m = aniso.hessian_to_metric(t, t.hessian_l2proj(np.ascontiguousarray(mach[:, None])), args.norm)
        for _ in range(2):  # the gradation changes the number of cells
            m = aniso.scale_metric(t, m, h_min=h_min, h_max=args.h_max, n_elems=cells)
            m = aniso.apply_metric_gradation(t, m, beta=args.gradation, t=0.125, n_iter=10)
        self.geometry.set_topo_map(t)
        r = aniso(t, self.geometry, np.ascontiguousarray(m))
        r.remesh(self.geometry, self.tuc.RemesherParams.default())
        new = r.to_mesh()
        tag = new.get_ftags().astype(np.int64)
        out = UnstructuredMesh(
            new.get_verts(), {CellType.TET: new.get_elems().astype(np.int32)},
            {FaceType.TRI: new.get_faces()[tag > 0].astype(np.int32)},
            {FaceType.TRI: (tag[tag > 0] - 1).astype(np.int32)}, self.markers)
        return ordered(out, np.asarray(t.interpolate(np.ascontiguousarray(U), new.get_verts())))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("case", choices=CASES)
    ap.add_argument("--cells", default=None, help="cells wanted after each remeshing, separated by commas")
    ap.add_argument("--norm", type=int, default=4, help="p of the L^p norm of the multiscale metric (default 4)")
    ap.add_argument("--h-max", type=float, default=0.3)
    ap.add_argument("--gradation", type=float, default=2.0)
    ap.add_argument("--fill", default="1", help="level of fill of ILU(k); several with --mesh")
    ap.add_argument("--mesh", type=Path, default=None, help="only run this grid of the case, from the free stream")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--tol", type=float, default=1e-9, help="residual target relative to the free stream's (default 1e-9)")
    ap.add_argument("--out", type=Path, default=Path("results/adaptation_check"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    case = CASES[args.case]()
    fills, cells = [int(k) for k in args.fill.split(",")], [int(n) for n in (args.cells or case.cells).split(",")]
    initialize(quiet=True)
    print(f"| grid | nodes | ILU fill | steps | converged | residual / free stream | {case.value} | details | seconds |")
    print("|" + " --- |" * 9, flush=True)
    ok = True

    def run(name, mesh, fill, start=None):
        nonlocal ok
        disc, r, drop, dt = solve(case, mesh, args, fill, start)
        value, details = case.report(disc, r.U)
        ok &= r.converged
        print(f"| {name} | {mesh.n_nodes} | {fill} | {len(r.history)} | {'yes' if r.converged else 'NO'} | {drop:.1e} | "
              f"{value:.6f} | {details} | {dt:.0f} |", flush=True)
        return disc.conservative(r.U)

    if args.mesh is not None:
        mesh, _ = ordered(read_mesh(args.mesh))
        for fill in fills:
            run(args.mesh.name.split(".")[0], mesh, fill)
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        mesh, _ = ordered(case.first_mesh())
        remesh, U = Remesher(mesh), None
        for c in range(len(cells) + 1):
            write_mesh(args.out / f"{args.case}_{c}.lb8.ugrid", mesh)
            U = run(f"{args.case}_{c}", mesh, fills[0], U)
            if c < len(cells):
                mesh, U = remesh(mesh, U, cells[c], case.h_min, args)
    print(f"\nReference {case.value}: {case.reference}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
