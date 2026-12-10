"""How exact is the assembled Jacobian? Compare J v with finite differences of the residual.

For each requested state (the free stream and the states after given PTC
steps of the case's own solver settings), and two directions ``v`` (a random
vector and the steady residual), this prints, per equation and per wall-
distance band, the relative norms of

``total``
    :math:`J_{asm} v - J_{FD} v`, with :math:`J_{FD} v` the central difference of
    the full residual (cell coefficients recomputed at every evaluation):
    the error of the Newton direction with the assembled Jacobian.
``frozen``
    :math:`J_{FD}^{frozen} v - J_{FD} v`: the part due to freezing the cell
    coefficients (:math:`\\tau_e`, :math:`\\nu_e`, the time scale and the
    strong-residual terms of the SUPG weight).
``other``
    :math:`J_{asm} v - J_{FD}^{frozen} v`: the rest (inexact linearization of
    the remaining terms; finite-difference noise when the assembled Jacobian is
    exact with frozen coefficients).

The norms are divided by :math:`\\|J_{FD} v\\|` over the same rows. JFNK uses
the full residual, so its Newton direction has no ``total`` error.

Usage::

    python scripts/jacobian_check.py cases/onera_m6/turb_hexa.toml --steps 0,20,60 [--device cuda:0]
"""

from __future__ import annotations

import argparse
import math
from dataclasses import replace

import numpy as np
import warp as wp
import warp.sparse as wps

from rans_warp.config.case import load_case
from rans_warp.io.mesh_io import read_mesh
from rans_warp.mesh.ordering import rcm_order, renumber_nodes
from rans_warp.runtime import initialize
from rans_warp.solver.driver import build_discretization
from rans_warp.solver.ptc import solve_ptc
from rans_warp.types import mat66d, vec6d

EQUATIONS = ("mass/p", "x-mom/u", "y-mom/v", "z-mom/w", "energy/T", "turb")


def _fd(disc, U: np.ndarray, v: np.ndarray, coeffs, dev, eps_rel=1e-6) -> np.ndarray:
    """Central difference of the residual along v (coefficients frozen if given, else recomputed)."""
    eps = eps_rel * (1.0 + np.linalg.norm(U)) / np.linalg.norm(v)
    Rp = disc.residual(wp.array(U + eps * v, dtype=vec6d, device=dev), coeffs).numpy()
    Rm = disc.residual(wp.array(U - eps * v, dtype=vec6d, device=dev), coeffs).numpy()
    return (Rp - Rm) / (2.0 * eps)


def check_state(disc, U: np.ndarray, bands, labels, dev, seed=0) -> None:
    Uw = wp.array(U, dtype=vec6d, device=dev)
    co = disc.coefficients(Uw)
    R = disc.residual(Uw, co).numpy()
    A = disc.pattern.make_matrix(mat66d)
    disc.jacobian(Uw, co, out=A)
    rng = np.random.default_rng(seed)
    # random direction scaled like the state, and the residual direction (scaled per component)
    scale = np.abs(U).mean(axis=0) + 1e-30
    directions = {"random": rng.normal(size=U.shape) * scale,
                  "residual": R / (np.abs(R).max(axis=0) + 1e-300) * scale}
    mask = getattr(disc, "pseudo_time_mask", None)
    keep = np.ones_like(U) if mask is None else mask.numpy()  # strong-BC rows are exact by construction
    for name, v in directions.items():
        Jv = wps.bsr_mv(A, wp.array(v, dtype=vec6d, device=dev), wp.zeros(len(U), dtype=vec6d, device=dev)).numpy()
        full = _fd(disc, U, v, None, dev)
        frozen = _fd(disc, U, v, co, dev)
        print(f"  direction {name}")
        print(f"    {'rows':22s} {'eq':9s} {'|J_FD v|':>10s} {'total':>9s} {'frozen':>9s} {'other':>9s}")
        floor = 1e-12 * np.linalg.norm(full)
        for band, label in zip(bands, labels):
            for c in range(U.shape[1]):
                rows = band & (keep[:, c] > 0)
                ref = np.linalg.norm(full[rows, c])
                if not rows.any() or ref <= floor:
                    continue
                t = np.linalg.norm((Jv - full)[rows, c]) / ref
                f = np.linalg.norm((frozen - full)[rows, c]) / ref
                o = np.linalg.norm((Jv - frozen)[rows, c]) / ref
                print(f"    {label:22s} {EQUATIONS[c]:9s} {ref:10.3e} {t:9.2e} {f:9.2e} {o:9.2e}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("case")
    ap.add_argument("--steps", default="0", help="comma-separated PTC steps after which to check (0: free stream)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    initialize()
    case = load_case(args.case)
    if args.device:
        case = replace(case, device=args.device)
    mesh = read_mesh(case.mesh.file, fix=case.mesh.fix, device=case.device)
    if case.mesh.reorder == "rcm":
        mesh = renumber_nodes(mesh, rcm_order(mesh))
    disc = build_discretization(case, mesh)
    dev = disc.device
    steps = sorted(int(s) for s in args.steps.split(","))
    L = case.reference.length
    d = np.asarray(getattr(disc, "wall_distance", np.full(mesh.n_nodes, np.inf)))
    edges = [0.0, 1e-3 * L, 1e-1 * L, 2.0 * L, math.inf]
    bands = [(d >= a) & (d < b) for a, b in zip(edges[:-1], edges[1:])]
    labels = [f"d/L in [{a / L:g}, {b / L:g})" for a, b in zip(edges[:-1], edges[1:])]
    bands.append(np.ones(mesh.n_nodes, dtype=bool))
    labels.append("all")

    states = {}
    if 0 in steps:
        states[0] = disc.freestream_state().numpy()
    later = [s for s in steps if s > 0]
    if later:
        def grab(it, U):
            if it in later:
                states[it] = U.numpy().copy()
            return None

        solve_ptc(disc, disc.freestream_state(), replace(case.solver, max_iterations=max(later), verbose=True),
                  callback=grab)
    for s in steps:
        if s not in states:
            print(f"step {s}: not reached (converged earlier)")
            continue
        print(f"state after step {s}")
        check_state(disc, states[s], bands, labels, dev)


if __name__ == "__main__":
    main()
