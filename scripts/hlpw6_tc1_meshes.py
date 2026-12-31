"""Fine surface and first mesh of HLPW-6 test case 1 (CRM-HLS) for mesh adaptation, from the CAD file of the workshop.

The CAD file is the flow domain itself: a box of 7200 x 3300 x 7200 inches around the wing with its slat, five slat brackets and
flap. Lengths stay in inches. Written to ``cases/HLPW6-TC1/``, not kept in git:

* ``tc1_surface.meshb``: a fine triangulation of the whole boundary, the geometry of the adaptation (``[adaptation] surface``);
* ``tc1_first.lb8.ugrid``: a coarse mesh of tetrahedra without boundary-layer cells that follows the noses, where the loop starts.

Both have one marker per kind of CAD face, so that the sharp edges lie between markers; the same face of the five brackets has the
same one. The script prints how far the fine triangles are from the CAD surface. It needs gmsh (``pip install gmsh``).

Usage::

    python scripts/hlpw6_tc1_meshes.py [--per-circle 75] [--h-max 0.15] [--first-size 2.0] [--out cases/HLPW6-TC1]
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from rans_warp.io.mesh_io import write_mesh
from rans_warp.mesh.mesh import UnstructuredMesh

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cad_meshes import deviation, import_gmsh, to_mesh  # noqa: E402

URL = "https://aiaa-hlpw.org/assets/HLPW6/CRM_HLS_HLPW6_TC1.stp"
OUT = Path(__file__).resolve().parents[1] / "cases" / "HLPW6-TC1"
CHORD = 30.0  # inches

#: Markers of the faces in the order of the CAD file, and the name of their group there (the flap has none).
FACES = [
    *[(f"BRACKET_{k + 1}", "SLAT_BRACKETS") for _ in range(5) for k in range(9)],
    *[(f"SLAT_{k}", "SLAT") for k in ("TE_UPPER", "COVE", "TE_LOWER", "LOWER", "UPPER", "TIP")],
    *[(f"WING_{k}", "WING") for k in ("TE_INBOARD", "NOSE", "TE_OUTBOARD", "UPPER", "TIP_NOSE", "LOWER", "TIP")],
    *[(k, "FLAP_COVE") for k in ("COVE_OUTBOARD", "COVE_LIP", "COVE", "COVE_INBOARD")],
    *[(f"FARFIELD_{k + 1}", "FREESTREAM") for k in range(5)],
    ("SYMMETRY", "SYMMETRY"),
    *[(f"FLAP_{k}", "") for k in ("TE", "LOWER", "UPPER", "INBOARD", "OUTBOARD")],
]
KINDS = {"SYMMETRY": "BCSymmetryPlane", **{f"FARFIELD_{k + 1}": "BCFarfield" for k in range(5)}}


def load(gmsh, step: Path) -> dict[int, str]:
    """Read the CAD file; the marker of each face."""
    gmsh.option.setString("Geometry.OCCTargetUnit", "INCH")
    gmsh.model.occ.importShapes(str(step))
    gmsh.model.occ.synchronize()
    tags = [t for _, t in gmsh.model.getEntities(2)]
    groups = [gmsh.model.getEntityName(2, t).split("/")[-1] for t in tags]
    if len(gmsh.model.getEntities(3)) != 1 or groups != [g for _, g in FACES]:
        raise RuntimeError(f"{step} is not the CAD file this script was written for ({len(tags)} faces, groups {sorted(set(groups))})")
    return {t: name for t, (name, _) in zip(tags, FACES)}


def extrusion(gmsh, names: dict[int, str]) -> np.ndarray:
    """Unit vector of the sweep, along which the wing, the slat and the flap are extruded."""
    face = next(t for t, n in names.items() if n == "SLAT_UPPER")
    edge = max((c for _, c in gmsh.model.getBoundary([(2, face)], oriented=False)), key=lambda c: gmsh.model.occ.getMass(1, c))
    ends = np.reshape([gmsh.model.getValue(1, edge, [u[0]]) for u in gmsh.model.getParametrizationBounds(1, edge)], (2, 3))
    return (ends[1] - ends[0]) / np.linalg.norm(ends[1] - ends[0])


def section_sizes(gmsh, names: dict[int, str], along: np.ndarray, per_circle: float, h_min: float, h_max: float, growth: float = 0.2):
    """Edge length from the curvature of the walls, growing at most by ``growth`` times the distance, as a function of the position.

    gmsh takes the curvature at the position only: triangles next to a nose would reach into it. All curved walls except the tip
    are extruded, so the size depends on the position in the plane normal to ``along``.
    """
    plane = np.linalg.svd(along[None])[2][1:]  # two axes normal to the extrusion
    points, sizes = [], []
    for tag, name in names.items():
        if name in KINDS or name.startswith(("BRACKET", "WING_TIP")):
            continue
        low, high = gmsh.model.getParametrizationBounds(2, tag)
        for fine in (0, 1):  # which of the two parameters runs around the section is not known
            n = [9, 9]
            n[fine] = 1500
            u = np.stack(np.meshgrid(*(np.linspace(low[k], high[k], n[k]) for k in (0, 1))), axis=-1).reshape(-1)
            k1, k2, *_ = gmsh.model.getPrincipalCurvatures(tag, u)
            points.append(np.reshape(gmsh.model.getValue(2, tag, u), (-1, 3)) @ plane.T)
            sizes.append(2.0 * np.pi / per_circle / np.maximum(np.nan_to_num(np.maximum(np.abs(k1), np.abs(k2))), 1e-9))
    points, sizes = np.concatenate(points), np.clip(np.concatenate(sizes), h_min, h_max)
    cell = 0.25 * h_min
    _, first, group = np.unique(np.floor(points / cell).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    small = np.full(len(first), np.inf)
    np.minimum.at(small, group.reshape(-1), sizes)
    points = points[first]
    curved = np.flatnonzero(small < 0.98 * h_max)
    curved = curved[np.argsort(small[curved])]
    tree = cKDTree(points)
    for i in curved:  # the smallest first: each point limits those around it
        near = np.asarray(tree.query_ball_point(points[i], (h_max - small[i]) / growth))
        small[near] = np.minimum(small[near], small[i] + growth * np.linalg.norm(points[near] - points[i], axis=1))

    def size(x, y, z):
        d, i = tree.query(plane @ (x, y, z))
        return small[i] + growth * d
    return size


def generate(gmsh, names: dict[int, str], dim: int, h_max: float, h_tip: float, per_circle: float, h_min: float,
             walls) -> UnstructuredMesh:
    """Mesh with edges up to ``h_max`` on the walls and ``per_circle`` edges per full circle of curvature, but no shorter than ``h_min``.

    ``walls`` gives the limits on the extruded walls (:func:`section_sizes`). At the wing tip, the trailing edge closes to a radius of
    0.01 inches; edges there start at ``h_tip`` and are at most 0.4 on the whole tip, which is round in both directions.
    """
    o, field = gmsh.option.setNumber, gmsh.model.mesh.field
    gmsh.model.mesh.clear()
    for k in field.list():
        field.remove(k)
    for key, v in (("MeshSizeMin", h_tip), ("MeshSizeMax", 600.0), ("MeshSizeFromCurvature", per_circle), ("MeshSizeFromPoints", 0),
                   ("MeshSizeExtendFromBoundary", 1), ("Algorithm", 6), ("Algorithm3D", 1)):
        o(f"Mesh.{key}", v)
    field.add("Distance", 1)
    field.setNumbers(1, "SurfacesList", [t for t, n in names.items() if n not in KINDS])
    field.setNumber(1, "Sampling", 40)
    field.add("Threshold", 2)  # from h_max near the walls to a twelfth of the domain at the far field
    for key, v in (("InField", 1), ("SizeMin", h_max), ("SizeMax", 600.0), ("DistMin", 0.1 * CHORD), ("DistMax", 80 * CHORD)):
        field.setNumber(2, key, v)
    field.setAsBackgroundMesh(2)
    tip = next(t for t, n in names.items() if n == "WING_TIP")
    edge = min((c for _, c in gmsh.model.getBoundary([(2, tip)], oriented=False)), key=lambda c: gmsh.model.occ.getMass(1, c))
    corner = np.mean([gmsh.model.getValue(0, p, []) for _, p in gmsh.model.getBoundary([(1, edge)], oriented=False)], axis=0)
    flat, round_ = ({t for t, n in names.items() if n.startswith(k)} for k in (tuple(KINDS), "WING_TIP"))

    def size(dim, tag, x, y, z, lc):  # lc has the curvature and the field in it
        lc = min(max(lc, h_min), h_tip + 0.2 * ((x - corner[0]) ** 2 + (y - corner[1]) ** 2 + (z - corner[2]) ** 2) ** 0.5)
        if dim == 3 or dim == 2 and tag in flat:
            return lc
        return min(lc, walls(x, y, z), 0.4 if dim == 2 and tag in round_ else np.inf)

    gmsh.model.mesh.setSizeCallback(size)
    gmsh.model.mesh.generate(dim)
    gmsh.model.mesh.removeSizeCallback()
    return to_mesh(gmsh, names, dim, KINDS)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--step", type=Path, default=None, help="the CAD file (default: downloaded)")
    ap.add_argument("--per-circle", type=float, default=75.0, help="edges of the fine surface per full circle of curvature")
    ap.add_argument("--h-max", type=float, default=0.15, help="largest edge of the fine surface on the walls, in inches")
    ap.add_argument("--first-size", type=float, default=2.0, help="largest edge of the first mesh on the walls, in inches")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    gmsh = import_gmsh(ap)
    args.out.mkdir(parents=True, exist_ok=True)
    gmsh.initialize(["gmsh"], interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        with tempfile.TemporaryDirectory() as tmp:
            step = args.step
            if step is None:
                step = Path(tmp) / "tc1.stp"
                print(f"downloading {URL}", flush=True)
                with urllib.request.urlopen(URL, timeout=120) as r:
                    step.write_bytes(r.read())
            names = load(gmsh, step)
        along = extrusion(gmsh, names)
        # triangles that cut across a nose would stay for the whole loop: the remesher cannot move their middle to the surface
        walls = section_sizes(gmsh, names, along, 10.0, 0.1, args.first_size, growth=0.4)
        first = generate(gmsh, names, 3, args.first_size, 0.02, 10.0, 0.1, walls)
        path = write_mesh(args.out / "tc1_first.lb8.ugrid", first)
        print(f"{path}: {first.n_nodes} nodes, {first.n_cells} tetrahedra", flush=True)
        t0 = time.perf_counter()
        walls = section_sizes(gmsh, names, along, args.per_circle, 0.005, args.h_max)
        surface = generate(gmsh, names, 2, args.h_max, 0.004, args.per_circle, 0.005, walls)
        path = write_mesh(args.out / "tc1_surface.meshb", surface)
        counts = surface.marker_face_counts()
        print(f"{path}: {surface.n_nodes} nodes, {sum(counts.values())} triangles, {time.perf_counter() - t0:.0f} s")
        off = deviation(gmsh, names, surface, skip=KINDS)
        print("largest distance of a triangle's center from the CAD surface, in inches (chord 30):")
        line = [f"{name} {d:.1e}" for name, d in sorted(off.items(), key=lambda k: -k[1]) if d > 1e-9]
        for k in range(0, len(line), 5):
            print("  " + ", ".join(line[k:k + 5]))
        print(f"  the other {len(off) - len(line)} markers are flat")
    finally:
        gmsh.finalize()
    return 0


if __name__ == "__main__":
    sys.exit(main())
