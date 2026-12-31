"""Fine surface and first mesh of the ONERA M6 wing for mesh adaptation, from the CAD file of the Turbulence Modeling Resource.

The wing is the one of the TMR case (sharp trailing edge, rounded tip), scaled to a root chord of 1, in a half ball of 100 root
chords. Written to ``cases/onera_m6/``, not kept in git:

* ``om6_surface.meshb``: a fine triangulation of the whole boundary, the geometry of the adaptation (``[adaptation] surface``);
* ``om6_first.lb8.ugrid``: a coarse mesh of tetrahedra without boundary-layer cells, where the loop starts.

Both have one marker per face of the CAD model, so that the sharp edges lie between markers. The script prints how far the fine
triangles are from the CAD surface. It needs gmsh (``pip install gmsh``; GPL-2.0, only used here).

Usage::

    python scripts/onera_m6_meshes.py [--h-max 0.012] [--h-min 4e-4] [--first-size 0.08] [--out cases/onera_m6]
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

from rans_warp.io.mesh_io import write_mesh
from rans_warp.mesh.mesh import UnstructuredMesh

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cad_meshes import deviation, import_gmsh, to_mesh  # noqa: E402

URL = "https://raw.githubusercontent.com/TMBWG/turbmodels/main/Onerawingnumerics_grids/AileM6_with_sharp_TE.stp"
ROOT_CHORD = 810.491484086  # mm
FAR = 100.0  # radius of the domain in root chords
KINDS = {"symmetry": "BCSymmetryPlane", "farfield": "BCFarfield"}
OUT = Path(__file__).resolve().parents[1] / "cases" / "onera_m6"


def wing_marker(box: np.ndarray) -> str:
    """Name of a CAD face of the wing from its bounding box (min x, y, z, max x, y, z in root chords)."""
    side = "upper" if box[2] + box[5] > 0.0 else "lower"
    if box[1] < 0.01:  # reaches the root
        return f"wing_{side}" if box[0] < 0.5 else f"te_{side}"
    return f"{'tip_nose' if box[3] < 0.9 else 'tip' if box[0] < 1.0 else 'tip_te'}_{side}"


def build(gmsh, step: Path) -> dict[int, str]:
    """The flow domain as a CAD model, and the marker name of each of its faces."""
    occ = gmsh.model.occ
    wing = occ.importShapes(str(step))
    occ.dilate(wing, 0, 0, 0, *(1.0 / ROOT_CHORD,) * 3)
    ball = occ.addSphere(0, 0, 0, FAR)
    half = occ.addBox(-2 * FAR, 0, -2 * FAR, 4 * FAR, 2 * FAR, 4 * FAR)
    domain, _ = occ.intersect([(3, ball)], [(3, half)])
    domain, _ = occ.cut(domain, wing)
    occ.synchronize()
    if len(domain) != 1:
        raise RuntimeError(f"the flow domain has {len(domain)} parts instead of one")
    names = {}
    for _, tag in gmsh.model.getEntities(2):
        box = np.array(gmsh.model.occ.getBoundingBox(2, tag))
        if box[4] < 1e-3:
            names[tag] = "symmetry"
        else:
            names[tag] = "farfield" if np.abs(box).max() > 0.5 * FAR else wing_marker(box)
    if len(set(names.values())) != len(names) or len(names) != 12:
        raise RuntimeError(f"unexpected faces in the CAD model: {sorted(names.values())}")
    return names


def triangulate(gmsh, names: dict[int, str], dim: int, per_circle: float, h_min: float, h_max: float) -> UnstructuredMesh:
    """Mesh the model with ``per_circle`` edges per full circle of curvature, between ``h_min`` and ``h_max`` on the wing."""
    o = gmsh.option.setNumber
    gmsh.model.mesh.clear()
    o("Mesh.MeshSizeMin", h_min)
    o("Mesh.MeshSizeMax", 0.25 * FAR)
    o("Mesh.MeshSizeFromCurvature", per_circle)
    o("Mesh.MeshSizeFromPoints", 0)
    o("Mesh.MeshSizeExtendFromBoundary", 1)
    o("Mesh.Algorithm", 6)
    o("Mesh.Algorithm3D", 1)
    wing = [t for t, n in names.items() if n not in ("symmetry", "farfield")]
    f = gmsh.model.mesh.field
    for k in f.list():
        f.remove(k)
    f.add("Distance", 1)
    f.setNumbers(1, "SurfacesList", wing)
    f.setNumber(1, "Sampling", 60)
    f.add("Threshold", 2)  # from h_max on the wing to a tenth of the domain at the far field
    for key, v in (("InField", 1), ("SizeMin", h_max), ("SizeMax", 0.2 * FAR), ("DistMin", 0.1), ("DistMax", 0.8 * FAR)):
        f.setNumber(2, key, v)
    f.setAsBackgroundMesh(2)
    gmsh.model.mesh.generate(dim)
    return to_mesh(gmsh, names, dim, KINDS)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--step", type=Path, default=None, help="the CAD file (default: downloaded)")
    ap.add_argument("--per-circle", type=float, default=150.0, help="edges of the fine surface per full circle of curvature")
    ap.add_argument("--h-min", type=float, default=4e-4, help="smallest edge of the fine surface in root chords")
    ap.add_argument("--h-max", type=float, default=0.012, help="largest edge of the fine surface on the wing")
    ap.add_argument("--first-size", type=float, default=0.08, help="largest edge of the first mesh on the wing")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    gmsh = import_gmsh(ap)
    args.out.mkdir(parents=True, exist_ok=True)
    gmsh.initialize(["gmsh"], interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
        with tempfile.TemporaryDirectory() as tmp:
            step = args.step
            if step is None:
                step = Path(tmp) / "wing.stp"
                print(f"downloading {URL}", flush=True)
                with urllib.request.urlopen(URL, timeout=120) as r:
                    step.write_bytes(r.read())
            names = build(gmsh, step)
        surface = triangulate(gmsh, names, 2, args.per_circle, args.h_min, args.h_max)
        off = deviation(gmsh, names, surface, skip=KINDS)
        path = write_mesh(args.out / "om6_surface.meshb", surface)
        counts = surface.marker_face_counts()
        print(f"{path}: {surface.n_nodes} nodes, {sum(counts.values())} triangles")
        for name, d in sorted(off.items()):
            print(f"  {name:16s} {counts[name]:8d} triangles, centers at most {d:.1e} root chords from the CAD surface")
        first = triangulate(gmsh, names, 3, 12.0, 0.008, args.first_size)
        path = write_mesh(args.out / "om6_first.lb8.ugrid", first)
        print(f"{path}: {first.n_nodes} nodes, {first.n_cells} tetrahedra")
    finally:
        gmsh.finalize()
    return 0


if __name__ == "__main__":
    sys.exit(main())
