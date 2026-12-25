"""Download the airfoil grids of the SU2 shape-design tutorials and extrude them to one layer of cells.

* ``cases/naca0012/naca0012.su2``: inviscid NACA 0012, 10,216 triangles, far field at 20 chords;
* ``cases/rae2822/rae2822.su2``: RAE 2822 for RANS, 22,842 triangles and quadrilaterals, far field at 100 chords.

The plane of the 2-D files becomes the x-z plane and the span is 0.05 chords along y; the side planes have the marker
``SIDE``. The grids are not kept in git.

Usage::

    python scripts/download_airfoils.py [--force]
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_onera_m6 import download  # noqa: E402

from rans_warp.io.mesh_io import read_mesh, write_mesh  # noqa: E402

BASE = "https://raw.githubusercontent.com/su2code/Tutorials/master/design/"
CASES = Path(__file__).resolve().parents[1] / "cases"
WIDTH = 0.05
GRIDS = {
    CASES / "naca0012" / "naca0012.su2": BASE + "Inviscid_2D_Unconstrained_NACA0012/mesh_NACA0012_inv.su2",
    CASES / "rae2822" / "rae2822.su2": BASE + "Turbulent_2D_Constrained_RAE2822/mesh_RAE2822_turb.su2",
}


def main(argv=None) -> int:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--force", action="store_true", help="download again even if the file exists")
    args = p.parse_args(argv)
    for target, url in GRIDS.items():
        if target.exists() and not args.force:
            print(f"{target} already present")
            continue
        with tempfile.TemporaryDirectory() as tmp:
            plane = download(Path(tmp) / "plane.su2", url)
            mesh = read_mesh(plane, width=WIDTH, device="cpu")
        target.parent.mkdir(parents=True, exist_ok=True)
        write_mesh(target, mesh)
        print(f"wrote {target}: {mesh.n_nodes} nodes, {mesh.n_cells} cells")
    return 0


if __name__ == "__main__":
    sys.exit(main())
