"""Cross-check of our raw-kernel geometry with warp.fem on pure tetrahedral and hexahedral meshes.

warp.fem cannot handle mixed meshes, but on all-tet and all-hex meshes its
Tetmesh/Hexmesh give independent volumes, boundary areas and boundary side
counts.
"""

import numpy as np
import pytest
import warp as wp
import warp.fem as fem

from rans_warp.mesh.elements import CellType, FaceType
from rans_warp.mesh.generators import box_mesh
from rans_warp.mesh.geometry import boundary_face_area_vectors, cell_volumes
from rans_warp.mesh.topology import exterior_faces


@fem.integrand
def _one(s: fem.Sample):
    return 1.0


def _warp_fem_geometry(mesh, device):
    pos = wp.array(mesh.coords, dtype=wp.vec3d, device=device)
    if CellType.TET in mesh.cells:
        return fem.Tetmesh(wp.array(mesh.cells[CellType.TET], dtype=int, device=device), pos)
    return fem.Hexmesh(wp.array(mesh.cells[CellType.HEX], dtype=int, device=device), pos)


@pytest.mark.parametrize("kind", ["tet", "hex"])
def test_volume_and_boundary_match_warp_fem(kind, device):
    m = box_mesh(kind, (3, 2, 2), lengths=(2.0, 1.0, 0.5), perturb=0.15, seed=2)
    with wp.ScopedDevice(device):
        geo = _warp_fem_geometry(m, device)
        vol_fem = fem.integrate(_one, quadrature=fem.RegularQuadrature(fem.Cells(geo), order=2))
        area_fem = fem.integrate(_one, quadrature=fem.RegularQuadrature(fem.BoundarySides(geo), order=2))
    ours = sum(v.numpy().sum() for v, _ in cell_volumes(m.to_device(device)).values())
    assert ours == pytest.approx(float(vol_fem), rel=1e-12)

    ext = exterior_faces(m)
    assert geo.boundary_side_count() == ext.n_faces
    if kind == "tet":
        # planar triangles: the area-vector norm is the exact area
        area = sum(np.linalg.norm(a, axis=1).sum() for a in boundary_face_area_vectors(m).values())
        assert area == pytest.approx(float(area_fem), rel=1e-12)
    else:
        # boundary quads of the box stay planar (only interior nodes move)
        area = np.linalg.norm(boundary_face_area_vectors(m)[FaceType.QUAD], axis=1).sum()
        assert area == pytest.approx(float(area_fem), rel=1e-12)
