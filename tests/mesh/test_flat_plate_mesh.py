"""Tests of the flat-plate boundary-layer mesh generator (milestone M5)."""

import numpy as np
import pytest

from rans_warp.mesh.generators import flat_plate_mesh
from rans_warp.mesh.topology import check_boundary


@pytest.mark.parametrize("kind", ["hex", "tet", "prism", "pyramid"])
def test_flat_plate_mesh(kind):
    m = flat_plate_mesh(kind, (4, 8, 6), length=2.0, upstream=0.5, height=0.8)
    m.validate()
    assert check_boundary(m).ok
    bc = {mk.name: mk.bc_type for mk in m.markers}
    assert bc == {"inflow": "BCFarfield", "outflow": "BCFarfield", "top": "BCFarfield",
                  "symmetry": "BCSymmetryPlane", "plate": "BCWallViscous", "side": "BCSymmetryPlane"}
    lo, hi = m.bounding_box()
    np.testing.assert_allclose(lo[:2], [-0.5, 0.0])
    np.testing.assert_allclose(hi[:2], [2.0, 0.8])
    plate = m.coords[m.boundary_nodes(["plate"])]
    sym = m.coords[m.boundary_nodes(["symmetry"])]
    assert np.all(plate[:, 1] == 0.0) and plate[:, 0].min() == 0.0 and plate[:, 0].max() == 2.0
    assert np.all(sym[:, 0] <= 0.0)
    # clustering toward the plate and the leading edge
    y = np.unique(m.coords[:, 1])
    assert y[1] - y[0] < 0.2 * (y[-1] - y[-2])
    x = np.unique(m.coords[m.coords[:, 1] == 0.0, 0])
    k = np.searchsorted(x, 0.0)
    assert x[k + 1] - x[k] < x[-1] - x[-2] and x[k] - x[k - 1] < x[1] - x[0]


def test_flat_plate_mesh_options():
    m = flat_plate_mesh("hex", (2, 4, 3), beta_x=0.0, beta_y=0.0, width=0.1)
    assert np.allclose(np.diff(np.unique(m.coords[:, 1])), 0.5 / 3)
    assert np.isclose(m.coords[:, 2].max(), 0.1)
    with pytest.raises(ValueError):
        flat_plate_mesh("mixed")
    with pytest.raises(ValueError):
        flat_plate_mesh("hex", (0, 4, 4))
