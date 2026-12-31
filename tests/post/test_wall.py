"""y+ of the first nodes above the walls, and histories."""

from dataclasses import replace

import numpy as np
import pytest

from rans_warp.mesh.generators import box_mesh, cluster_toward_wall
from rans_warp.physics.viscous import ViscousGas
from rans_warp.post.history import read_history, spread, window
from rans_warp.post.wall import first_node_distance, wall_y_plus

PLATE = """
[mesh]
file = "plate.su2"

[flow]
equations = "rans"
mach = 0.2
reynolds = 2.0e5

[turbulence]
model = "sa-neg"

[boundaries]
plate = "no_slip_adiabatic"
symmetry = "slip_wall"
side = "slip_wall"
inflow = "farfield"
outflow = "pressure_outlet"
top = "pressure_outlet"

[discretization]
shock_capturing = false

[solver]
cfl_initial = 5.0
max_iterations = 3

[output]
directory = "out"
name = "plate"

[runtime]
device = "cpu"
"""


@pytest.mark.parametrize("kind", ["hex", "prism", "tet", "mixed"])
def test_first_node_distance(kind):
    """The lowest node of the cells around each wall node; without pyramid tips, the height of the first layer."""
    m = cluster_toward_wall(box_mesh(kind, 4), axis=1, beta=3.0)
    d = m.coords[:, 1]
    first = first_node_distance(m.cells.values(), d)
    for i in np.nonzero(d == 0.0)[0]:
        around = np.concatenate([d[c[(c == i).any(axis=1)]].ravel() for c in m.cells.values()])
        assert first[i] == around[around > 0.0].min()
    assert np.all(first[d > 0.0] == 0.0)
    if kind != "mixed":
        np.testing.assert_allclose(first[d == 0.0], np.unique(np.round(d, 12))[1], rtol=1e-9)


def test_y_plus_formula():
    """The dimensional definition with SI numbers, for a hot, thin gas at the wall."""
    m = box_mesh("hex", 2)
    n, d = m.n_nodes, m.coords[:, 1] * 1e-4
    gas = ViscousGas(reynolds=2.0e6, reference_temperature=300.0, sutherland_temperature=110.4)
    mach, rho, T, cf = 0.8, 0.7, 1.3, 0.004
    y_plus = wall_y_plus(m.cells.values(), d, np.full(n, rho), np.full(n, rho * T / 1.4), np.tile([0.6 * cf, 0.0, -0.8 * cf], (n, 1)), gas)

    a, rho_inf = 347.2, 1.2
    mu_inf = rho_inf * mach * a / gas.reynolds  # one grid unit is one metre
    mu_w = mu_inf * T**1.5 * (300.0 + 110.4) / (300.0 * T + 110.4)
    tau = cf * 0.5 * rho_inf * (mach * a) ** 2
    expected = rho * rho_inf * np.sqrt(tau / (rho * rho_inf)) * 0.5e-4 / mu_w
    np.testing.assert_allclose(y_plus[d == 0.0], expected, rtol=1e-9)
    assert np.all(y_plus[d > 0.0] == 0.0)


def test_wall_node_without_a_node_above():
    """A cell with all its nodes on the wall gives no distance."""
    first = first_node_distance([np.array([[0, 1, 2, 3], [1, 2, 3, 4]])], np.array([0.0, 0.0, 0.0, 0.0, 0.2]))
    assert np.isnan(first[0]) and np.all(first[1:4] == 0.2) and first[4] == 0.0


def test_solver_output_has_y_plus(tmp_path):
    """The field of the solver, on one and two partitions, against the formula from the written volume file."""
    import pyvista as pv
    from rans_warp.config.case import ParallelConfig, load_case
    from rans_warp.io.mesh_io import write_mesh
    from rans_warp.mesh.generators import flat_plate_mesh
    from rans_warp.solver.driver import run_case

    write_mesh(tmp_path / "plate.su2", flat_plate_mesh("hex", (3, 6, 8), beta_y=4.0))
    (tmp_path / "case.toml").write_text(PLATE)
    case = load_case(tmp_path / "case.toml")
    for parallel in (case.parallel, ParallelConfig(partitions=2, devices=["cpu"])):
        res = run_case(replace(case, parallel=parallel), verbose=False)
        vol = pv.read(res.files["volume"])
        q = vol.point_data
        again = wall_y_plus(vol.cells_dict.values(), q["wall_distance"], q["density"], q["pressure"], q["skin_friction"], case.flow.gas())
        np.testing.assert_allclose(q["y_plus"], again, rtol=1e-6)
        wall = q["wall_distance"] == 0.0
        assert np.all(q["y_plus"][wall] > 0.0) and np.all(q["y_plus"][~wall] == 0.0)
        assert pv.read(res.files["walls"]).point_data["y_plus"].max() == pytest.approx(q["y_plus"].max())


def test_history(tmp_path):
    f = tmp_path / "h.csv"
    f.write_text("iteration,residual,CL,operator,rejections\n0,2.0,,,\n1,1.0,0.5,jfnk,\n2,0.5,0.7,assembled,\"a, b\"\n3,0.4,0.6,jfnk,\n")
    h = read_history(f)
    assert h["residual"].tolist() == [2.0, 1.0, 0.5, 0.4] and np.isnan(h["CL"][0])
    assert h["rejections"][2] == "a, b"
    assert spread(h, "CL", 50) == pytest.approx(0.2) and spread(h, "CL") == spread(h, "CL", 2) == pytest.approx(0.1)
    assert [window({"residual": np.ones(n)}) for n in (4, 61, 1000)] == [2, 15, 50]
    assert np.isnan(spread(h, "CD")) and np.isnan(spread(h, "CL", 1))
    f.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="not a convergence history"):
        read_history(f)
