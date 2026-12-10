"""Tests of case files, the run driver and the ``rans-warp run`` command."""

import csv
from pathlib import Path

import numpy as np
import pytest
import pyvista as pv

from rans_warp.cli import main
from rans_warp.config.case import CaseError, load_case, parse_case
from rans_warp.discretization.euler import BCKind
from rans_warp.io.mesh_io import write_mesh
from rans_warp.mesh.generators import box_mesh
from rans_warp.physics.gas import FreeStream
from rans_warp.post.fields import flow_fields
from rans_warp.solver.driver import run_case

CASE = """
[mesh]
file = "box.su2"

[flow]
mach = 0.6
alpha = 2.0

[boundaries]
xmin = "farfield"
xmax = "farfield"
ymin = "slip_wall"
ymax = "slip_wall"
zmin = "farfield"
cap = "farfield"

[discretization]
shock_capturing = false

[solver]
cfl_initial = 50.0
max_iterations = 30
rel_tol = 1e-9

[output]
directory = "out"
name = "box"

[runtime]
device = "cpu"
"""


def test_parse_case(tmp_path):
    (tmp_path / "case.toml").write_text(CASE)
    case = load_case(tmp_path / "case.toml")
    assert case.mesh.file == (tmp_path / "box.su2").resolve()
    assert case.flow.mach == 0.6 and case.flow.freestream().alpha == 2.0
    assert case.boundaries["ymin"] is BCKind.SLIP_WALL
    assert case.discretization.shock_capturing is False
    assert case.solver.cfl_initial == 50.0 and case.solver.max_iterations == 30
    assert case.output.directory == (tmp_path / "out").resolve() and case.output.name == "box"
    assert case.device == "cpu"


@pytest.mark.parametrize("data, match", [
    ({"mesh": {"file": "m.su2"}, "bogus": {}}, "Unknown section"),
    ({"flow": {}}, "needs a 'file'"),
    ({"mesh": {"file": "m.su2", "scale": 2}}, r"Unknown key\(s\) in \[mesh\]"),
    ({"mesh": {"file": "m.su2", "reorder": "metis"}}, r"Invalid \[mesh\]"),
    ({"mesh": {"file": "m.su2"}, "flow": {"equations": "k-epsilon"}}, "Unsupported equations"),
    ({"mesh": {"file": "m.su2"}, "flow": {"equations": "rans"}}, "needs 'reynolds'"),
    ({"mesh": {"file": "m.su2"}, "turbulence": {"chi_inf": 3.0}}, r"\[turbulence\] needs equations"),
    ({"mesh": {"file": "m.su2"}, "flow": {"equations": "rans", "reynolds": 1e6}, "turbulence": {"model": "sst"}},
     "Unknown turbulence model"),
    ({"mesh": {"file": "m.su2"}, "flow": {"equations": "rans", "reynolds": 1e6}, "turbulence": {"cb1": 0.2}},
     r"Unknown key\(s\) in \[turbulence\]"),
    ({"mesh": {"file": "m.su2"}, "reference": {"area": -1.0}}, r"Invalid \[reference\]"),
    ({"mesh": {"file": "m.su2"}, "output": {"force_interval": -1}}, "force_interval"),
    ({"mesh": {"file": "m.su2"}, "flow": {"equations": "navier_stokes"}}, "needs 'reynolds'"),
    ({"mesh": {"file": "m.su2"}, "flow": {"reynolds": 1e6}}, "only used with"),
    ({"mesh": {"file": "m.su2"}, "flow": {"equations": "navier_stokes", "reynolds": 1e6, "viscosity_law": "x"}},
     r"Invalid \[flow\]"),
    ({"mesh": {"file": "m.su2"}, "walls": {"w": {"temperature": 1.0}}}, "needs viscous equations"),
    ({"mesh": {"file": "m.su2"}, "flow": {"equations": "navier_stokes", "reynolds": 1.0},
      "walls": {"w": {"speed": 1.0}}}, r"Unknown key\(s\) in \[walls.w\]"),
    ({"mesh": {"file": "m.su2"}, "flow": {"equations": "navier_stokes", "reynolds": 1.0},
      "walls": {"w": {"temperature": -1.0}}}, r"Invalid \[walls.w\]"),
    ({"mesh": {"file": "m.su2"}, "boundaries": {"w": "noslip"}}, "Unknown boundary condition"),
    ({"mesh": {"file": "m.su2"}, "solver": {"cfl": 3}}, r"Unknown key\(s\) in \[solver\]"),
    ({"mesh": {"file": "m.su2"}, "discretization": {"stabilization": "gls"}}, r"Invalid \[discretization\]"),
    ({"mesh": {"file": "m.su2"}, "runtime": {"threads": 4}}, r"Unknown key\(s\) in \[runtime\]"),
    ({"mesh": {"file": "m.su2"}, "flow": {"mach": -1.0}}, None),
])
def test_case_errors(data, match):
    if match is None:  # invalid free stream is caught when it is built
        with pytest.raises(ValueError):
            parse_case(data).flow.freestream()
        return
    with pytest.raises(CaseError, match=match):
        parse_case(data)


def test_bad_toml(tmp_path):
    (tmp_path / "bad.toml").write_text("[mesh\nfile=")
    with pytest.raises(CaseError):
        load_case(tmp_path / "bad.toml")


def test_flow_fields():
    fs = FreeStream(mach=0.8, alpha=3.0)
    f = flow_fields(np.tile(fs.state, (4, 1)), fs)
    np.testing.assert_allclose(f["density"], 1.0)
    np.testing.assert_allclose(f["mach"], 0.8)
    np.testing.assert_allclose(f["cp"], 0.0, atol=1e-14)
    np.testing.assert_allclose(f["entropy"], 0.0, atol=1e-14)
    np.testing.assert_allclose(f["velocity"], np.tile(fs.velocity, (4, 1)))
    assert not np.any(flow_fields(np.tile(FreeStream(mach=0.0).state, (2, 1)), FreeStream(mach=0.0))["cp"])


def _write_case(tmp_path):
    write_mesh(tmp_path / "box.su2", box_mesh("mixed", 3, perturb=0.1))
    (tmp_path / "case.toml").write_text(CASE)
    return tmp_path / "case.toml"


def test_run_case_writes_output(tmp_path, capsys):
    result = run_case(load_case(_write_case(tmp_path)))
    assert result.solution.converged
    files = result.files
    assert set(files) == {"volume", "walls", "history", "summary"}
    grid = pv.read(files["volume"])
    assert grid.n_points == result.mesh.n_nodes
    for name in ("density", "velocity", "pressure", "mach", "cp", "entropy"):
        assert name in grid.point_data
    walls = pv.read(files["walls"])
    assert walls.n_cells == sum(result.mesh.marker_face_counts()[m] for m in ("ymin", "ymax"))
    with open(files["history"]) as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == len(result.solution.history) + 1
    assert "converged" in capsys.readouterr().out


def test_cli_run(tmp_path):
    path = _write_case(tmp_path)
    assert main(["--device", "cpu", "run", str(path), "--quiet"]) == 0
    assert (tmp_path / "out" / "box.vtu").exists()
    assert Path(tmp_path / "out" / "box_history.csv").exists()


NS_CASE = """
[mesh]
file = "plate.su2"

[flow]
equations = "navier_stokes"
mach = 0.3
reynolds = 500.0
viscosity_law = "constant"

[boundaries]                         # SU2 files carry no BC types
plate = "no_slip_isothermal"
symmetry = "slip_wall"
side = "slip_wall"
inflow = "farfield"
outflow = "farfield"
top = "farfield"

[walls.plate]
temperature = 1.05
velocity = [0.0, 0.0, 0.0]

[discretization]
shock_capturing = false

[solver]
max_iterations = 40
rel_tol = 1e-6
preconditioner = "line_gs"

[output]
directory = "out"
name = "plate"

[runtime]
device = "cpu"
"""


def test_navier_stokes_case(tmp_path):
    from rans_warp.discretization.navier_stokes import NavierStokesDiscretization
    from rans_warp.mesh.generators import flat_plate_mesh

    write_mesh(tmp_path / "plate.su2", flat_plate_mesh("hex", (3, 6, 6)))
    (tmp_path / "case.toml").write_text(NS_CASE)
    case = load_case(tmp_path / "case.toml")
    assert case.flow.viscous and case.flow.gas().reynolds == 500.0 and case.flow.gas().law_id == 0
    assert case.walls["plate"].temperature == 1.05
    result = run_case(case, verbose=False)
    disc = result.discretization
    assert isinstance(disc, NavierStokesDiscretization) and result.solution.converged
    assert disc.bc_kinds["plate"] is BCKind.NO_SLIP_ISOTHERMAL
    walls = pv.read(result.files["walls"])
    assert "skin_friction" in walls.point_data
    cf = walls.point_data["skin_friction"]
    assert np.nanmax(cf[:, 0]) > 0.0  # the flow drags the plate downstream


RANS_CASE = NS_CASE.replace('equations = "navier_stokes"', 'equations = "rans"').replace(
    "reynolds = 500.0", "reynolds = 2.0e5\nsutherland_temperature = 110.33").replace(
    'viscosity_law = "constant"', 'viscosity_law = "sutherland"').replace(
    'plate = "no_slip_isothermal"', 'plate = "no_slip_adiabatic"').replace(
    "[walls.plate]\ntemperature = 1.05\nvelocity = [0.0, 0.0, 0.0]\n", "").replace(
    "max_iterations = 40\nrel_tol = 1e-6", "max_iterations = 4\nrel_tol = 1e-12") + """
[turbulence]
model = "SA-neg"
chi_inf = 3.0
ft2 = false

[reference]
area = 0.05
length = 1.0
moment_center = [0.25, 0.0, 0.0]
"""


def test_rans_case(tmp_path):
    """A few RANS steps on a flat plate: discretization, outputs, forces in the history and summary."""
    import json

    from rans_warp.discretization.rans import RANSDiscretization
    from rans_warp.mesh.generators import flat_plate_mesh

    write_mesh(tmp_path / "plate.su2", flat_plate_mesh("hex", (3, 6, 8), beta_y=4.0))
    (tmp_path / "case.toml").write_text(RANS_CASE)
    case = load_case(tmp_path / "case.toml")
    assert case.flow.equations == "rans" and case.turbulence.ft2 is False and case.turbulence.chi_inf == 3.0
    assert case.flow.gas().sutherland_temperature == 110.33
    assert case.reference.moment_center == (0.25, 0.0, 0.0) and case.discretization.viscous_strong_residual
    result = run_case(case, verbose=False)
    disc = result.discretization
    assert isinstance(disc, RANSDiscretization) and disc.viscous_strong_residual
    assert len(result.solution.history) == 4
    vol = pv.read(result.files["volume"])
    for name in ("nut", "eddy_viscosity", "wall_distance"):
        assert name in vol.point_data
    assert np.all(vol.point_data["nut"][disc.wall_nodes] == 0.0)
    with open(result.files["history"]) as fh:
        rows = list(csv.DictReader(fh))
    assert {"CL", "CD", "CM"} <= set(rows[0]) and rows[-1]["CD"] != ""
    summary = json.loads(result.files["summary"].read_text())
    assert summary["equations"] == "rans" and summary["forces"]["CD"] > 0.0
    assert summary["forces"]["CD_viscous"] > 0.0  # skin friction drags the plate
    assert result.forces.CD == pytest.approx(summary["forces"]["CD"])


def test_run_case_rcm_same_forces(tmp_path):
    """RCM renumbering changes the node order only: same forces, same number of steps."""
    path = _write_case(tmp_path)
    base = run_case(load_case(path), verbose=False)
    text = path.read_text().replace('file = "box.su2"', 'file = "box.su2"\nreorder = "rcm"')
    path.write_text(text.replace('name = "box"', 'name = "box_rcm"'))
    rcm = run_case(load_case(path), verbose=False)
    assert rcm.solution.converged
    assert not np.array_equal(rcm.mesh.coords, base.mesh.coords)
    np.testing.assert_allclose(sorted(map(tuple, rcm.mesh.coords)), sorted(map(tuple, base.mesh.coords)))
    for k, v in base.forces.as_dict().items():
        assert abs(rcm.forces.as_dict()[k] - v) < 1e-8 * max(1.0, abs(v))
