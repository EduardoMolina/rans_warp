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
    ({"mesh": {"file": "m.su2"}, "flow": {"equations": "rans"}}, "Unsupported equations"),
    ({"mesh": {"file": "m.su2"}, "flow": {"equations": "navier_stokes"}}, "needs 'reynolds'"),
    ({"mesh": {"file": "m.su2"}, "flow": {"reynolds": 1e6}}, "only used with"),
    ({"mesh": {"file": "m.su2"}, "flow": {"equations": "navier_stokes", "reynolds": 1e6, "viscosity_law": "x"}},
     r"Invalid \[flow\]"),
    ({"mesh": {"file": "m.su2"}, "walls": {"w": {"temperature": 1.0}}}, "needs equations"),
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
    assert set(files) == {"volume", "walls", "history"}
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
