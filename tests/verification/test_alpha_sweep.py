"""The angle-of-attack sweep (``scripts/alpha_sweep.py``) and the reports (``scripts/report.py``)."""

import base64
import gzip
import importlib.util
import json
import tomllib
from pathlib import Path

import numpy as np
import pytest

from rans_warp.io.mesh_io import write_mesh
from rans_warp.io.restart import read_restart
from rans_warp.mesh.generators import flat_plate_mesh
from rans_warp.post.history import read_history

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
CASE = """# a note about the original case
[mesh]
file = "plate.su2"

[flow]
equations = "rans"
mach = 0.2
alpha = 0.0        # degrees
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
variables = "primitive"
shock_capturing = false

[solver]
cfl_initial = 5.0
max_iterations = 6
rel_tol = 1e-12

[output]
directory = "out"
name = "plate_a0"

[runtime]
device = "cpu"
"""


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[name] = mod  # dataclasses look their module up
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def sweep():
    return _load("alpha_sweep")


@pytest.fixture(scope="module")
def report():
    return _load("report")


def test_alphas(sweep):
    assert sweep.parse_alphas(["10:35:5"]) == [10.0, 15.0, 20.0, 25.0, 30.0, 35.0]
    assert sweep.parse_alphas(["-4:0:2", "0.5", "3:1:-1"]) == [-4.0, -2.0, 0.0, 0.5, 3.0, 2.0, 1.0]
    assert sweep.parse_alphas(["0:0.3:0.1"]) == [0.0, 0.1, 0.2, 0.3]
    for bad in (["1:2"], ["1:2:-1"], ["1:2:0"], ["x"], ["1", "0:2:1"]):
        with pytest.raises(ValueError):
            sweep.parse_alphas(bad)
    assert [sweep.tag(a) for a in (15.0, 2.5, -4.0)] == ["a15", "a2p5", "am4"]


def test_set_keys(sweep):
    text = sweep.set_keys(CASE, {("flow", "alpha"): 5.0, ("solver", "restart"): "a b.h5", ("adjoint", "ilu_fill"): 2})
    expected = tomllib.loads(CASE)
    expected["flow"]["alpha"], expected["solver"]["restart"], expected["adjoint"] = 5.0, "a b.h5", {"ilu_fill": 2}
    assert tomllib.loads(text) == expected
    assert "original case" not in text and 'model = "sa-neg"' in text
    with pytest.raises(ValueError):  # not one key per line
        sweep.set_keys('flow = {alpha = 1.0}\n[mesh]\nfile = "x"\n', {("flow", "alpha"): 2.0})


def test_plan_of_tc1(sweep, capsys):
    """The case of the workshop: names of its own run are kept, and a dry run writes nothing."""
    case = SCRIPTS.parent / "cases" / "HLPW6-TC1" / "case.toml"
    before = sorted(case.parent.iterdir())
    assert sweep.main([str(case), "--alphas", "10:35:5", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "tc1_4a_a10 " in out and "tc1_4a_a35 " in out and "from 30 deg, CFL 1" in out
    assert sorted(case.parent.iterdir()) == before


@pytest.fixture(scope="module")
def runs(tmp_path_factory, sweep):
    """A sweep over two angles of a small turbulent plate."""
    path = tmp_path_factory.mktemp("sweep")
    mesh = flat_plate_mesh("hex", (3, 6, 8), beta_y=4.0)
    mesh.coords[:] = mesh.coords[:, [0, 2, 1]] * [1.0, -1.0, 1.0]  # turned: the plate is seen along z
    write_mesh(path / "plate.su2", mesh)
    (path / "case.toml").write_text(CASE)
    assert sweep.main([str(path / "case.toml"), "--alphas", "0", "2", "--quiet"]) == 0
    return path


def test_sweep_continues_from_the_angle_before(runs, sweep, capsys):
    out = runs / "out"
    first, second = read_restart(out / "plate_a0_restart.h5"), read_restart(out / "plate_a2_start.h5")
    np.testing.assert_array_equal(first.state, second.state)
    assert second.iteration == 0 and second.history == "" and second.cfl == 5.0
    assert second.initial_residual == first.initial_residual  # the target does not move
    case = tomllib.loads((runs / "case_a2.toml").read_text())
    assert case["flow"]["alpha"] == 2.0 and case["output"]["name"] == "plate_a2"
    assert case["solver"]["restart"] == str(out / "plate_a2_start.h5") and case["solver"]["restart_cfl"] == 5.0
    assert "restart" not in tomllib.loads((runs / "case_a0.toml").read_text())["solver"]
    h = read_history(out / "plate_a2_history.csv")
    assert h["iteration"].tolist() == list(range(7)) and h["cfl"][1] == 5.0  # its own steps only
    s = json.loads((out / "plate_a2_summary.json").read_text())
    assert s["alpha"] == 2.0 and not s["converged"]
    rows = (out / "plate_sweep.csv").read_text().splitlines()
    assert rows[0].startswith("alpha,CL,CD,CM") and [r.split(",")[0] for r in rows[1:]] == ["0.0", "2.0"]

    # again: finished angles are kept; an interrupted one goes on from its restart file
    stamp = (out / "plate_a0_summary.json").stat().st_mtime_ns
    (out / "plate_a2_summary.json").unlink()
    capsys.readouterr()
    assert sweep.main([str(runs / "case.toml"), "--alphas", "0", "2", "--quiet"]) == 0
    text = capsys.readouterr().out
    assert "finished, not run again" in text and "interrupted, continues" in text and text.count("NOT CONVERGED") == 3
    assert (out / "plate_a0_summary.json").stat().st_mtime_ns == stamp
    assert read_history(out / "plate_a2_history.csv")["iteration"].tolist() == list(range(13))


def test_sweep_stops_at_a_crash(tmp_path, sweep, capsys):
    (tmp_path / "case.toml").write_text(CASE)  # no grid file
    assert sweep.main([str(tmp_path / "case.toml"), "--alphas", "0", "2", "--quiet"]) == 1
    err = capsys.readouterr().err
    assert "STOPPED: 0 deg stopped with exit code 1" in err and "plate_a0.log" in err
    assert "plate.su2" in (tmp_path / "out" / "plate_a0.log").read_text()
    assert not (tmp_path / "case_a2.toml").exists()


def _data(path):
    text = path.read_text(encoding="utf-8")
    assert "__DATA__" not in text and "http" not in text.replace("http://www.w3.org/2000/svg", "")  # no network
    return json.loads(text.split('id="data">', 1)[1].split("</script>", 1)[0])


def _decode(view, nx, ny):
    """As the page does it."""
    raw = np.frombuffer(gzip.decompress(base64.b64decode(view["data"])), dtype=np.uint8).astype(np.int64)
    code = np.cumsum((raw[:nx * ny] + 256 * raw[nx * ny:]).reshape(ny, nx), axis=1) % 65536
    return np.where(code > 0, view["min"] + (code - 1) / 4094 * (view["max"] - view["min"]), np.nan)


def test_picture_encoding(report):
    a = np.random.default_rng(1).normal(size=(7, 30)) * 50.0
    a[2, 3:9] = a[4, 0] = a[5, -1] = np.nan
    b = _decode(report.encode(a), 30, 7)
    assert np.array_equal(np.isnan(a), np.isnan(b))
    assert np.nanmax(np.abs(a - b)) <= 0.51 * (np.nanmax(a) - np.nanmin(a)) / 4094
    assert np.all(np.isnan(_decode(report.encode(np.full((2, 2), np.nan)), 2, 2)))


def test_reports(runs, report, capsys):
    import pyvista as pv

    cases = [str(runs / f"case_a{a}.toml") for a in (0, 2)]
    y = float(pv.read(runs / "out" / "plate_a0_walls.vtp").points[:, 1].mean())
    assert report.main([*cases, "--y", str(y), "99", "--size", "120"]) == 0
    text = capsys.readouterr().out
    assert "y = 99 is outside the surface" in text and "plate_sweep_report.html" in text
    d = _data(runs / "out" / "plate_a2_report.html")
    assert d["status"]["label"] == "Not converged" and d["history"]["coefficients"] == ["CL", "CD", "CM"]
    assert d["history"]["residual"][0] < 1.0  # over the first residual of the first angle
    assert ["no slip, adiabatic", "plate", "yes"] in d["boundaries"]["rows"]
    m = d["maps"]
    assert [f["key"] for f in m["fields"]] == ["cp", "cf", "y_plus"] and m["stations"] == [y]
    walls = pv.read(runs / "out" / "plate_a2_walls.vtp")  # with the slip walls
    plate = walls.point_data["y_plus"] > 0.0
    img = _decode(m["fields"][2]["upper"], m["nx"], m["ny"])
    assert np.nanmax(img) <= walls.point_data["y_plus"].max() * (1 + 1e-6)
    assert m["extent"][0] == pytest.approx(walls.points[plate, 0].min(), abs=1e-6)  # only the no-slip plate
    s = _data(runs / "out" / "plate_sweep_report.html")
    assert [a["alpha"] for a in s["sweep"]["angles"]] == [0.0, 2.0] and s["sweep"]["table"]["rows"][1][0]["href"] == "plate_a2_report.html"


def test_report_errors_and_older_runs(runs, report, tmp_path, capsys):
    """A run at another angle than the case, a missing run, and y+ from the volume file."""
    import pyvista as pv

    text = (runs / "case_a0.toml").read_text()
    (runs / "other.toml").write_text(text.replace("alpha = 0.0", "alpha = 1.0"))
    (runs / "none.toml").write_text(text.replace("plate_a0", "none"))
    assert report.main([str(runs / "other.toml"), str(runs / "none.toml")]) == 1
    err = capsys.readouterr().err
    assert "the run in" in err and "was at 0" in err and "no finished run" in err

    walls = pv.read(runs / "out" / "plate_a0_walls.vtp")
    expected = walls.point_data["y_plus"].copy()
    del walls.point_data["y_plus"]
    old = runs / "old"
    old.mkdir()
    walls.save(old / "plate_a0_walls.vtp")
    for name in ("plate_a0.vtu", "plate_a0_summary.json", "plate_a0_history.csv"):
        (old / name).write_bytes((runs / "out" / name).read_bytes())
    (runs / "old.toml").write_text(text.replace('"out"', '"old"'))
    run = report.load_run(runs / "old.toml")
    same = np.isin(walls.point_data["node_id"], run.walls.point_data["node_id"])
    assert run.walls.n_points < walls.n_points
    order = np.argsort(run.walls.point_data["node_id"])
    np.testing.assert_allclose(run.walls.point_data["y_plus"][order], expected[same][np.argsort(walls.point_data["node_id"][same])], rtol=1e-6)
    (old / "plate_a0.vtu").unlink()
    assert "y_plus" not in report.load_run(runs / "old.toml").walls.point_data


def test_report_of_a_wall_function(tmp_path, report):
    """Walls with wall functions are in the surface plots, with y+ of the law of the wall, next to no-slip walls."""
    import pyvista as pv
    from rans_warp.config.case import load_case
    from rans_warp.solver.driver import run_case

    mesh = flat_plate_mesh("hex", (3, 6, 8), first_spacing=2e-3)
    mesh.coords[:] = mesh.coords[:, [0, 2, 1]] * [1.0, -1.0, 1.0]
    write_mesh(tmp_path / "plate.su2", mesh)
    (tmp_path / "case.toml").write_text(CASE.replace('plate = "no_slip_adiabatic"', 'plate = "wall_function"').replace(
        'symmetry = "slip_wall"', 'symmetry = "no_slip_adiabatic"').replace("max_iterations = 6", "max_iterations = 2"))
    res = run_case(load_case(tmp_path / "case.toml"), verbose=False)
    disc, field = res.discretization, pv.read(res.files["volume"]).point_data["y_plus"]
    law, wall = disc.wall_function_nodes, np.isin(np.arange(disc.mesh.n_nodes), disc.wall_nodes)
    assert 0 < len(law) < np.count_nonzero(wall)
    np.testing.assert_allclose(field[law], disc.wall_y_plus(res.solution.U), rtol=1e-6)
    assert np.all(field[wall] > 0.0) and np.all(field[~wall] == 0.0)

    assert report.main([str(tmp_path / "case.toml"), "--size", "60"]) == 0
    d = _data(res.files["walls"].with_name("plate_a0_report.html"))
    assert ["wall function", "plate", "yes"] in d["boundaries"]["rows"] and ["no slip, adiabatic", "symmetry", "yes"] in d["boundaries"]["rows"]
    assert [f["key"] for f in d["maps"]["fields"]] == ["cp", "cf", "y_plus"] and d["maps"]["names"]
