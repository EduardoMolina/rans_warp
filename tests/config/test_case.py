"""Tests of case files, the run driver and the ``rans-warp run`` command."""

import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import pyvista as pv

from rans_warp.cli import main
from rans_warp.config.case import CaseError, ParallelConfig, load_case, parse_case
from rans_warp.discretization.euler import BCKind
from rans_warp.io.mesh_io import read_mesh, write_mesh
from rans_warp.mesh.generators import box_mesh
from rans_warp.physics.gas import FreeStream
from rans_warp.post.fields import flow_fields
from rans_warp.solver.driver import build_discretization, build_distributed_discretization, initial_state, run_case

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
    ({"mesh": {"file": "m.su2"}, "flow": {"equations": "rans", "reynolds": 1e6},
      "turbulence": {"model": "sa-rc", "rc": False}}, "contradicts model"),
    ({"mesh": {"file": "m.su2"}, "flow": {"equations": "rans", "reynolds": 1e6},
      "turbulence": {"model": "sa-noft2", "ft2": True}}, "contradicts model"),
    ({"mesh": {"file": "m.su2"}, "flow": {"equations": "rans", "reynolds": 1e6},
      "turbulence": {"model": "sa-rc-rc"}}, "Unknown turbulence model"),
    ({"mesh": {"file": "m.su2"}, "reference": {"area": -1.0}}, r"Invalid \[reference\]"),
    ({"mesh": {"file": "m.su2"}, "reference": {"markers": "wing"}}, r"Invalid \[reference\]"),
    ({"mesh": {"file": "m.su2"}, "reference": {"markers": ["wing"]}, "boundaries": {"body": "slip_wall"}},
     r"\[reference\] markers \['wing'\]"),
    ({"mesh": {"file": "m.su2"}, "output": {"force_interval": -1}}, "force_interval"),
    ({"mesh": {"file": "m.su2"}, "output": {"restart_interval": -1}}, "restart_interval"),
    ({"mesh": {"file": "m.su2"}, "solver": {"restart_cfl": 10.0}}, "'restart_cfl' needs 'restart'"),
    ({"mesh": {"file": "m.su2"}, "solver": {"restart": "r.h5", "restart_cfl": -1.0}}, r"Invalid \[solver\]"),
    ({"mesh": {"file": "m.su2"}, "solver": {"initial_layer": 1.0}}, "initial_layer needs equations = 'rans'"),
    ({"mesh": {"file": "m.su2"}, "solver": {"initial_layer": -1.0}}, "initial_layer must be"),
    ({"mesh": {"file": "m.su2"}, "flow": {"equations": "navier_stokes"}}, "needs 'reynolds'"),
    ({"mesh": {"file": "m.su2"}, "flow": {"reynolds": 1e6}}, "only used with"),
    ({"mesh": {"file": "m.su2"}, "flow": {"equations": "navier_stokes", "reynolds": 1e6, "viscosity_law": "x"}},
     r"Invalid \[flow\]"),
    ({"mesh": {"file": "m.su2"}, "flow": {"fluid": "helium"}}, r"Invalid \[flow\].*unknown fluid 'helium'"),
    ({"mesh": {"file": "m.su2"}, "flow": {"gamma": 1.0}}, r"Invalid \[flow\].*gamma must be"),
    ({"mesh": {"file": "m.su2"}, "flow": {"gamma": "r134a"}}, r"Invalid \[flow\].*gamma must be"),
    ({"mesh": {"file": "m.su2"}, "walls": {"w": {"temperature": 1.0}}}, "needs viscous equations"),
    ({"mesh": {"file": "m.su2"}, "flow": {"equations": "navier_stokes", "reynolds": 1.0},
      "walls": {"w": {"speed": 1.0}}}, r"Unknown key\(s\) in \[walls.w\]"),
    ({"mesh": {"file": "m.su2"}, "flow": {"equations": "navier_stokes", "reynolds": 1.0},
      "walls": {"w": {"temperature": -1.0}}}, r"Invalid \[walls.w\]"),
    ({"mesh": {"file": "m.su2"}, "boundaries": {"w": "noslip"}}, "Unknown boundary condition"),
    ({"mesh": {"file": "m.su2"}, "solver": {"cfl": 3}}, r"Unknown key\(s\) in \[solver\]"),
    ({"mesh": {"file": "m.su2"}, "solver": {"preconditioner": "line", "ilu_precision": "single"}},
     r"Invalid \[solver\].*ilu_precision"),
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


def test_fluid():
    """The properties follow from the name, one by one replaced by values of the case; the default is air."""
    def flow(**kw):
        return parse_case({"mesh": {"file": "m.su2"}, "flow": {"equations": "navier_stokes", "reynolds": 1e6, "mach": 0.7, **kw}}).flow

    a = flow()
    assert (a.fluid, a.gamma, a.prandtl, a.sutherland_temperature) == ("air", 1.4, 0.72, 110.4)
    h = flow(fluid="R-134a", reference_temperature=302.98)
    assert (h.fluid, h.gamma, h.prandtl, h.sutherland_temperature) == ("r134a", 1.113, 0.683, 243.37)
    assert h.freestream().gamma == 1.113 and h.freestream().pressure == 1 / 1.113
    assert h.gas().prandtl == 0.683 and h.gas().sutherland_constant == pytest.approx(243.37 / 302.98)
    assert h.description == "r134a: gamma 1.113, Pr 0.683, Sutherland's constant 243.37 K"
    o = flow(fluid="r12", gamma=1.14, prandtl=0.8)
    assert (o.gamma, o.prandtl, o.sutherland_temperature) == (1.14, 0.8, 251.18)
    assert parse_case({"mesh": {"file": "m.su2"}, "flow": {"fluid": "r12"}}).flow.description == "r12: gamma 1.136"
    assert replace(h, mach=0.8).gamma == 1.113


@pytest.mark.parametrize("fluid, gamma", [("r12", 1.136), ("r134a", 1.113)])
def test_bscw_cases(fluid, gamma):
    """The flutter cases of the Benchmark Supercritical Wing in heavy gas differ from the one in air by the gas only."""
    folder = Path(__file__).resolve().parents[2] / "cases/bscw"
    air, case = load_case(folder / "case.toml"), load_case(folder / f"case_{fluid}.toml")
    assert (air.flow.fluid, air.flow.gamma) == ("air", 1.4) and (case.flow.fluid, case.flow.gamma) == (fluid, gamma)
    for part in ("mesh", "boundaries", "reference", "discretization", "turbulence", "solver", "lfd", "aeroelastic"):
        assert getattr(case, part) == getattr(air, part), part
    for key in ("equations", "mach", "alpha", "reynolds"):
        assert getattr(case.flow, key) == getattr(air.flow, key), key
    assert case.output.name == f"bscw_{fluid}"  # the files of one do not replace those of another
    # the speed of the sweep is the Mach number times the speed of sound of the gas
    molar = {"r12": 120.91, "r134a": 0.95 * 102.03 + 0.05 * 28.96}[fluid]  # kg/kmol; R-134a with 5 % air
    speed = np.sqrt(gamma * 8314.46 / molar * case.flow.reference_temperature) / 0.0254  # in/s
    assert case.flutter.velocity == pytest.approx(case.flow.mach * speed, rel=4e-3)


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
    assert set(files) == {"volume", "walls", "history", "restart", "summary"}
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
    assert summary["turbulence_model"] == "SA-neg-noft2"
    assert summary["forces"]["CD_viscous"] > 0.0  # skin friction drags the plate
    assert result.forces.CD == pytest.approx(summary["forces"]["CD"])


@pytest.mark.parametrize("variables", ["conservative", "primitive"])
def test_initial_layer(tmp_path, variables):
    """``initial_layer`` slows the initial flow near walls at the free-stream p and T, on one or two partitions."""
    from rans_warp.mesh.generators import flat_plate_mesh

    write_mesh(tmp_path / "plate.su2", flat_plate_mesh("hex", (3, 6, 8), beta_y=4.0))
    path = tmp_path / "case.toml"
    path.write_text(RANS_CASE.replace("[solver]", "[solver]\ninitial_layer = 0.05").replace(
        "[discretization]", f'[discretization]\nvariables = "{variables}"'))
    case = load_case(path)
    assert case.initial_layer == 0.05
    mesh = read_mesh(case.mesh.file)
    disc = build_discretization(case, mesh, device="cpu")
    U, U0 = disc.conservative(initial_state(case, disc)), disc.conservative(disc.freestream_state())
    f = np.tanh(disc.wall_distance / 0.05)
    assert f.min() == 0.0 and f.max() > 0.9
    np.testing.assert_allclose(U[:, 0], U0[:, 0], rtol=1e-12)
    np.testing.assert_allclose(U[:, 1:4], f[:, None] * U0[:, 1:4], atol=1e-12)
    np.testing.assert_allclose(U[:, 5], f * U0[:, 5], atol=1e-12)
    p, p0 = (u[:, 4] - 0.5 * np.sum(u[:, 1:4] ** 2, axis=1) / u[:, 0] for u in (U, U0))
    np.testing.assert_allclose(p, p0, rtol=1e-12)
    two = replace(case, parallel=ParallelConfig(partitions=2, devices=["cpu"]))
    dist = build_distributed_discretization(two, mesh)
    np.testing.assert_allclose(dist.conservative(initial_state(two, dist)), U, atol=1e-12)
    off = replace(case, initial_layer=0.0)
    np.testing.assert_array_equal(disc.conservative(initial_state(off, disc)), U0)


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


def _write_ns_case(tmp_path):
    from rans_warp.mesh.generators import flat_plate_mesh

    write_mesh(tmp_path / "plate.su2", flat_plate_mesh("hex", (3, 6, 6)))
    (tmp_path / "case.toml").write_text(NS_CASE)
    return tmp_path / "case.toml"


def _case_text(path, **subs):
    text = path.read_text()
    for old, new in subs.items():
        assert old in text
        text = text.replace(old, new)
    return text


def test_run_case_restart_continues_the_run(tmp_path, monkeypatch, capsys):
    """A case stopped after 4 steps and restarted from its restart file ([solver] restart) ends with
    the state of the uninterrupted run; the history file continues the first one; restart_interval
    writes the file during the run as well."""
    import json

    import rans_warp.solver.driver as driver
    from rans_warp.io.restart import read_restart

    path = _write_ns_case(tmp_path)
    full = run_case(load_case(path), verbose=False)
    assert full.solution.converged and len(full.solution.history) > 6

    written = []
    real = driver.write_restart

    def spy(p, data):
        written.append(data.iteration)
        return real(p, data)

    monkeypatch.setattr(driver, "write_restart", spy)
    path.write_text(_case_text(path, **{"max_iterations = 40": "max_iterations = 4", 'name = "plate"':
                                        'name = "part1"\nrestart_interval = 3'}))
    part1 = run_case(load_case(path), verbose=False)
    assert written == [3, 4]  # every 3 steps, and at the end
    r = read_restart(part1.files["restart"])
    assert part1.files["restart"] == tmp_path / "out" / "part1_restart.h5"
    assert r.iteration == 4 and r.cfl == full.solution.history[4].cfl and r.variables == "conservative"
    assert r.initial_residual == full.solution.initial_residual and r.equations == "navier_stokes"

    path.write_text(_case_text(path, **{
        "max_iterations = 4": "max_iterations = 40\nrestart = 'out/part1_restart.h5'",
        'name = "part1"': 'name = "part2"'}))
    case = load_case(path)
    assert case.restart.file == tmp_path / "out" / "part1_restart.h5" and case.restart.cfl is None
    part2 = run_case(case, verbose=True)
    assert "restart from" in capsys.readouterr().out
    assert part2.solution.converged and part2.solution.first_iteration == 4
    np.testing.assert_array_equal(part2.solution.U.numpy(), full.solution.U.numpy())
    with open(full.files["history"]) as fh:
        ref = list(csv.DictReader(fh))
    with open(part2.files["history"]) as fh:
        rows = list(csv.DictReader(fh))
    cols = ("iteration", "residual", "cfl", "relaxation", "linear_iterations", "operator")
    assert [[x[c] for c in cols] for x in rows] == [[x[c] for c in cols] for x in ref]
    summary = json.loads(part2.files["summary"].read_text())
    assert summary["iteration"] == len(ref) - 1 and summary["steps"] == len(ref) - 5
    assert summary["restarted_from"] == str(tmp_path / "out" / "part1_restart.h5")
    assert read_restart(part2.files["restart"]).history.count("\n") == len(ref) + 1  # header and every row


def test_cli_restart_options_and_mismatch(tmp_path, capsys):
    """--restart and --restart-cfl override the case file; a restart from another numbering is refused;
    a restart between variable sets converts the state."""
    from dataclasses import replace

    from rans_warp.config.case import RestartConfig

    path = _write_ns_case(tmp_path)
    path.write_text(_case_text(path, **{"max_iterations = 40": "max_iterations = 3"}))
    assert main(["--device", "cpu", "run", str(path), "--quiet"]) == 1  # not converged in 3 steps
    rfile = tmp_path / "out" / "plate_restart.h5"
    path.write_text(_case_text(path, **{'name = "plate"': 'name = "next"'}))
    assert main(["--device", "cpu", "run", str(path), "--quiet", "--restart", str(rfile),
                 "--restart-cfl", "123"]) == 1
    with open(tmp_path / "out" / "next_history.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert [int(x["iteration"]) for x in rows] == list(range(7))
    assert float(rows[4]["cfl"]) == 123.0
    assert main(["--device", "cpu", "run", str(path), "--quiet", "--restart-cfl", "5"]) == 2
    assert "--restart-cfl needs" in capsys.readouterr().err

    rcm = path.read_text().replace('file = "plate.su2"', 'file = "plate.su2"\nreorder = "rcm"')
    path.write_text(rcm)
    assert main(["--device", "cpu", "run", str(path), "--quiet", "--restart", str(rfile)]) == 2
    assert "node ordering" in capsys.readouterr().err

    path.write_text(_case_text(path, **{'reorder = "rcm"': 'reorder = "none"', "max_iterations = 3":
                                        "max_iterations = 40", "shock_capturing = false":
                                        'shock_capturing = false\nvariables = "primitive"'}))
    res = run_case(replace(load_case(path), restart=RestartConfig(rfile)), verbose=False)
    assert res.solution.converged and res.discretization.variables == "primitive"
    assert res.solution.first_iteration == 3


@pytest.mark.parametrize("tdata, rc, qcr, ft2", [
    ({}, False, False, True),
    ({"model": "sarc"}, True, False, True),
    ({"model": "saqcr"}, False, True, True),
    ({"model": "sa-rc-qcr"}, True, True, True),
    ({"model": "SA-neg-RC-QCR2000", "rc": True}, True, True, True),
    ({"model": "sa-neg", "rc": True, "qcr2000": True}, True, True, True),
    ({"model": "sa-noft2-qcr", "ft2": False}, False, True, False),
])
def test_turbulence_model_names(tdata, rc, qcr, ft2):
    """The model name and the rc/qcr2000/ft2 keys select the SA corrections."""
    case = parse_case({"mesh": {"file": "m.su2"}, "flow": {"equations": "rans", "reynolds": 1e6}, "turbulence": tdata})
    t = case.turbulence
    assert (t.rc, t.qcr2000, t.ft2) == (rc, qcr, ft2)


def test_reference_markers():
    """``[reference] markers`` selects the force markers."""
    case = parse_case({"mesh": {"file": "m.su2"}, "reference": {"markers": ["wing", "body"]},
                       "boundaries": {"wing": "slip_wall", "body": "slip_wall", "sym": "slip_wall"}})
    assert case.reference.markers == ("wing", "body")
    assert parse_case({"mesh": {"file": "m.su2"}}).reference.markers is None
