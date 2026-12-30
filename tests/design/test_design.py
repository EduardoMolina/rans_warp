"""Design problem: gradients at a deformed shape, constrained optimization, files and command line (milestone M14)."""

import csv
import importlib.util
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rans_warp.cli import main as cli
from rans_warp.config.case import CaseError, load_case, parse_case
from rans_warp.design.problem import DesignProblem
from rans_warp.design.sqp import EvaluationError
from rans_warp.io.mesh_io import read_mesh, write_mesh
from rans_warp.mesh.extrude import extrude_plane_mesh
from rans_warp.solver.driver import run_case
from rans_warp.solver.newton import NewtonResult

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "design_check.py"

CASE = """
[mesh]
file = "mesh.su2"
[output]
directory = "out"
name = "run"
[runtime]
device = "cpu"
[boundaries]
foil = "{wall}"
far = "farfield"
SIDE = "slip_wall"
[reference]
area = 0.2
moment_center = [0.25, 0.0, 0.0]
markers = ["foil"]
[design]
alpha = [0.0, 4.0]
max_iterations = 12
objective_tol = 1e-3
[design.ffd]
points = [6, 1, 2]
shape_limit = 0.05
[design.constraints]
CL = "baseline"
volume = {{ min = 1.0 }}
thickness = {{ min = 0.8, chord = [0.2, 0.7] }}
"""
EULER = CASE.format(wall="slip_wall") + """
[flow]
equations = "euler"
mach = 0.5
alpha = 2.0
[discretization]
shock_capturing = false
[solver]
max_iterations = 60
rel_tol = 1e-11
preconditioner = "iluk"
"""
LAMINAR = CASE.format(wall="no_slip_adiabatic") + """
[flow]
equations = "navier_stokes"
mach = 0.4
alpha = 2.0
reynolds = 500.0
[discretization]
shock_capturing = false
variables = "primitive"
viscous_strong_residual = false
[solver]
max_iterations = 60
rel_tol = 1e-11
preconditioner = "iluk"
"""


def foil_mesh(n=(48, 14), far=8.0, growth=2.5):
    """O-grid around a cambered section: a circle around the unit one, mapped by z + 1/z, so that both ends are round."""
    nt, nr = n
    t = 2.0 * np.pi * np.arange(nt) / nt
    r = 1.12 + (4.0 * far - 1.12) * np.expm1(growth * np.linspace(0, 1, nr + 1)) / np.expm1(growth)
    zeta = -0.05 + 0.06j + r[None, :] * np.exp(1j * t[:, None])
    z = zeta + 1.0 / zeta
    x0, x1 = z[:, 0].real.min(), z[:, 0].real.max()
    z = (z - x0) / (x1 - x0)
    i, j = np.meshgrid(np.arange(nt), np.arange(nr), indexing="ij")

    def node(a, b):
        return ((a % nt) * (nr + 1) + b).ravel()

    quads = np.stack([node(i, j), node(i, j + 1), node(i + 1, j + 1), node(i + 1, j)], axis=1)
    k = np.arange(nt)
    edges = {"foil": np.stack([node(k, 0), node(k + 1, 0)], axis=1), "far": np.stack([node(k, nr), node(k + 1, nr)], axis=1)}
    return extrude_plane_mesh(np.stack([z.real.ravel(), z.imag.ravel()], axis=1), np.zeros((0, 3), int), quads, edges, 0.2)


def _setup(path, text, **kw):
    write_mesh(path / "mesh.su2", foil_mesh(**kw))
    (path / "case.toml").write_text(text)
    case = load_case(path / "case.toml")
    res = run_case(case, verbose=False)
    assert res.solution.converged
    return path / "case.toml", case, res


@pytest.fixture(scope="module")
def euler(tmp_path_factory):
    return _setup(tmp_path_factory.mktemp("design_euler"), EULER)


@pytest.fixture(scope="module")
def laminar(tmp_path_factory):
    return _setup(tmp_path_factory.mktemp("design_laminar"), LAMINAR)


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("design_check", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _problem(case, res, **design):
    case = replace(case, design=replace(case.design, **design))
    return DesignProblem(case, res.mesh, res.solution.U.numpy(), res.solution.initial_residual)


@pytest.mark.parametrize("flow, variables", [("euler", "alpha,shape_1_0_1,shape_4_0_0"), ("laminar", "alpha,shape_4_0_0")])
def test_total_gradients(flow, variables, script, request, capsys):
    """The gate: at a shape deformed by up to 1 % of the chord, single variables and random directions."""
    toml, _, _ = request.getfixturevalue(flow)
    capsys.readouterr()
    code = script.main([str(toml), "--offset", "0.2", "--variables", variables, "--random", "1",
                        "--steps", "4e-3,2e-3", "--flow-tol", "1e-11", "--tol", "1e-4"])
    text = capsys.readouterr().out
    print(text)
    assert code == 0
    rows = [[c.strip() for c in ln.strip("|").split("|")] for ln in text.splitlines() if ln.startswith("| C")]
    assert len(rows) == 2 * (len(variables.split(",")) + 1) * 2
    for a, b in zip(rows, rows[2:]):
        if a[:2] == b[:2] and float(b[6]) > 1e-8 * abs(float(b[3])):  # second order, above round-off
            assert 3.2 < float(a[6]) / float(b[6]) < 5.0


def test_gate_reports_flows_that_do_not_converge(script, euler, capsys, monkeypatch):
    """The script ends with the residual that was reached, not with a traceback."""
    from rans_warp.design import problem

    ptc = problem.solve_ptc
    monkeypatch.setattr(problem, "solve_ptc", lambda disc, U, st, **kw: ptc(
        disc, U, replace(st, abs_tol=0.0, max_iterations=2), **kw))
    monkeypatch.setattr(problem, "solve_newton", lambda disc, U, *args, **kw: NewtonResult(U, 1.0, False))
    code = script.main([str(euler[0]), "--variables", "alpha", "--random", "0", "--flow-tol", "1e-30"])
    text = capsys.readouterr().out
    assert code == 1
    assert "FAILED: the flow did not converge: residual" in text
    assert "designs" not in text  # the shape did not change: no designs in between


def test_geometric_constraints(euler):
    """Values and Jacobian of volume and thickness against the deformed mesh; limits in the scaled problem."""
    from rans_warp.design.geometry import thickness_points, volume_weights

    _, case, res = euler
    p = _problem(case, res)
    assert p.constraint_names == ["CL", "volume", "thickness[0.2, 0.5]", "thickness[0.7, 0.5]"]
    assert p.constraint_limits[1:].tolist() == [[1.0, np.inf], [0.8, np.inf], [0.8, np.inf]]
    assert p.constraint_limits[0] == pytest.approx([res.forces.CL] * 2, rel=1e-9)
    assert p.constraint_values(p.baseline)[1:] == pytest.approx(1.0, abs=1e-14)
    d = p.start + 0.3 * p.scale * np.random.default_rng(0).uniform(-1, 1, len(p.names))
    point = p.flow(d)
    m = point.mesh
    c = p.constraint_values(point)
    w = volume_weights(m, ["foil"])
    assert c[1] == pytest.approx(w @ m.coords[:, 2] / p.volume, rel=1e-12)
    up, low = thickness_points(m, ["foil"], [0.2, 0.7], [0.5])
    # the FFD moves points of a face by the exact polynomial, the mesh by interpolation between its nodes
    assert c[2:] == pytest.approx((up - low)[:, 2] / p.thickness, rel=2e-3)
    _, J = p.scaled_gradients(d / p.scale)
    assert J[1:] @ (d / p.scale - p.scaled_start) == pytest.approx(c[1:] - 1.0, abs=1e-14)
    assert p.flow(d) is p.current and p.flow_solutions == 2


def test_large_change_and_failures(euler):
    """A large step needs intermediate designs or time steps and gives the flow of a fresh run; bad meshes are reported."""
    _, case, res = euler
    p = _problem(case, res)
    d = p.start.copy()
    d[0], d[1:] = 3.5, 0.8 * p.upper[1:] * np.where(np.arange(len(d) - 1) % 2, 1.0, -0.3)
    point = p.flow(d)
    from rans_warp.mesh.motion import displace_mesh

    u = np.zeros((len(p.motion.nodes), 3))
    u[:, 2] = p.variables.displacement_matrix(res.mesh.coords[p.motion.nodes]) @ d[1:]
    fresh = run_case(replace(case, flow=replace(case.flow, alpha=3.5)), displace_mesh(res.mesh, p.motion.displacement(u)),
                     verbose=False)
    assert point.values["CL"] == pytest.approx(fresh.forces.CL, rel=1e-6)
    d[1:] *= 40.0
    with pytest.raises(EvaluationError, match="inverts"):
        p.flow(d)
    q = _problem(replace(case, solver=replace(case.solver, max_iterations=1)), res, flow_tol=1e-10)
    q._continue = lambda d, disc: (None, 1.0, "")
    with pytest.raises(EvaluationError, match="did not converge"):
        q.flow(point.d)


def test_partitioned_gradients(euler):
    _, case, res = euler
    case = replace(case, adjoint=replace(case.adjoint, linear_tol=1e-11))
    out = []
    for n in (1, 2):
        p = _problem(replace(case, parallel=replace(case.parallel, partitions=n)), res, flow_tol=1e-11)
        d = p.start + 0.1 * p.scale
        out.append(p.gradients(p.flow(d), ["CL", "CD"]))
    for k in out[0]:
        assert out[1][k] == pytest.approx(out[0][k], rel=1e-6, abs=1e-6 * np.abs(out[0][k]).max())


def test_optimization_and_command_line(laminar, capsys, tmp_path):
    """Drag at constant lift, volume and thickness: feasible, better, stationary; files, restart and exit codes."""
    toml, case, res = laminar
    capsys.readouterr()
    code = cli(["design", str(toml)])
    text = capsys.readouterr().out
    print(text)
    out = case.output.directory
    data = json.loads((out / "run_design.json").read_text())
    a, b = data["baseline"], data["design"]
    assert code == 0 and data["converged"]
    assert a["coefficients"]["CD"] == pytest.approx(res.forces.CD, rel=1e-8)
    assert b["coefficients"]["CD"] < 0.999 * a["coefficients"]["CD"]
    assert b["coefficients"]["CL"] == pytest.approx(a["coefficients"]["CL"], rel=1e-3)
    assert b["constraints"]["volume"] >= 1.0 - 1e-6
    assert min(v for k, v in b["constraints"].items() if k.startswith("thick")) >= 0.8 - 1e-6
    with open(out / "run_design_history.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert int(rows[0]["accepted"]) == 1 and float(rows[-1]["CD"]) < float(rows[0]["CD"])

    # the written mesh and state are a converged solution of the case with the new angle of attack
    m = read_mesh(out / "run_design.cgns")
    new = replace(case, flow=replace(case.flow, alpha=b["alpha"]))
    from rans_warp.config.case import RestartConfig

    again = run_case(replace(new, restart=RestartConfig(out / "run_design_restart.h5"),
                             output=replace(case.output, directory=tmp_path)), m, verbose=False)
    assert again.solution.start_residual < 1.01e-8 * res.solution.initial_residual
    assert again.forces.CD == pytest.approx(b["coefficients"]["CD"], rel=1e-7)

    # continue from the last design: nothing left to gain
    saved = tmp_path / "first.json"
    saved.write_text((out / "run_design.json").read_text())
    assert cli(["design", str(toml), "--quiet", "--start", str(saved)]) == 0
    second = json.loads((out / "run_design.json").read_text())
    assert second["baseline"]["coefficients"] == pytest.approx(a["coefficients"], rel=1e-9)
    assert second["design"]["coefficients"]["CD"] == pytest.approx(b["coefficients"]["CD"], rel=5e-3)
    capsys.readouterr()
    assert cli(["design", str(toml), "--quiet", "--state", str(tmp_path / "none.h5")]) == 2
    assert cli(["design", str(toml), "--quiet", "--start", str(tmp_path / "none.json")]) == 2


@pytest.mark.parametrize("change, match", [
    ({"objective": "CDX"}, "unknown objective"),
    ({"alpha": [3.0, 1.0]}, "increasing"),
    ({"optimizer": "newton"}, "optimizer"),
    ({"markers": ["wing"]}, "no entry"),
    ({"speed": 1}, "Unknown key"),
    ({"ffd": {"points": [2, 1, 2]}}, "at least"),
    ({"ffd": {"box": 1}}, "design.ffd"),
    ({"ffd": {"twist_limit": 2.0}}, "twist"),
    ({"ffd": {"root": {"y": 0.0, "x": [0, 1], "z": [0, 1]}}}, "both root and tip"),
    ({"constraints": {"CD": 0.1}}, "objective"),
    ({"constraints": {"area": 0.1}}, "unknown constraint"),
    ({"constraints": {"CL": {"mim": 0.1}}}, "unknown key"),
    ({"constraints": {"CL": {"min": 0.2, "max": 0.1}}}, "larger"),
    ({"constraints": {"CL": "start"}}, "baseline"),
    ({"constraints": {"thickness": {"min": 1.0, "chord": [0.0]}}}, "stations"),
    ({"constraints": {"volume": {}}}, "min, max"),
])
def test_configuration_errors(change, match):
    base = {"mesh": {"file": "m.su2"}, "boundaries": {"foil": "slip_wall"}}
    assert parse_case(base).design is None
    parse_case({**base, "design": {}})
    with pytest.raises(CaseError, match=match):
        parse_case({**base, "design": change})


def test_linear_solver_options():
    """The adjoint solves of a design use the options of ``[adjoint]``."""
    options = {"preconditioner": "ilu0", "ilu_precision": "single", "linear_restart": 50}
    case = parse_case({"mesh": {"file": "m.su2"}, "adjoint": options})
    settings = DesignProblem._settings(SimpleNamespace(case=case), 1e-5)
    assert settings.linear_tol == 1e-5 and {k: getattr(settings, k) for k in options} == options
