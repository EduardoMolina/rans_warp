"""Steady adjoint: gradients in the flow conditions and the shape against converged runs, output and command line (M12, M13)."""

import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from rans_warp.cli import main as cli
from rans_warp.config.case import CaseError, load_case, parse_case
from rans_warp.io.mesh_io import write_mesh
from rans_warp.mesh.generators import bump_mesh, flat_plate_mesh, map_mesh
from rans_warp.post.forces import force_coefficients
from rans_warp.solver import adjoint
from rans_warp.solver.adjoint import adjoint_fields, flow_partials, run_adjoint, solve_adjoint
from rans_warp.solver.driver import build_discretization, run_case
from rans_warp.solver.linearized import LinearizedSettings
from rans_warp.solver.shape import surface_sensitivity

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "adjoint_check.py"

COMMON = """
[mesh]
file = "mesh.su2"
[output]
directory = "out"
name = "run"
[runtime]
device = "cpu"
"""
# the walls face z, the lift direction
EULER = COMMON + """
[flow]
equations = "euler"
mach = 0.4
alpha = 1.0
[boundaries]
xmin = "farfield"
xmax = "farfield"
ymax = "farfield"
ymin = "slip_wall"
zmin = "slip_wall"
zmax = "slip_wall"
[reference]
markers = ["ymin"]
[discretization]
shock_capturing = false
[solver]
max_iterations = 60
rel_tol = 1e-11
"""
PLATE_BCS = """
[boundaries]
plate = "no_slip_adiabatic"
symmetry = "slip_wall"
side = "slip_wall"
inflow = "farfield"
outflow = "farfield"
top = "farfield"
"""
LAMINAR = COMMON + PLATE_BCS + """
[flow]
equations = "navier_stokes"
mach = 0.3
alpha = 2.0
reynolds = 500.0
[discretization]
shock_capturing = false
variables = "primitive"
viscous_strong_residual = false
[solver]
max_iterations = 60
rel_tol = 1e-11
linear_tol = 1e-4
jfnk = false
[adjoint]
coefficients = ["CL", "CD", "CM", "CY"]
parameters = ["alpha", "beta", "mach", "reynolds"]
linear_tol = 1e-10
"""
RANS = COMMON + PLATE_BCS + """
[flow]
equations = "rans"
mach = 0.3
alpha = 1.0
reynolds = 5e6
reference_temperature = 300.0
[discretization]
sc_method = "pressure"
variables = "primitive"
viscous_strong_residual = false
[solver]
max_iterations = 100
rel_tol = 1e-7
cfl_growth_min = 1.2
cfl_floor_above = 1e-7
linear_tol = 1e-3
linear_restart = 80
preconditioner = "iluk"
turbulence_scale = 1000.0
jfnk = false
[adjoint]
linear_tol = 1e-10
"""


def _to_z(mesh):
    return map_mesh(mesh, lambda x: np.stack([x[:, 0], -x[:, 2], x[:, 1]], axis=1))


def _setup(path, text, mesh):
    write_mesh(path / "mesh.su2", _to_z(mesh))
    (path / "case.toml").write_text(text)
    case = load_case(path / "case.toml")
    res = run_case(case, verbose=False)
    assert res.solution.converged
    return path / "case.toml", case, res


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("adjoint_check", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def euler(tmp_path_factory):
    return _setup(tmp_path_factory.mktemp("euler"), EULER, bump_mesh("hex", (18, 6), bump_height=0.08))


@pytest.fixture(scope="module")
def laminar(tmp_path_factory):
    return _setup(tmp_path_factory.mktemp("laminar"), LAMINAR, flat_plate_mesh("hex", (3, 6, 6)))


@pytest.fixture(scope="module")
def rans(tmp_path_factory):
    mesh = flat_plate_mesh("hex", (4, 8, 15), length=2.0, upstream=0.33, height=1.0, beta_x=2.0, first_spacing=5e-6)
    return _setup(tmp_path_factory.mktemp("rans"), RANS, mesh)


@pytest.fixture(scope="module")
def wall_function(tmp_path_factory):
    mesh = flat_plate_mesh("hex", (4, 8, 12), length=2.0, upstream=0.33, height=1.0, beta_x=2.0, first_spacing=5e-4)
    text = RANS.replace('plate = "no_slip_adiabatic"', 'plate = "wall_function"')
    return _setup(tmp_path_factory.mktemp("wall_function"), text, mesh)


def _table(text):
    rows = [[c.strip() for c in ln.strip("|").split("|")] for ln in text.splitlines() if ln.startswith("| C")]
    return {(r[0], r[1], float(r[2])): [0.0 if v == "-" else float(v) for v in r[3:]] for r in rows}


@pytest.mark.parametrize("flow, steps, tol", [
    ("euler", {"alpha": (0.1, 0.05), "mach": (2e-3, 1e-3), "bump": (2e-3, 1e-3)}, 1e-4),
    ("laminar", {"alpha": (0.1, 0.05), "beta": (0.1, 0.05), "mach": (2e-3, 1e-3), "reynolds": (4.0, 2.0),
                 "bump": (2e-3, 1e-3), "twist": (0.02, 0.01)}, 1e-3),
    ("rans", {"alpha": (0.02, 0.01), "mach": (4e-4, 2e-4), "bump": (1e-5, 5e-6)}, 1e-4),
    ("wall_function", {"alpha": (0.02, 0.01), "mach": (4e-4, 2e-4), "bump": (1e-4, 5e-5)}, 1e-4),
])
def test_gradients_match_converged_runs(flow, steps, tol, script, request, capsys):
    """The gate: central differences of converged runs, and a remainder that falls with the square of the step."""
    toml, case, _ = request.getfixturevalue(flow)
    capsys.readouterr()
    code = script.main([str(toml), "--tol", str(tol), "--drop", "1e-12", "--steps",
                        *(f"{p}={h[0]},{h[1]}" for p, h in steps.items())])
    text = capsys.readouterr().out
    print(text)
    assert code == 0
    t = _table(text)
    for c in case.adjoint.coefficients:
        for p, (h1, h2) in steps.items():
            g, fd, err, r1 = t[c, p, h1]
            r2 = t[c, p, h2][3]
            assert t[c, p, h2][2] < tol
            if r2 > 1e-9 * abs(g * h2) + 1e-12:  # above round-off: second order (third if odd, as CY in beta)
                assert 3.0 < r1 / r2 < 9.0, (c, p, r1, r2)


def test_run_and_command_line(laminar, tmp_path, capsys):
    toml, case, res = laminar
    run = run_adjoint(case, verbose=False)
    assert run.converged and set(run.adjoints) == {"CL", "CD", "CM", "CY"}
    assert run.coefficients["CD"] == pytest.approx(res.forces.CD, rel=1e-12)
    assert all(f.is_file() for f in run.files.values())
    data = json.loads(run.files["summary"].read_text())
    assert data["gradients"]["CD"]["reynolds"] == run.gradients["CD"]["reynolds"]
    import pyvista as pv

    v = pv.read(run.files["volume"])
    assert v.point_data["adjoint_CL_momentum"].shape == (run.mesh.n_nodes, 3)
    assert "adjoint_CL_sa" not in v.point_data
    capsys.readouterr()
    assert cli(["adjoint", str(toml), "--coefficients", "CL", "--parameters", "alpha"]) == 0
    assert "| CL |" in capsys.readouterr().out
    assert list(json.loads(run.files["summary"].read_text())["gradients"]) == ["CL"]
    assert cli(["adjoint", str(toml), "--quiet", "--state", str(tmp_path / "none.h5")]) == 2
    assert cli(["adjoint", str(toml), "--quiet", "--coefficients", "CN"]) == 2


def test_single_precision_factors(laminar, monkeypatch):
    """``ilu_precision`` of ``[adjoint]`` reaches the solver, and does not change the gradients."""
    _, case, _ = laminar
    used, solve = [], adjoint.solve_adjoint
    monkeypatch.setattr(adjoint, "solve_adjoint", lambda *a: used.append(a[4].ilu_precision) or solve(*a))
    options = [replace(case.adjoint, coefficients=("CD",), ilu_precision=p) for p in ("double", "single")]
    double, single = (run_adjoint(replace(case, adjoint=a), verbose=False) for a in options)
    assert used == ["double", "single"] and double.converged and single.converged
    for p, g in double.gradients["CD"].items():
        assert single.gradients["CD"][p] == pytest.approx(g, rel=1e-6, abs=1e-12)


@pytest.mark.parametrize("n_parts", [3])
def test_partitioned(rans, n_parts):
    _, case, _ = rans
    case = replace(case, adjoint=replace(case.adjoint, linear_tol=1e-12, coefficients=("CD",)))
    serial = run_adjoint(case, verbose=False)
    part = run_adjoint(replace(case, parallel=replace(case.parallel, partitions=n_parts)), verbose=False)
    assert serial.converged and part.converged
    for p in case.adjoint.parameters:
        assert part.gradients["CD"][p] == pytest.approx(serial.gradients["CD"][p], rel=1e-6)


def test_shape_output(laminar, capsys):
    """``--shape``: the wall file holds the gradient in the wall nodes and the plotted sensitivity."""
    toml, case, _ = laminar
    assert cli(["adjoint", str(toml), "--coefficients", "CD", "--shape"]) == 0
    assert "gradients in the shape of plate" in capsys.readouterr().out
    import pyvista as pv

    run = run_adjoint(replace(case, adjoint=replace(case.adjoint, shape=True, coefficients=("CD",))), verbose=False)
    wall = pv.read(run.files["walls"]).point_data
    assert run.motion.moving == ["plate"] and run.motion.symmetry == ["side"]
    assert np.abs(wall["shape_CD"]).max() == pytest.approx(np.abs(run.shape["CD"]).max(), rel=1e-12)
    total = np.sum(-run.shape["CD"] * run.motion.normals)
    assert np.sum(surface_sensitivity(run.motion, run.shape["CD"]) * run.motion.areas) == pytest.approx(total, rel=1e-12)
    assert "sensitivity_CD" in wall


@pytest.mark.parametrize("n_parts", [3])
def test_shape_gradient_partitioned(rans, n_parts):
    _, case, _ = rans
    case = replace(case, adjoint=replace(case.adjoint, linear_tol=1e-12, coefficients=("CD", "CM"), shape=True))
    serial = run_adjoint(case, verbose=False)
    part = run_adjoint(replace(case, parallel=replace(case.parallel, partitions=n_parts)), verbose=False)
    for k in ("CD", "CM"):
        np.testing.assert_allclose(part.shape[k], serial.shape[k], rtol=0, atol=1e-6 * np.abs(serial.shape[k]).max())


def test_correction_estimates_the_convergence_error(laminar):
    """-lambda.R predicts the change of the coefficients from a perturbed state to the converged one."""
    _, case, res = laminar
    disc, U = res.discretization, res.solution.U.numpy()
    rng = np.random.default_rng(0)
    V = U + 1e-5 * rng.normal(size=U.shape) * np.abs(U).max(axis=0)
    from rans_warp.solver.newton import nodal_vector

    X = nodal_vector(disc, V)
    adj = solve_adjoint(disc, X, reference=case.reference, settings=LinearizedSettings(linear_tol=1e-10))
    before = force_coefficients(disc, X, case.reference).as_dict()
    after = force_coefficients(disc, res.solution.U, case.reference).as_dict()
    for k, a in adj.items():
        assert abs(after[k] - before[k]) > 1e-9
        assert a.correction == pytest.approx(after[k] - before[k], rel=5e-3)


def test_newton_measures_the_residual_like_the_flow_solver(rans):
    """A flow that ``solve_ptc`` calls converged needs no Newton step at the same tolerance."""
    from rans_warp.solver.newton import solve_newton

    _, case, res = rans
    U, st = res.solution.U.numpy(), LinearizedSettings(turbulence_scale=case.solver.turbulence_scale)
    r = solve_newton(res.discretization, U, 1.001 * res.solution.residual, st)
    assert r.converged and r.steps == 0
    assert r.residual == pytest.approx(res.solution.residual, rel=1e-6)
    plain = solve_newton(res.discretization, U, np.inf)
    assert plain.residual > 1.1 * r.residual

    # the commands that start from the restart file report the drop of the run
    from rans_warp.solver.lfd import open_state

    assert open_state(case)[3] == pytest.approx(res.solution.residual / res.solution.initial_residual, rel=1e-6)


@pytest.mark.parametrize("flow", ["laminar", "rans"])
def test_newton_stops_at_roundoff(flow, request):
    """A target that cannot be reached: the steps end where the last digits of the state decide, and the state counts as converged."""
    from rans_warp.solver.newton import solve_newton

    _, case, res = request.getfixturevalue(flow)
    disc, U = res.discretization, res.solution.U.numpy()
    st = LinearizedSettings(linear_tol=1e-4, turbulence_scale=case.solver.turbulence_scale)
    text = []
    r = solve_newton(disc, U * (1.0 + 1e-7 * np.random.default_rng(1).normal(size=U.shape)), 0.0, st, log=text.append)
    assert r.converged and r.roundoff and 2 <= r.steps <= 6
    assert "round-off reached" in text[-1]
    # stopped too early, these states would differ by more
    again = solve_newton(disc, U, 0.0, st)
    np.testing.assert_allclose(r.U[:, :5], again.U[:, :5], rtol=1e-9, atol=1e-9)
    # a residual far above round-off is not accepted
    short = solve_newton(disc, U * (1.0 + 1e-4), 0.0, st, max_steps=1)
    assert not short.converged and not short.roundoff


def test_wall_values_of_the_fields(rans):
    """Momentum added next to the wall ends up in the wall force: the plotted adjoint is continuous there (first node at y+ = 1)."""
    _, case, res = rans
    disc = res.discretization
    st = LinearizedSettings(linear_tol=1e-8, turbulence_scale=case.solver.turbulence_scale)
    adj = solve_adjoint(disc, res.solution.U, ["CD"], case.reference, st)["CD"]
    f = adjoint_fields(disc, adj, case.reference)
    m, z = f["adjoint_CD_momentum"], disc.mesh.coords[:, 2]
    x = disc.mesh.coords[:, 0]
    wall = disc.wall_nodes
    expected = np.array([np.cos(np.radians(1.0)), 0.0, np.sin(np.radians(1.0))]) / (0.5 * 0.3**2)
    np.testing.assert_allclose(m[wall], np.tile(expected, (len(wall), 1)), rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(f["adjoint_CD_sa"][wall], 0.0)
    levels = np.unique(np.round(z, 12))
    first = np.nonzero((np.abs(z - levels[1]) < 1e-10) & (x > 0.2) & (x < 1.8))[0]
    print("first layer / wall:", m[first, 0].min() / expected[0], m[first, 0].max() / expected[0])
    assert np.all(np.abs(m[first, 0] / expected[0] - 1.0) < 0.1)


def test_wide_stencil(tmp_path):
    """With the reconstructed viscous flux the adjoint uses reverse-mode products."""
    text = LAMINAR.replace("viscous_strong_residual = false", "viscous_strong_residual = true").replace(
        "jfnk = false", "jfnk = true")
    _, case, res = _setup(tmp_path, text, flat_plate_mesh("hex", (3, 6, 6)))
    case = replace(case, adjoint=replace(case.adjoint, parameters=("alpha",)))
    run = run_adjoint(case, verbose=False)
    assert run.converged
    C, h = [], 0.05
    for s in (h, -h):
        c = replace(case, flow=replace(case.flow, alpha=case.flow.alpha + s), output=replace(case.output, name="fd"))
        r = run_case(c, verbose=False)
        assert r.solution.converged
        C.append(r.forces.as_dict())
    for k in run.gradients:
        assert run.gradients[k]["alpha"] == pytest.approx((C[0][k] - C[1][k]) / (2 * h), rel=1e-4)


def test_partials_check_their_arguments(euler):
    _, case, res = euler
    U = res.solution.U.numpy()
    with pytest.raises(ValueError, match="unknown parameter"):
        flow_partials(case, res.mesh, U, ["gamma"])
    with pytest.raises(ValueError, match="not used"):
        flow_partials(case, res.mesh, U, ["reynolds"])
    from rans_warp.solver.linearized import LinearizedSolver

    s = LinearizedSolver(build_discretization(case, res.mesh), res.solution.U)
    s.release_forward()
    with pytest.raises(ValueError, match="released"):
        s.solve(res.solution.U)


def test_configuration():
    base = {"mesh": {"file": "m.su2"}}
    a = parse_case({**base, "adjoint": {"coefficients": ["CD"], "parameters": ["beta"]}}).adjoint
    assert a.coefficients == ("CD",) and a.parameters == ("beta",) and a.linear_tol == 1e-8 and a.ilu_precision == "double"
    assert parse_case({**base, "adjoint": {"ilu_precision": "single"}}).adjoint.ilu_precision == "single"
    for bad in ({"coefficients": ["CN"]}, {"coefficients": "CD"}, {"coefficients": []}, {"parameters": ["gamma"]},
                {"parameters": ["reynolds"]}, {"linear_tol": 0.0}, {"shape": 1}, {"preconditioner": "nope"}, {"ilu_fill": -1},
                {"ilu_precision": "half"}, {"preconditioner": "line", "ilu_precision": "single"}, {"typo": 1}):
        with pytest.raises(CaseError):
            parse_case({**base, "adjoint": bad})
