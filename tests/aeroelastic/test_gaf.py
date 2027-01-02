"""Generalized aerodynamic forces and the commands gaf and flutter (milestone M16)."""

import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from rans_warp.aeroelastic.gaf import load_gaf, run_flutter, run_gaf, structural_modes
from rans_warp.aeroelastic.structure import RigidMotion, StructuralModel
from rans_warp.cli import main as cli
from rans_warp.config.case import CaseError, load_case, parse_case
from rans_warp.mesh.generators import bump_mesh, flat_plate_mesh
from rans_warp.mesh.motion import displace_mesh
from rans_warp.post.forces import ReferenceValues, force_coefficients, generalized_forces
from rans_warp.solver.driver import run_case
from rans_warp.solver.lfd import HarmonicFlow, solver_settings

_spec = importlib.util.spec_from_file_location("adjoint_cases", Path(__file__).resolve().parents[1] / "solver" / "test_adjoint.py")
runs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runs)

CENTER = (0.3, 0.0, 0.1)
LFD = "\n[lfd]\nlinear_tol = 1e-11\n"


@pytest.fixture(scope="module")
def euler(tmp_path_factory):
    return runs._setup(tmp_path_factory.mktemp("euler"), runs.EULER + LFD, bump_mesh("hex", (18, 6), bump_height=0.08))


@pytest.fixture(scope="module")
def laminar(tmp_path_factory):
    return runs._setup(tmp_path_factory.mktemp("laminar"), runs.LAMINAR + LFD, flat_plate_mesh("hex", (3, 6, 6)))


@pytest.fixture(scope="module")
def rans(tmp_path_factory):
    mesh = flat_plate_mesh("hex", (4, 8, 15), length=2.0, upstream=0.33, height=1.0, beta_x=2.0, first_spacing=5e-6)
    return runs._setup(tmp_path_factory.mktemp("rans"), runs.RANS + LFD, mesh)


@pytest.fixture(scope="module")
def euler_r134a(tmp_path_factory):
    return runs._setup(tmp_path_factory.mktemp("euler_r134a"), runs.in_r134a(runs.EULER + LFD), bump_mesh("hex", (18, 6), bump_height=0.08))


@pytest.fixture(scope="module")
def laminar_r134a(tmp_path_factory):
    return runs._setup(tmp_path_factory.mktemp("laminar_r134a"), runs.in_r134a(runs.LAMINAR + LFD), flat_plate_mesh("hex", (3, 6, 6)))


def _wave(x):
    """A wall motion that is not rigid; small at the ends of the wall."""
    return np.stack([0.0 * x[:, 0], 0.0 * x[:, 0], np.sin(2.0 * x[:, 0]) * np.exp(-x[:, 0] ** 2)], axis=1)


def _model(disc, ref):
    """Plunge, pitch and the wave, the last one with structural points below the wall nodes."""
    from rans_warp.solver.shape import build_motion

    x = disc.mesh.coords[build_motion(disc, reference=ref).nodes] * [1.0, 1.0, 0.0]
    eye = np.eye(3)
    shapes = (*_rigid().shapes, _wave(x))
    return StructuralModel(("plunge", "pitch", "wave"), shapes, eye, 0 * eye, eye, x), x


def _rigid():
    model = StructuralModel(("plunge", "pitch"), (RigidMotion((0, 0, 1)), RigidMotion(rotation=(0, 1, 0), center=CENTER)),
                            np.eye(2), np.zeros((2, 2)), np.eye(2))
    return model


def _nodal_forces(disc, X, nodes):
    """Wall forces over the dynamic pressure, node by node, from unit weights."""
    out = np.zeros((disc.mesh.n_nodes, 3))
    for i in nodes:
        for c in (0, 2):
            w = np.zeros_like(out)
            w[i, c] = 1.0
            out[i, c] = generalized_forces(disc, X, {"f": w}, ReferenceValues(area=1.0, markers=MARKERS.get(disc.viscous)))["f"]
    return out


#: Markers of the forces in the cases (default for viscous flow: the no-slip walls).
MARKERS = {False: ("ymin",)}


@pytest.mark.parametrize("flow", ["euler", "laminar", "rans", "euler_r134a", "laminar_r134a"])
def test_consistent_with_coefficients(flow, request):
    """Plunge and pitch rows are the lift, drag and moment of the same motions, at any frequency, whatever moves."""
    _, case, res = request.getfixturevalue(flow)
    disc, X = res.discretization, res.solution.U
    ref = replace(case.reference, moment_center=CENTER, area=1.0)
    a = np.radians(case.flow.alpha)
    x = disc.mesh.coords
    w = {"surge": np.tile([1.0, 0, 0], (len(x), 1)), "plunge": np.tile([0, 0, 1.0], (len(x), 1)),
         "pitch_viscous": np.cross([0, 1.0, 0], x - np.array(CENTER))}  # a name that looks like a part of a coefficient
    modes, nodes = structural_modes(disc, _rigid(), ref)
    st = solver_settings(case)
    f1, f2 = HarmonicFlow(disc, X, ("CL", "CD", "CM"), ref, st), HarmonicFlow(disc, X, w, ref, st)
    steady = generalized_forces(disc, X, w, ref)
    c = force_coefficients(disc, X, ref)
    F = _nodal_forces(disc, X, nodes)
    assert steady["pitch_viscous"] == pytest.approx(c.CM * ref.length, rel=1e-10)
    for s in (0.0, 0.7j):
        for m in modes:
            r1, r2 = f1.response(m, s), f2.response(m, s)
            L, D, M = (r1.coefficients[k] for k in ("CL", "CD", "CM"))
            scale = max(abs(v) for v in r1.coefficients.values())
            assert r2.coefficients["plunge"] == pytest.approx(L * np.cos(a) + D * np.sin(a), abs=1e-7 * scale)
            assert r2.coefficients["surge"] == pytest.approx(D * np.cos(a) - L * np.sin(a), abs=1e-7 * scale)
            # CM has the arms of the displaced wall about a fixed center, the generalized force those of the undeformed one
            arm = np.sum(m.displacement[:, 2] * F[:, 0] - m.displacement[:, 0] * F[:, 2])
            assert r2.coefficients["pitch_viscous"] == pytest.approx(M * ref.length - arm, abs=2e-7 * scale)


@pytest.mark.parametrize("flow", ["euler", "laminar", "euler_r134a", "laminar_r134a"])
def test_steady_derivatives(flow, request):
    """At zero frequency the matrix is the derivative of the generalized forces of converged flows on displaced meshes."""
    _, case, res = request.getfixturevalue(flow)
    disc, X = res.discretization, res.solution.U
    model, _ = _model(disc, case.reference)
    modes, nodes = structural_modes(disc, model, case.reference)
    ref = replace(case.reference, area=1.0)
    w = {m.name: np.where(np.isin(np.arange(disc.mesh.n_nodes), nodes)[:, None], m.displacement, 0.0) for m in modes}
    linear = HarmonicFlow(disc, X, w, ref, solver_settings(case)).response(modes[2], 0.0).coefficients
    eps, values = 1e-4, []
    case = replace(case, output=replace(case.output, name="moved"))  # other tests read the files of the fixture
    for sign in (1.0, -1.0):
        moved = run_case(case, mesh=displace_mesh(disc.mesh, sign * eps * modes[2].displacement), verbose=False)
        assert moved.solution.converged
        values.append(generalized_forces(moved.discretization, moved.solution.U, w, ref))
    scale = max(abs(v) for v in linear.values())
    for k in w:
        fd = (values[0][k] - values[1][k]) / (2.0 * eps)
        print(k, linear[k], fd)
        assert linear[k] == pytest.approx(fd, abs=2e-6 * scale)


def _write_structure(path, disc, case, rigid=True):
    """Plunge and pitch in millimetres and a time unit of the structure, as rigid motions or by points."""
    x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0.5, 0.3, 0]]) * 1000.0
    center = [300.0, 0.0, 100.0]
    pitch = np.cross([0, 1.0, 0], x - np.array(center))
    modes = [{"name": "plunge", "frequency": 3.0, "mass": 2.0}, {"name": "pitch", "frequency": 5.0, "mass": 1e5}]
    if rigid:
        modes[0] |= {"translation": [0, 0, 1]}
        modes[1] |= {"rotation": [0, 1, 0], "center": center}
    else:
        modes[0] |= {"shape": [1.0] * 5}
        modes[1] |= {"shape": pitch.tolist()}
    path.write_text(json.dumps({"modes": modes} | ({} if rigid else {"points": x.tolist()})))


AERO = """
[aeroelastic]
structure = "{file}"
grid_unit = 1000.0
reduced_frequencies = [0.0, 0.2]
[flutter]
density = 1e-9
dynamic_pressures = [1e-6, 1e-4]
points = 5
"""


def test_commands(euler, tmp_path, capsys):
    """Files, units, points instead of rigid motions, partitions, and the errors of the command line."""
    toml, case, res = euler
    result = {}
    for name in ("rigid", "points"):
        _write_structure(toml.with_name(f"{name}.json"), res.discretization, case, name == "rigid")
        text = toml.read_text() + AERO.format(file=f"{name}.json")
        toml.with_name(f"{name}.toml").write_text(text.replace('name = "run"', f'name = "{name}"'))
        state = str(case.output.restart_file)
        assert cli(["gaf", str(toml.with_name(f"{name}.toml")), "--state", state]) == 0
        result[name] = load_gaf(case.output.directory / f"{name}_gaf.json")
    a, b = result["rigid"], result["points"]
    assert a.modes == ("plunge", "pitch") and a.gamma == 1.4 and a.converged and a.length == 1000.0 * case.reference.length
    np.testing.assert_allclose(a.matrices, b.matrices, rtol=1e-7, atol=1e-7 * np.abs(a.matrices).max())
    assert np.all(a.matrices[0].imag == 0.0) and np.any(np.abs(a.matrices[1].imag) > 0.0)
    # units: forces in grid units times powers of the length ratio
    disc = res.discretization
    ref = replace(case.reference, area=1.0)
    modes, nodes = structural_modes(disc, _rigid(), ref)
    w = {m.name: m.displacement for m in modes}
    Q0 = HarmonicFlow(disc, res.solution.U, w, ref, solver_settings(case))
    for j, m in enumerate(modes):
        c = Q0.response(m, 0.0).coefficients
        power = 1 + (1 if m.name == "pitch" else 0)
        np.testing.assert_allclose([a.matrices[0, 0, j].real, a.matrices[0, 1, j].real],
                                   [c["plunge"] * 1e3**power, c["pitch"] * 1e3 ** (power + 1)], rtol=1e-6)
    # two partitions
    two = parse_case(_toml(toml.with_name("rigid.toml")) | {"parallel": {"partitions": 2}}, toml.parent)
    two = replace(two, output=replace(two.output, name="two"))
    q2, _ = run_gaf(two, case.output.restart_file, verbose=False)
    np.testing.assert_allclose(q2.matrices, a.matrices, atol=1e-7 * np.abs(a.matrices).max())
    capsys.readouterr()
    assert cli(["flutter", str(toml.with_name("rigid.toml"))]) == 0
    text = capsys.readouterr().out
    print(text)
    out = case.output.directory
    table = np.genfromtxt(out / "rigid_flutter.csv", delimiter=",", names=True)
    assert table["frequency_plunge"][0] == pytest.approx(3.0, rel=0.05) and len(table) == 5
    assert set(json.loads((out / "rigid_flutter.json").read_text())) == {"mach", "forces", "points", "warnings"}
    # forces about a flow that is not steady
    assert a.steady_residual < 1e-6 and "not steady" not in text
    replace(a, steady_residual=0.1).save(out / "stalled_gaf.json")
    assert cli(["flutter", str(toml.with_name("rigid.toml")), "--forces", str(out / "stalled_gaf.json")]) == 0
    assert "warning: the generalized forces are about a flow that is not steady" in capsys.readouterr().out
    # errors
    assert cli(["gaf", str(toml)]) == 2 and "no [aeroelastic]" in capsys.readouterr().err
    assert cli(["flutter", str(toml.with_name("rigid.toml")), "--forces", "nofile"]) == 2
    assert "cannot read" in capsys.readouterr().err
    c = load_case(toml.with_name("rigid.toml"))
    with pytest.raises(CaseError, match="Mach"):
        run_flutter(replace(c, flow=replace(c.flow, mach=0.5)), verbose=False)
    with pytest.raises(CaseError, match="gamma = 1.4, the case has 1.113"):
        run_flutter(replace(c, flow=replace(c.flow, fluid="r134a", gamma=None)), verbose=False)
    with pytest.raises(CaseError, match=r"no \[flutter\]"):
        run_flutter(replace(c, flutter=None), verbose=False)


def _toml(path):
    import tomllib

    return tomllib.loads(path.read_text())


@pytest.mark.parametrize("section, values, text", [
    ("aeroelastic", {}, "needs a 'structure'"), ("aeroelastic", {"grid_unit": 0.0}, "grid_unit"),
    ("aeroelastic", {"origin": [0.0]}, "three coordinates"), ("aeroelastic", {"transfer": "beam"}, "transfer"),
    ("aeroelastic", {"reduced_frequencies": [0.1]}, "two or more"), ("aeroelastic", {"reduced_frequencies": [0.2, 0.1]}, "ascending"),
    ("flutter", {}, "Invalid"), ("flutter", {"dynamic_pressures": [1.0, 2.0]}, "either density or velocity"),
    ("flutter", {"dynamic_pressures": [2.0, 1.0], "density": 1.0}, "lowest and highest"),
    ("flutter", {"dynamic_pressures": [1.0, 2.0], "density": -1.0}, "positive"),
    ("flutter", {"dynamic_pressures": [1.0, 2.0], "density": 1.0, "points": 1}, "at least 2")])
def test_config_errors(section, values, text, tmp_path):
    data = {"mesh": {"file": "m.su2"}, section: values}
    if section == "aeroelastic" and values:
        data[section] = {"structure": "s.json"} | values
    with pytest.raises(CaseError, match=text):
        parse_case(data, tmp_path)


def test_commands_in_r134a(euler_r134a, capsys):
    """The commands with another gas: it is printed and written to the files, and the forces of air are refused."""
    toml, case, res = euler_r134a
    assert res.discretization.freestream.gamma == 1.113 and case.flow.prandtl == 0.683
    summary = json.loads(Path(res.files["summary"]).read_text())
    assert summary["fluid"] == "r134a" and summary["gamma"] == 1.113
    _write_structure(toml.with_name("rigid.json"), res.discretization, case)
    path = toml.with_name("rigid.toml")
    path.write_text(toml.read_text().replace('name = "run"', 'name = "rigid"') + AERO.format(file="rigid.json"))
    assert cli(["gaf", str(path), "--state", str(case.output.restart_file)]) == 0
    forces = case.output.directory / "rigid_gaf.json"
    assert load_gaf(forces).gamma == 1.113
    assert cli(["flutter", str(path)]) == 0
    capsys.readouterr()
    # a file without the gas is from a version that had only air
    data = json.loads(forces.read_text())
    del data["gamma"]
    forces.write_text(json.dumps(data))
    assert load_gaf(forces).gamma == 1.4
    assert cli(["flutter", str(path)]) == 2
    assert "gamma = 1.4, the case has 1.113" in capsys.readouterr().err
    # so is the steady flow of another gas
    path.write_text(path.read_text().replace('"r134a"', '"r12"'))
    assert cli(["gaf", str(path), "--state", str(case.output.restart_file)]) == 2
    assert "gamma = 1.113, the run uses 1.136" in capsys.readouterr().err
