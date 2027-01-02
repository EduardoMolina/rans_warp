"""Linearized frequency domain and its BDF2 reference (milestone M15)."""

import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from rans_warp.cli import main as cli
from rans_warp.config.case import CaseError, parse_case
from rans_warp.discretization.unsteady import unsteady_residual
from rans_warp.mesh.generators import bump_mesh, flat_plate_mesh
from rans_warp.solver import bdf2
from rans_warp.solver.bdf2 import bdf2_symbol, harmonic, solve_bdf2
from rans_warp.solver.lfd import (
    HarmonicFlow,
    Mode,
    angular_frequency,
    rigid_mode,
    run_lfd,
    solver_settings,
)
from rans_warp.solver.linearized import LinearizedSettings
from rans_warp.solver.newton import nodal_vector


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


runs = _load("adjoint_cases", Path(__file__).with_name("test_adjoint.py"))
check = _load("lfd_check", Path(__file__).resolve().parents[2] / "scripts" / "lfd_check.py")

LFD = """
[lfd]
modes = ["pitch", "plunge"]
reduced_frequencies = [0.0, 0.3]
linear_tol = 1e-10
"""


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
def rans_r134a(tmp_path_factory):
    mesh = flat_plate_mesh("hex", (4, 8, 15), length=2.0, upstream=0.33, height=1.0, beta_x=2.0, first_spacing=5e-6)
    return runs._setup(tmp_path_factory.mktemp("rans_r134a"), runs.in_r134a(runs.RANS + LFD), mesh)


@pytest.mark.parametrize("flow", ["euler", "laminar", "rans", "rans_r134a"])
def test_gate(flow, request, capsys):
    toml, _, _ = request.getfixturevalue(flow)
    capsys.readouterr()
    code = check.main([str(toml), "--drop", "1e-12", "--periods", "3", "--steps", "10"])
    print(capsys.readouterr().out)
    assert code == 0


def test_gate_from_predicted_states(rans, capsys):
    """The short form of the gate for large cases; a wrong prediction (here: another frequency) is noticed."""
    toml = rans[0]
    args = [str(toml), "--drop", "1e-12", "--steps", "12", "--from-lfd", "4", "--modes", "pitch", "--amplitude", "1e-5"]
    assert check.main(args) == 0
    text = capsys.readouterr().out
    assert "largest difference in 4 BDF2 steps" in text
    print("\n".join(ln for ln in text.splitlines() if ln.startswith("|")))
    symbol = check.bdf2_symbol
    check.bdf2_symbol = lambda omega, dt: 1.05 * symbol(omega, dt)
    try:
        assert check.main(args) == 1
    finally:
        check.bdf2_symbol = symbol


def test_deforming_mesh(rans, tmp_path, capsys):
    """Walls that move in a far field at rest, with the wall distance of the deformed mesh."""
    toml = rans[0].with_name("deforming.toml")
    toml.write_text(rans[0].read_text() + 'mesh_motion = "deforming"\n')
    out = tmp_path / "check.json"
    code = check.main([str(toml), "--drop", "1e-12", "--periods", "2", "--steps", "10", "--modes", "pitch",
                       "--amplitude", "1e-7", "--json", str(out)])
    text = capsys.readouterr().out
    print("\n".join(ln for ln in text.splitlines() if ln.startswith("|")))
    assert code == 0
    data = json.loads(out.read_text())
    assert data["passed"] and data["steady"] == [] and len(data["frequencies"]) == 3
    assert len(data["histories"]["pitch_0.3"]["CL"]) == 20


def _flow(run, **settings):
    _, case, res = run
    st = LinearizedSettings(**{"linear_tol": 1e-12, "turbulence_scale": case.solver.turbulence_scale, **settings})
    return case, res, HarmonicFlow(res.discretization, res.solution.U, ("CL", "CD", "CM"), case.reference, st)


def test_linear_solves(laminar):
    """The complex solver against a dense solution, for several factors and with the factorization of any shift."""
    _, res, flow = _flow(laminar)
    disc, X = res.discretization, res.solution.U
    from rans_warp.discretization.linearization import exact_jacobian
    from rans_warp.discretization.unsteady import mass_matrix

    n = disc.mesh.n_nodes

    def dense(A):
        off, col, val = A.offsets.numpy()[: n + 1], A.columns.numpy(), A.values.numpy()
        out = np.zeros((n, 6, n, 6))
        rows = np.repeat(np.arange(n), np.diff(off))
        out[rows, :, col[: len(rows)], :] = val[: len(rows)]
        return out.reshape(6 * n, 6 * n)

    J, M = dense(exact_jacobian(disc, X)), dense(mass_matrix(disc, X))
    rng = np.random.default_rng(0)
    scale = np.abs(res.discretization.residual(disc.freestream_state()).numpy()).max()
    b = scale * (rng.normal(size=(n, 6)) + 1j * rng.normal(size=(n, 6)))
    its = {}
    for shift in (0.0, 1.0):
        flow.solver.shift = shift
        for s in (0.0, 0.5j, 3.0j, 0.2 - 1.0j):
            x, lin = flow.solver.solve(s, b)
            ref = np.linalg.solve(J + s * M, b.ravel()).reshape(n, 6)
            assert lin.converged
            np.testing.assert_allclose(x, ref, rtol=0, atol=1e-8 * np.abs(ref).max())
            its[shift, s] = lin.iterations
    print(its)
    again, lin = flow.solver.solve(0.2 - 1.0j, b, x)
    assert lin.iterations <= 1
    with pytest.raises(ValueError, match="shift"):
        type(flow.solver)(disc, X, shift=-1.0)


def test_partitioned(rans):
    _, case, res = rans
    serial = run_lfd(case, verbose=False)
    part = run_lfd(replace(case, parallel=replace(case.parallel, partitions=3), output=replace(case.output, name="part"))
                   , verbose=False, state=case.output.restart_file)
    assert serial.converged and part.converged
    for m, rs in serial.responses.items():
        for a, b in zip(rs, part.responses[m]):
            for c in a.coefficients:
                assert abs(a.coefficients[c] - b.coefficients[c]) < 1e-6 * max(abs(a.coefficients[c]), 1e-3), (m, c)


def test_linearity_and_rigid_motion(laminar):
    """Superposition of complex modes, invariance to the pitch center, and no force from a static translation."""
    case, res, flow = _flow(laminar)
    x, ref = res.mesh.coords, case.reference
    pitch, plunge = (rigid_mode(m, x, ref) for m in ("pitch", "plunge"))
    s = 1j * angular_frequency(0.2, case.flow.mach, ref.length)
    a, b = flow.response(pitch, s), flow.response(plunge, s)
    both = flow.response(Mode("both", (2 - 1j) * pitch.displacement + 3j * plunge.displacement,
                              (2 - 1j) * pitch.center + 3j * plunge.center), s)
    for c in a.coefficients:
        assert both.coefficients[c] == pytest.approx((2 - 1j) * a.coefficients[c] + 3j * b.coefficients[c], rel=1e-7)
    # pitch about a point upstream by one length is pitch about the center plus an upward translation; the moment
    # center moves along in both cases
    c = np.asarray(ref.moment_center) + [ref.length, 0.0, 0.0]
    other = flow.response(rigid_mode("pitch", x, ref, c), s)
    for k in a.coefficients:
        assert other.coefficients[k] == pytest.approx(a.coefficients[k] + b.coefficients[k], rel=1e-7)
    still = flow.response(plunge, 0.0)
    for k, v in still.coefficients.items():
        assert abs(v) < 1e-8 * abs(b.coefficients[k]) + 1e-12
    # slow plunging upward at the speed w (in units of the free stream) is the free stream with w subtracted: its angle
    # changes by -w cos(alpha), which also turns the drag into the lift axis, its speed by -w sin(alpha)
    k = 1e-3
    slow = flow.response(plunge, 1j * angular_frequency(k, case.flow.mach, ref.length)).coefficients["CL"]
    C, alpha = res.forces, np.radians(case.flow.alpha)
    slope = flow.response(pitch, 0.0).coefficients["CL"].real
    expected = -np.cos(alpha) * (slope + C.CD) - 2 * np.sin(alpha) * C.CL
    print("slow plunging", slow.imag / (2 * k), "quasi-steady", expected)
    assert slow.imag / (2 * k) == pytest.approx(expected, rel=5e-3)
    with pytest.raises(ValueError, match="shape"):
        flow.response(Mode("short", np.zeros((3, 3))), s)
    with pytest.raises(ValueError, match="unknown mode"):
        rigid_mode("roll", x, ref)


def test_run_and_command_line(laminar, tmp_path, capsys):
    toml, case, res = laminar
    run = run_lfd(case, verbose=False)
    assert run.converged and set(run.responses) == {"pitch", "plunge"} and len(run.responses["pitch"]) == 2
    data = json.loads(run.files["summary"].read_text())
    assert data["responses"]["pitch"][1]["CL"] == [run.responses["pitch"][1].coefficients["CL"].real,
                                                    run.responses["pitch"][1].coefficients["CL"].imag]
    assert data["angular_frequencies"][1] == pytest.approx(2 * 0.3 * case.flow.mach / case.reference.length)
    import pyvista as pv

    wall = pv.read(run.files["walls"]).point_data
    assert np.abs(wall["cp_pitch_1_im"]).max() > 0 and "cp_plunge_0_re" in wall
    capsys.readouterr()
    assert cli(["lfd", str(toml), "--modes", "plunge", "--frequencies", "0.1"]) == 0
    assert "| plunge (per reference length) | 0.1 |" in capsys.readouterr().out
    assert cli(["lfd", str(toml), "--quiet", "--state", str(tmp_path / "none.h5")]) == 2
    assert cli(["lfd", str(toml), "--quiet", "--modes", "roll"]) == 2


def test_pressure_of_the_unknowns(euler, laminar, rans_r134a):
    """The complex pressure from both sets of unknowns against differences of the pressure."""
    from rans_warp.post.forces import _pressure
    from rans_warp.solver.lfd import pressure_perturbation

    for _, _, res in (euler, laminar, rans_r134a):
        d, X = res.discretization, res.solution.U
        dX = np.random.default_rng(0).normal(size=X.numpy().shape) * np.abs(X.numpy()).mean(axis=0)
        h = 1e-5
        p = [_pressure(d.conservative(X.numpy() + s * h * dX), d.freestream.gamma) for s in (1, -1)]
        np.testing.assert_allclose(pressure_perturbation(d, X, (1 + 2j) * dX),
                                   (1 + 2j) * (p[0] - p[1]) / (2 * h) / d.freestream.dynamic_pressure, rtol=1e-6, atol=1e-8)


def test_time_step_error():
    """The factor of BDF2 approaches i omega with the square of the time step, and is what the formula does to a sine."""
    e = [abs(bdf2_symbol(2.0, dt) - 2.0j) for dt in (0.02, 0.01)]
    assert 3.9 < e[0] / e[1] < 4.1
    dt, w = 0.1, 2.0
    f = lambda t: np.exp(1j * w * t)  # noqa: E731
    assert (3 * f(1.0) - 4 * f(1.0 - dt) + f(1.0 - 2 * dt)) / (2 * dt) == pytest.approx(bdf2_symbol(w, dt) * f(1.0))
    t = np.arange(12) * 2 * np.pi / 12
    c = harmonic(3.0 + 2.0 * np.cos(t + 0.4) + 0.5 * np.sin(2 * t), t)
    assert c == pytest.approx(2.0 * np.exp(0.4j))
    assert harmonic(3.0 + np.cos(t), t, 0) == pytest.approx(3.0)


def test_uniform_flow_in_time(device):
    """A free stream through a mesh that turns and deforms stays a free stream (geometric conservation law)."""
    from rans_warp.discretization.euler import EulerDiscretization
    from rans_warp.mesh.generators import box_mesh
    from rans_warp.physics.gas import FreeStream

    m = box_mesh("mixed", 3, perturb=0.2, seed=2)
    disc = EulerDiscretization(m, FreeStream(mach=0.5, alpha=3.0), {k.name: "farfield" for k in m.markers}, device=device)
    x, rng = m.coords, np.random.default_rng(1)
    d = 0.02 * rng.normal(size=x.shape)

    def motion(t):
        a = 0.5 * np.sin(2 * t)
        Q = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        return x @ Q.T + np.sin(3 * t) * d

    U = disc.freestream_state().numpy()
    r = solve_bdf2(disc, U, motion, 0.1, 5, atol=1e-13)
    np.testing.assert_allclose(r.U, U, rtol=0, atol=1e-12)


def test_large_amplitude(euler):
    """A pitch of 3 degrees: Newton's method needs new matrices, and the harmonics differ from the linear ones."""
    _, case, res = euler
    disc, x = res.discretization, res.mesh.coords
    omega = angular_frequency(0.3, case.flow.mach, case.reference.length)
    dt = 2 * np.pi / omega / 12
    mode = rigid_mode("pitch", x, case.reference)
    U = res.solution.U.numpy()
    lin = _flow(euler)[2].response(mode, bdf2_symbol(omega, dt)).coefficients["CL"]
    err = []
    for a in (0.05, 0.025):
        r = solve_bdf2(disc, U, lambda t, a=a: x + a * np.sin(omega * max(t, 0.0)) * mode.displacement, dt, 24,
                       reference=case.reference, moment_center=lambda t, a=a: a * np.sin(omega * max(t, 0.0)) * mode.center)
        assert r.converged
        h = harmonic(r.coefficient("CL")[-12:], omega * r.times[-12:]) / (-1j * a)
        err.append(abs(h - lin))
    print("difference from the linear response", err, "factorizations", r.factorizations)
    assert err[1] < 0.6 * err[0]


def _jump(monkeypatch, node, value, height):
    """Add a step to the unsteady residual at one node, with the solution in it: no iteration gets below its height."""
    original = bdf2.unsteady_residual

    def residual(disc, X, *args, **kw):
        R = original(disc, X, *args, **kw).numpy().copy()
        R[node, 0] += height * np.sign(X.numpy()[node, 0] - value)
        return nodal_vector(disc, R)

    monkeypatch.setattr(bdf2, "unsteady_residual", residual)


def test_stalled_step(rans, monkeypatch):
    """SA without ft2 has steps in its residual: such a time step stalls, and is accepted only on request."""
    _, case, res = rans
    disc, U, x = res.discretization, res.solution.U.numpy(), res.mesh.coords
    omega = angular_frequency(0.3, case.flow.mach, case.reference.length)
    mode, st = rigid_mode("plunge", x, case.reference), LinearizedSettings(1e-4, turbulence_scale=case.solver.turbulence_scale)

    def run(**kw):
        return solve_bdf2(disc, U, lambda t: x + 1e-5 * np.sin(omega * max(t, 0.0)) * mode.displacement,
                          2 * np.pi / omega / 12, 2, st, case.reference, tol=1e-6, **kw)

    smooth = run()
    assert smooth.converged and smooth.stalled == {}
    node = int(np.argmin(np.linalg.norm(x - x.mean(axis=0), axis=1)))
    _jump(monkeypatch, node, smooth.previous[node, 0], 1e-10)
    r = run()
    assert not r.converged and len(r.times) == 1 and r.stalled == {}
    r = run(stall_tol=1e-4)
    assert r.converged and len(r.times) == 2 and list(r.stalled) == [1]
    assert 1e-6 < r.stalled[1] < 1e-4
    np.testing.assert_allclose(r.coefficient("CL"), smooth.coefficient("CL"), rtol=1e-8)


def test_gate_reports_stalled_steps(rans, monkeypatch, capsys):
    """The gate names stalled time steps, and prints its table and the reason if one ends the integration."""
    args = [str(rans[0]), "--drop", "1e-12", "--steps", "12", "--from-lfd", "3", "--modes", "pitch", "--skip-steady"]
    x = rans[2].mesh.coords
    node = int(np.argmin(np.linalg.norm(x - x.mean(axis=0), axis=1)))

    def integrate(disc, U, motion, dt, steps, *a, **kw):
        value = solve_bdf2(disc, U, motion, dt, 1, *a, **{**kw, "log": None}).U[node, 0]
        with monkeypatch.context() as patch:
            _jump(patch, node, value, 1e-10)
            return solve_bdf2(disc, U, motion, dt, steps, *a, **kw)

    monkeypatch.setattr(check, "solve_bdf2", integrate)
    assert check.main(args) == 0
    text = capsys.readouterr().out
    assert "1 of 3 time steps stalled" in text and "\npassed" in text
    assert check.main([*args, "--stall-tol", "0"]) == 1
    text = capsys.readouterr().out
    assert "FAILED: pitch, k = 0.3: time step 1 not converged (tolerance" in text
    assert "largest difference in 1 BDF2 steps" in text


def test_unsupported_discretizations(rans):
    from rans_warp.solver.driver import build_discretization

    _, case, res = rans
    c = replace(case, discretization=replace(case.discretization, viscous_strong_residual=True))
    disc = build_discretization(c, res.mesh, wall_distance=res.discretization.wall_distance)
    with pytest.raises(ValueError, match="viscous_strong_residual"):
        HarmonicFlow(disc, nodal_vector(disc, res.solution.U.numpy()))
    R = unsteady_residual(disc, nodal_vector(disc, res.solution.U.numpy()))  # the residual itself is fine
    assert np.all(np.isfinite(R.numpy()))


def test_configuration():
    base = {"mesh": {"file": "m.su2"}}
    c = parse_case({**base, "lfd": {"modes": ["plunge"], "reduced_frequencies": [0, 0.25], "pitch_center": [1, 0, 0]}}).lfd
    assert c.modes == ("plunge",) and c.reduced_frequencies == (0.0, 0.25) and c.pitch_center == (1.0, 0.0, 0.0)
    for section, precision in (({}, "double"), ({"ilu_precision": "single"}, "single")):
        assert solver_settings(parse_case({**base, "lfd": section})).ilu_precision == precision
    for bad in ({"modes": ["roll"]}, {"modes": "pitch"}, {"modes": []}, {"reduced_frequencies": [-0.1]},
                {"reduced_frequencies": []}, {"reduced_frequencies": ["a"]}, {"coefficients": ["CN"]},
                {"pitch_center": [0, 0]}, {"mesh_motion": "elastic"}, {"linear_tol": 0.0}, {"shift": -1.0},
                {"ilu_precision": "half"}, {"typo": 1}):
        with pytest.raises(CaseError):
            parse_case({**base, "lfd": bad})
