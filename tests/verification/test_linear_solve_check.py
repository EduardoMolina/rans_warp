"""The gate script of the linear solves without time term (``scripts/linear_solve_check.py``) on a small laminar plate."""

import importlib.util
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from rans_warp.config.case import load_case
from rans_warp.io.mesh_io import write_mesh
from rans_warp.mesh.generators import flat_plate_mesh, map_mesh
from rans_warp.solver.driver import run_case

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "linear_solve_check.py"

CASE = """
[mesh]
file = "plate.su2"
[flow]
equations = "navier_stokes"
mach = 0.3
alpha = 2.0
reynolds = 500.0
[boundaries]
plate = "no_slip_adiabatic"
symmetry = "slip_wall"
side = "slip_wall"
inflow = "farfield"
outflow = "farfield"
top = "farfield"
[discretization]
shock_capturing = false
viscous_strong_residual = false
variables = "primitive"
[solver]
max_iterations = 60
rel_tol = 1e-11
linear_tol = 1e-4
linear_restart = 60
jfnk = false
[output]
directory = "out"
name = "plate"
[runtime]
device = "cpu"
"""


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("linear_solve_check", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rows(text):
    return [[c.strip() for c in ln.strip("|").split("|")] for ln in text.splitlines()
            if ln.startswith("| ") and ln[2].isdigit()]


def test_slopes_match_converged_runs(script, tmp_path, capsys):
    # wall normal along z, the lift direction
    mesh = map_mesh(flat_plate_mesh("hex", (3, 6, 6)), lambda x: np.stack([x[:, 0], -x[:, 2], x[:, 1]], axis=1))
    write_mesh(tmp_path / "plate.su2", mesh)
    (tmp_path / "case.toml").write_text(CASE)
    case = load_case(tmp_path / "case.toml")
    runs, h = {}, 0.01
    for name, da in (("plus", h), ("minus", -h), ("plate", 0.0)):
        c = replace(case, flow=replace(case.flow, alpha=case.flow.alpha + da), output=replace(case.output, name=name))
        runs[name] = run_case(c, verbose=False)
        assert runs[name].solution.converged
    restart = runs["plate"].files["restart"]
    before = restart.read_bytes()
    U = runs["plate"].solution.U.numpy()
    g = script.lift_rhs(runs["plate"].discretization, case, U)
    # CL_p at fixed directions is linear in the primitive unknowns
    fd = np.sum(g * (runs["plus"].solution.U.numpy() - runs["minus"].solution.U.numpy())) / (2 * h)
    argv = [str(tmp_path / "case.toml"), "--restart", str(restart), "--fill", "0,1"]
    capsys.readouterr()
    for extra in ([], ["--partitions", "2"]):
        assert script.main([*argv, *extra]) == 0
        rows = _rows(capsys.readouterr().out)
        assert [r[0] for r in rows] == ["0", "0", "1", "1"]
        for r in rows:
            assert r[2] == "yes" and float(r[4]) <= 1.01e-8
            assert float(r[7]) == pytest.approx(fd, rel=1e-5)
    assert script.main([*argv[:-1], "1", "--ordering", "mesh,multicolor"]) == 0
    rows = _rows(capsys.readouterr().out)
    assert [r[8] for r in rows] == ["mesh", "mesh", "multicolor", "multicolor"]
    assert all(float(r[7]) == pytest.approx(fd, rel=1e-5) for r in rows)
    assert script.main([*argv, "--maxiter", "2"]) == 1
    assert restart.read_bytes() == before
    with pytest.raises(SystemExit):
        script.main([*argv[:2], str(tmp_path / "none.h5")])
    with pytest.raises(SystemExit):
        script.main([*argv, "--ordering", "nested"])
