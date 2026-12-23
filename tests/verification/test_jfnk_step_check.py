"""The JFNK step-size check (``scripts/jfnk_step_check.py``) on a small laminar plate."""

import importlib.util
from pathlib import Path

import pytest

from rans_warp.config.case import load_case
from rans_warp.io.mesh_io import write_mesh
from rans_warp.mesh.generators import flat_plate_mesh
from rans_warp.solver.driver import run_case

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "jfnk_step_check.py"

CASE = """
[mesh]
file = "plate.su2"
[flow]
equations = "navier_stokes"
mach = 0.3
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
[solver]
max_iterations = 3
[output]
directory = "out"
name = "plate"
[runtime]
device = "cpu"
"""


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("jfnk_step_check", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rows(text):
    return [[c.strip() for c in ln.strip("|").split("|")] for ln in text.splitlines() if ln.startswith("| s")]


def test_a_step_lost_in_round_off_is_shown(script, tmp_path, capsys):
    write_mesh(tmp_path / "plate.su2", flat_plate_mesh("hex", (3, 6, 6)))
    (tmp_path / "case.toml").write_text(CASE)
    restart = run_case(load_case(tmp_path / "case.toml"), verbose=False).files["restart"]
    before = restart.read_bytes()
    argv = [str(tmp_path / "case.toml"), "--restart", str(restart), "--epsilons", "1e-15,1e-8,1e-7"]
    capsys.readouterr()
    for extra in ([], ["--partitions", "2"]):
        assert script.main([*argv, *extra]) == 0
        lost, *good = _rows(capsys.readouterr().out)
        assert float(lost[3]) > 0.1 and lost[4] == "linear" and lost[5] == "assembled"
        for row in good:
            assert float(row[3]) <= 1e-3 and row[4] == "accepted" and row[5] == "jfnk"
    assert script.main([*argv[:3], "--epsilons", "1e-8", "--norms", "state,scaled"]) == 0
    assert [r[0] for r in _rows(capsys.readouterr().out)] == ["state", "scaled"]
    with pytest.raises(SystemExit):
        script.main([*argv, "--norms", "other"])
    assert restart.read_bytes() == before
    with pytest.raises(SystemExit):
        script.main([str(tmp_path / "case.toml"), "--restart", str(tmp_path / "none.h5")])
    with pytest.raises(SystemExit):
        script.main([*argv[:3], "--epsilons", "0"])
