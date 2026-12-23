"""The residual check (``scripts/residual_check.py``) on a small turbulent plate."""

import importlib.util
from pathlib import Path

import pytest

from rans_warp.config.case import load_case
from rans_warp.discretization.euler import EulerDiscretization
from rans_warp.io.mesh_io import write_mesh
from rans_warp.mesh.generators import flat_plate_mesh
from rans_warp.solver.driver import run_case

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "residual_check.py"

CASE = """
[mesh]
file = "plate.b8.ugrid"
[flow]
equations = "rans"
mach = 0.2
reynolds = 1.0e5
[discretization]
variables = "primitive"
shock_capturing = false
viscous_strong_residual = false
[solver]
controller = "ahrabi"
cfl_initial = 1.0
turbulence_scale = 1000.0
max_iterations = 3
[output]
directory = "out"
name = "plate"
[runtime]
device = "cpu"
"""


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("residual_check", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sweep(text):
    rows = [[c.strip() for c in ln.strip("|").split("|")] for ln in text.splitlines() if ln.startswith("| ")]
    start = next(i for i, r in enumerate(rows) if r[0] == "w")
    return {float(r[0]): (float(r[1]), float(r[3])) for r in rows[start + 2:start + 12]}


def test_smooth_residual_and_planted_jump(script, tmp_path, capsys, monkeypatch):
    write_mesh(tmp_path / "plate.b8.ugrid", flat_plate_mesh("hex", (6, 8, 8)))
    (tmp_path / "case.toml").write_text(CASE)
    restart = run_case(load_case(tmp_path / "case.toml"), verbose=False).files["restart"]
    before = restart.read_bytes()
    argv = [str(tmp_path / "case.toml"), "--restart", str(restart), "--repeats", "2"]
    capsys.readouterr()
    for extra in ([], ["--partitions", "2"]):
        assert script.main([*argv, *extra]) == 0
        out = capsys.readouterr().out
        s = _sweep(out)
        assert s[1e-3][0] == pytest.approx(10 * s[1e-4][0], rel=0.05)  # smooth: proportional to w
        assert max(float(v) for v in out.split("change of the residual: ")[1].splitlines()[0].split()) < 1e-12

    # a jump of 1 in one row as soon as the state moves
    original, first = EulerDiscretization.residual, {}

    def jump(self, U, coeffs=None, out=None):
        R = original(self, U, coeffs, out)
        u = U.numpy()
        if (first.setdefault("U", u.copy()) != u).any():
            r = R.numpy()
            r[17, 0] += 1.0
            R.assign(r)
        return R

    monkeypatch.setattr(EulerDiscretization, "residual", jump)
    script.main(argv)
    out = capsys.readouterr().out
    s = _sweep(out)
    assert s[1e-8][0] == pytest.approx(1.0, rel=1e-3)
    assert "| 17 |" in out.split("3a.")[1].splitlines()[5] and "w = 1e-08" in out
    assert restart.read_bytes() == before
