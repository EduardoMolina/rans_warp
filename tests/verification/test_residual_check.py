"""The residual check (``scripts/residual_check.py``) on a small turbulent plate."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import warp as wp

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
    argv = [str(tmp_path / "case.toml"), "--restart", str(restart), "--repeats", "2",
            "--save", str(tmp_path / "jump.npz")]
    capsys.readouterr()
    for extra in ([], ["--partitions", "2"]):
        assert script.main([*argv, *extra]) == 0
        out = capsys.readouterr().out
        s = _sweep(out)
        assert s[1e-3][0] == pytest.approx(10 * s[1e-4][0], rel=0.05)  # smooth: proportional to w
        assert max(float(v) for v in out.split("change of the residual: ")[1].splitlines()[0].split()) < 1e-12
        assert "3. No jump" in out and not (tmp_path / "jump.npz").exists()

    # tau of one cell drops to zero once the first node of that cell passes w = 0.175 (0.7 of 0.25)
    original, seen = EulerDiscretization.coefficients, []

    def switch(self, U):
        c = original(self, U)
        ct = next(iter(c.tau))
        x, cn = self.mesh.coords, self.mesh.cells[ct]
        node = np.flatnonzero(np.all(np.isclose(x, seen[0]), axis=1)) if seen else cn[20, :1]
        if not seen:
            seen.extend([x[node[0]].copy(), U.numpy()[node[0]].copy(), None])
        moved = np.abs(U.numpy()[node[0]] - seen[1]).max()
        if seen[2] is None and moved > 0:
            seen[2] = moved  # the first point of the line search, w = 0.25
        if seen[2] is not None and moved > 0.7 * seen[2]:
            t = c.tau[ct].numpy()
            t[np.flatnonzero((cn == node[0]).any(axis=1))] = 0.0
            c.tau[ct] = wp.array(t, dtype=c.tau[ct].dtype, device="cpu")
        return c

    monkeypatch.setattr(EulerDiscretization, "coefficients", switch)
    assert script.main([*argv, "--nodes", "40"]) == 0
    out = capsys.readouterr().out
    line = next(ln for ln in out.splitlines() if ln.startswith("3. Fastest change"))
    size = float(line.split("change: ")[1].split()[0])
    assert float(line.split("w = ")[1].split()[0]) == pytest.approx(0.175, abs=1e-5)
    parts = next(ln for ln in out.splitlines() if "recomputed on cpu" in ln)
    value = {k: float(parts.split(k + " ")[1].split(",")[0]) for k in ("all", "tau only", "state only")}
    inside = float(out.split("nodes in the run: ")[1].split()[0])
    assert inside <= size * 1.001 and value["all"] == pytest.approx(inside, rel=1e-2)
    assert value["tau only"] == pytest.approx(inside, rel=1e-2) and value["state only"] < 1e-3 * inside
    with np.load(tmp_path / "jump.npz") as f:
        assert len(f["coords"]) == len(f["U_after"]) and len(f["nodes"]) == 12
    assert restart.read_bytes() == before


@pytest.mark.parametrize("at", [1e-7, 0.03, 0.6])
def test_locate_jump(script, at):
    """A jump next to the state, inside the sweep and near its end; none in a smooth or noisy change."""
    smooth, step = np.array([1e-4, 0.0]), np.array([0.0, 1.0])

    def change(w):
        return smooth * w + step * (w > at)

    (a, _), (b, _) = script.locate_jump([(w, change(w)) for w in script.FRACTIONS], change, 30, 1e-6)
    assert a <= at <= b and b - a < 1e-8
    assert script.locate_jump([(w, smooth * w) for w in script.FRACTIONS], lambda w: smooth * w, 30, 1e-6) is None
    rng = np.random.default_rng(0)
    noise = [(w, 1e-6 * rng.normal(size=2)) for w in script.FRACTIONS]
    assert script.locate_jump(noise, change, 30, 1e-6) is None
