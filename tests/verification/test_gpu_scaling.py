"""The multi-GPU scaling script (``scripts/gpu_scaling.py``).

* a small laminar plate on 1 and 2 partitions, end to end on the CPU device:
  same forces, consistent table and JSON, logs kept;
* speedups, efficiency and the force check from given run records;
* bad arguments, a missing grid and failing runs are reported.
"""

import importlib.util
import json
from pathlib import Path

import pytest

from rans_warp.io.mesh_io import write_mesh
from rans_warp.mesh.generators import flat_plate_mesh

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "gpu_scaling.py"

CASE = """
[mesh]
file = "plate.su2"

[flow]
equations = "navier_stokes"
mach = 0.3
reynolds = 500.0
viscosity_law = "constant"

[boundaries]
plate = "no_slip_isothermal"
symmetry = "slip_wall"
side = "slip_wall"
inflow = "farfield"
outflow = "farfield"
top = "farfield"

[walls.plate]
temperature = 1.05

[discretization]
shock_capturing = false

[solver]
max_iterations = 40
rel_tol = 1e-8
preconditioner = "line_gs"

[output]
directory = "out"
name = "plate"

[runtime]
device = "cpu"
"""


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("gpu_scaling", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _record(p, seconds, krylov, cl=0.27, converged=True, **kw):
    return {"partitions": p, "steps": 11, "krylov": krylov + 2, "timed_steps": 10, "timed_krylov": krylov,
            "timed_seconds": seconds, "residual_drop": 1e-11, "converged": converged,
            "forces": {"CL": cl, "CD": 0.018, "CM": -0.1}, "owned_max": 1000 // p, "halo_max": 0 if p == 1 else 90, **kw}


def test_speedups_and_force_check(script):
    rows = script.compare([_record(1, 100.0, 1000), _record(2, 60.0, 1200, cl=0.27 + 1e-7, halo_ms=0.2),
                           _record(4, 50.0, 2000, cl=0.28), _record(8, 50.0, 2000, converged=False)], 1e-5)
    assert [r["speedup"] for r in rows] == pytest.approx([1.0, 100 / 60, 2.0, 2.0])
    assert [r["efficiency"] for r in rows] == pytest.approx([1.0, 100 / 120, 0.5, 0.25])
    # 0.1 s per vector, then 0.05 and 0.025: ideal use of the devices
    assert [r["speedup_per_vector"] for r in rows] == pytest.approx([1.0, 2.0, 4.0, 4.0])
    assert [r["forces_match"] for r in rows] == [True, True, False, None]
    assert rows[1]["force_difference"] == pytest.approx(1e-7 / 0.27)
    # an unconverged run is judged from a given residual drop on
    deep = script.compare([_record(1, 1.0, 1), _record(2, 1.0, 1, converged=False)], 1e-5, judge_drop=1e-4)
    assert deep[1]["forces_match"] is True
    text = script.table(rows)
    assert "| NO |" in text and "not converged" in text and "0.200" in text
    assert len({line.count("|") for line in text.split("\n\n")[1].splitlines()}) == 1


def test_step_summary_counts_rejected_attempts(script):
    from rans_warp.linalg.krylov import KrylovResult
    from rans_warp.solver.ptc import PTCAttempt, PTCStep

    def lin(n):
        return KrylovResult(n, 0.0, 1.0)

    steps = [PTCStep(1, 1.0, 1.0, 1.0, lin(5), 9.0),
             PTCStep(2, 1.0, 1.0, 0.0, lin(7), 2.0,
                     attempts=[PTCAttempt("jfnk", lin(4), 0.1), PTCAttempt("assembled", lin(7), 0.1)])]
    s = script.summarize_steps(steps)
    assert (s["krylov"], s["timed_krylov"], s["timed_seconds"], s["rejected_steps"]) == (16, 11, 2.0, 1)


def test_cost_split(script):
    n = [2, 5, 9, 30]
    assert script.cost_split(n, [3.0 + 0.25 * k for k in n]) == pytest.approx((3.0, 0.25))
    assert script.cost_split([4, 4, 4], [1.0, 1.0, 1.0]) == (None, None)
    assert script.cost_split([1, 2], [1.0, 2.0]) == (None, None)


def test_plate_on_partitions(script, tmp_path, capsys):
    write_mesh(tmp_path / "plate.su2", flat_plate_mesh("hex", (3, 6, 6)))
    (tmp_path / "small.toml").write_text(CASE)
    out = tmp_path / "results"
    argv = [str(tmp_path / "small.toml"), "--devices", "cpu", "--partitions", "1,2", "--out", str(out)]
    assert script.main(argv) == 0, capsys.readouterr().out
    data = json.loads((out / "small" / "scaling.json").read_text())["runs"]
    assert [r["partitions"] for r in data] == [1, 2]
    assert all(r["converged"] and r["forces_match"] for r in data)
    assert data[1]["halo_ms"] > 0 and data[1]["halo_max"] > 0
    assert 2 * data[1]["owned_max"] >= data[0]["nodes"]
    assert (out / "small" / "scaling.md").read_text() == script.table(data)
    assert "converged" in (out / "small" / "p2" / "log.txt").read_text()


def test_resume_continues_the_run(script, tmp_path, capsys):
    write_mesh(tmp_path / "plate.su2", flat_plate_mesh("hex", (3, 6, 6)))
    (tmp_path / "small.toml").write_text(CASE)
    argv = [str(tmp_path / "small.toml"), "--devices", "cpu", "--partitions", "2", "--out", str(tmp_path / "r")]
    assert script.main([*argv, "--resume"]) == 1  # nothing to continue yet
    assert "needs the restart file" in capsys.readouterr().out
    run = tmp_path / "r" / "small" / "p2"
    assert script.main([*argv, "--steps", "4"]) == 0
    first = json.loads((run / "run.json").read_text())
    assert not first["converged"] and first["steps"] == 4 and first["first_step"] == 0
    assert script.main([*argv, "--resume"]) == 0
    second = json.loads((run / "run.json").read_text())
    assert second["converged"] and second["first_step"] == 4
    assert second["residual_drop"] < 1e-8 < first["residual_drop"]  # relative to the first run's start
    lines = next(run.glob("*_history.csv")).read_text().splitlines()
    assert len(lines) == 2 + 4 + second["steps"]  # header, initial state, both runs
    assert (run / "log.txt").read_text().count("partitions (rcb)") == 2


def test_default_case_and_output_names(script, tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(script, "run_one", lambda a: seen.update(case=a.case, out=a.out) or 0)
    base = ["--worker", "1", "--out", str(tmp_path)]
    script.main(base)
    assert seen["case"].is_file() and seen["out"].name == "DPW8-W1"
    script.main([*base, "--mesh", "grids/L2.cgns"])  # another grid does not overwrite the first
    assert seen["out"].name == "DPW8-W1_L2"


def test_problems_are_reported(script, tmp_path, capsys):
    case = tmp_path / "small.toml"
    case.write_text(CASE)
    for bad in (["--partitions", "1,1"], ["--partitions", "0"], ["--partitions", "x"], []):  # last: no grid
        with pytest.raises(SystemExit) as err:
            script.main([str(case), "--out", str(tmp_path / "r"), *bad])
        assert err.value.code == 2
    assert "grid not found" in capsys.readouterr().err
    (tmp_path / "plate.su2").write_text("not a mesh")  # the run itself fails
    assert script.main([str(case), "--devices", "cpu", "--partitions", "1,2", "--out", str(tmp_path / "r")]) == 1
    assert "failed partition counts: [1]" in capsys.readouterr().out
    assert not (tmp_path / "r" / "small" / "scaling.json").exists()
