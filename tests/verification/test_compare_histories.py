"""The history comparison script (``scripts/compare_histories.py``)."""

import importlib.util
from pathlib import Path

import pytest

from rans_warp.linalg.krylov import KrylovResult
from rans_warp.solver.driver import write_history
from rans_warp.solver.ptc import PTCAttempt, PTCResult, PTCStep

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "compare_histories.py"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("compare_histories", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _history(path):
    """Residuals 2 -> 1 -> 0.1 -> (rejected) -> 1e-3 as the solver writes them."""
    lin = KrylovResult(5, 0.1, 1.0)
    bad = [PTCAttempt("jfnk", lin, 0.7, reason="linear"), PTCAttempt("assembled", lin, 0.1, reason="line search")]
    good = [PTCAttempt("jfnk", lin, 0.1, accepted=True)]
    steps = [PTCStep(1, 1.0, 1.0, 1.0, lin, 100.0, attempts=good), PTCStep(2, 0.1, 1.5, 1.0, lin, 2.0, attempts=good),
             PTCStep(3, 0.1, 2.25, 0.0, lin, 4.0, attempts=bad), PTCStep(4, 1e-3, 0.7, 1.0, lin, 3.0, attempts=good)]
    return write_history(path, PTCResult(None, False, 2.0, steps))


def test_analyze(script, tmp_path):
    a = script.analyze(_history(tmp_path / "x_history.csv"))
    assert a["reached"] == {1e-1: (2, 2.0), 1e-2: (4, 9.0), 1e-3: (4, 9.0)}  # the first step is not timed
    assert (a["steps"], a["seconds"], a["rejected"], a["best_step"]) == (4, 9.0, 1, 4)
    assert a["best"] == pytest.approx(5e-4)
    assert (a["vectors"], a["lost_vectors"]) == (25, 10)  # five attempts of five vectors, two of them failed
    assert a["by_cfl"]["2.25"]["rejected"] == 1 and a["by_cfl"]["2.25"]["linear"] == [0.7]
    assert a["reasons"] == {"jfnk linear": 1, "assembled line search": 1}


def test_report(script, tmp_path, capsys):
    for case in ("a", "b"):
        (tmp_path / case / "p4").mkdir(parents=True)
        _history(tmp_path / case / "p4" / "w1_history.csv")
    assert script.main([str(tmp_path / "a" / "p4"), str(tmp_path / "b" / "p4" / "w1_history.csv")]) == 0
    out = capsys.readouterr().out
    assert "| a/p4 | 2 / 2 | 4 / 9 | 4 / 9 |" in out and "| b/p4 |" in out
    assert "by CFL" not in out
    script.main(["--failures", str(tmp_path / "a" / "p4")])
    assert "| 2.25 | 1 | 1 | jfnk linear 1, assembled line search 1 | 10 | 0.7 to 0.7 |" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        script.main([str(tmp_path)])
