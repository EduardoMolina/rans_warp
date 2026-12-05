"""Smoke test of the verification script (CSV round trip and figures)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "verify_scalar_supg.py"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("verify_scalar_supg", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_script_writes_csv_and_figures(script, tmp_path):
    pytest.importorskip("matplotlib")
    assert script.main(["--ns", "2", "4", "--kinds", "hex", "tet", "--out", str(tmp_path), "--device", "cpu"]) == 0
    rows = script.read_csv(tmp_path / "data" / "scalar_supg_mms.csv")
    assert len(rows) == 2 * 2 * 2  # regimes x kinds x meshes
    assert {r["kind"] for r in rows} == {"hex", "tet"}
    first = [r for r in rows if r["n"] == 2]
    assert all(np.isnan(r["order"]) for r in first)
    assert all(r["error"] > 0 for r in rows)
    for mode in ("light", "dark"):
        png = tmp_path / "figures" / f"scalar_supg_mms_{mode}.png"
        assert png.stat().st_size > 10_000
    # redraw from the CSV only
    assert script.main(["--plot-only", "--out", str(tmp_path)]) == 0


def _load(name):
    path = SCRIPT.parent / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_euler_script_writes_csv_and_figures(tmp_path):
    pytest.importorskip("matplotlib")
    script = _load("verify_euler_mms")
    assert script.main(["--ns", "2", "4", "--kinds", "hex", "--out", str(tmp_path), "--device", "cpu"]) == 0
    rows = script.read_csv(tmp_path / "data" / "euler_mms.csv")
    assert len(rows) == 2 * 1 * 2  # variants x kinds x meshes
    assert {r["variant"] for r in rows} == {"supg", "supg_sc"}
    assert all(r["error"] > 0 and r["steps"] > 0 for r in rows)
    assert all(np.isnan(r["order"]) for r in rows if r["n"] == 2)
    for mode in ("light", "dark"):
        assert (tmp_path / "figures" / f"euler_mms_{mode}.png").stat().st_size > 10_000
    assert script.main(["--plot-only", "--out", str(tmp_path)]) == 0


def test_onera_plot_script(tmp_path):
    pytest.importorskip("matplotlib")
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "post"))
    from test_sections import _wing

    walls = tmp_path / "walls.vtp"
    _wing().save(walls)
    script = _load("plot_onera_m6")
    assert script.main(["--walls", str(walls), "--markers", "wing", "--span", "1.0", "--out", str(tmp_path)]) == 0
    for mode in ("light", "dark"):
        assert (tmp_path / "figures" / f"onera_m6_cp_{mode}.png").stat().st_size > 10_000
