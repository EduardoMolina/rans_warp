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
