"""Scripts of the adapted ONERA M6 case (the meshes themselves need gmsh and a download)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from rans_warp.config.case import load_case

ROOT = Path(__file__).resolve().parents[2]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_comparison_fits_one_screen(tmp_path, capsys):
    compare = _load("onera_m6_compare")
    table = tmp_path / "om6_adaptation.csv"
    rows = [f"{k},{1000 * k},5000,,{k != 1},False,20,1,1e-9,0.27,0.017,-0.19,10.0,1.0,1e-9,{3e-4 if k else ''}" for k in range(9)]
    table.write_text("index,nodes,cells,wanted,converged,settled,steps,attempts,residual,CL,CD,CM,seconds,remesh_seconds,"
                     "wall_nodes,wall_faces\n" + "\n".join(rows))
    assert compare.main([str(table)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) <= 35 and max(map(len, lines)) < 150
    assert lines[-1].split()[:4] == ["8,000", "0.27000", "0.017000", "-0.19000"]
    assert [i for i, k in enumerate(lines[-9:]) if "NOT converged" in k] == [1]
    assert compare.main([str(tmp_path / "none.csv")]) == 1


def test_markers_of_mesh_and_case_agree():
    """Bounding boxes of the CAD faces in root chords; every name has a condition in the case."""
    marker = _load("onera_m6_meshes").wing_marker
    boxes = np.array([[0.0, 0.0, -0.049, 1.411, 1.476, 0.0], [0.994, 0.0, -0.0007, 1.415, 1.476, 0.0],
                      [0.861, 1.476, -0.027, 1.412, 1.503, 0.0], [0.852, 1.4705, -0.0117, 0.871, 1.488, 0.0022],
                      [1.411, 1.4756, -0.0006, 1.4147, 1.4765, 0.0004]])
    upper = boxes[:, [0, 1, 5, 3, 4, 2]] * [1, 1, -1, 1, 1, -1]
    names = [marker(b) for b in (*boxes, *upper)]
    parts = ["wing", "te", "tip", "tip_nose", "tip_te"]
    assert names == [f"{p}_lower" for p in parts] + [f"{p}_upper" for p in parts]
    case = load_case(ROOT / "cases" / "onera_m6" / "adapted.toml")
    assert set(case.boundaries) == {*names, "symmetry", "farfield"}
    assert case.adaptation.surface_tol == pytest.approx(3e-4)
