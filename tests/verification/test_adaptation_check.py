"""The solver on stretched tetrahedra of a metric-based remesher (``scripts/adaptation_check.py``, milestone M17)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from rans_warp.io.mesh_io import read_mesh
from rans_warp.mesh.elements import CellType

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "adaptation_check.py"
#: Second grid of ``adaptation_check.py plate --cells 2550``: 884 nodes, made by Tucanos 0.5.0 (commit 18a817f).
GRID = Path(__file__).parent / "data" / "plate_adapted.lb8.ugrid"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("adaptation_check", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _table(out: str) -> list[list[str]]:
    """Cells of the result rows."""
    rows = [[c.strip() for c in line.strip("|\n").split("|")] for line in out.splitlines() if line.startswith("| ")]
    return [r for r in rows if r[0] not in ("grid", "---")]


def test_grid_is_stretched():
    mesh = read_mesh(GRID)
    x = mesh.coords[mesh.cells[CellType.TET]]
    edges = np.stack([x[:, b] - x[:, a] for a in range(4) for b in range(a)])
    volume = np.abs(np.linalg.det(x[:, 1:] - x[:, :1])) / 6
    longest = np.linalg.norm(edges, axis=2).max(axis=0)
    assert (longest**3 / volume).max() > 1e4  # 8.5 for a regular tetrahedron
    assert volume.sum() == pytest.approx(2.33 * 0.05, rel=1e-6)


def test_turbulent_plate_from_free_stream(script, cpu_device, capsys):
    args = ["plate", "--mesh", str(GRID), "--steps", "80", "--tol", "1e-8", "--device", str(cpu_device)]
    assert script.main(args) == 0
    (row,) = _table(capsys.readouterr().out)
    assert row[1] == "884" and row[4] == "yes"
    assert float(row[6]) == pytest.approx(0.005613, rel=1e-3)  # far from the plate's 0.0027: the grid is coarse


@pytest.mark.slow
@pytest.mark.parametrize("case, cells, tol", [("wedge", "6800", 0.002), ("plate", "10200,15300", 0.05)])
def test_loop(script, cpu_device, capsys, tmp_path, case, cells, tol):
    pytest.importorskip("pytucanos")
    assert script.main([case, "--cells", cells, "--out", str(tmp_path), "--device", str(cpu_device)]) == 0
    rows = _table(capsys.readouterr().out)
    assert len(rows) == cells.count(",") + 2
    reference = script.CASES[case].reference
    errors = [abs(float(r[6]) / reference - 1) for r in rows]
    assert errors[-1] < tol
    assert errors[-1] < errors[0]
