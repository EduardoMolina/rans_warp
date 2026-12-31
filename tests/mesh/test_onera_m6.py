"""The ONERA M6 script (``scripts/onera_m6_rans.py``): grids with a chosen y+, and a run from the grid to the table."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from rans_warp.mesh.geometry import cell_volumes
from rans_warp.mesh.topology import check_boundary

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("onera_m6_rans", ROOT / "scripts" / "onera_m6_rans.py")
m6 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m6)
DATA = json.loads((ROOT / "cases" / "onera_m6" / "experiment.json").read_text())


def _wall(mesh):
    return mesh.coords[mesh.boundary_nodes(["wing"])]


def test_geometry():
    """Valid grids with the same wing surface for every y+, on the planform and section of the TMR."""
    grids = {y: m6.make_grid("coarse", y, DATA) for y in (1.0, 50.0)}
    for mesh in grids.values():
        assert check_boundary(mesh).ok
        assert min(d.numpy().min() for _, d in cell_volumes(mesh.to_device("cpu")).values()) > 0.0
    np.testing.assert_allclose(*(w[np.lexsort(np.round(w, 9).T)] for w in map(_wall, grids.values())), atol=1e-12)
    w = _wall(grids[50.0])
    chord = [np.ptp(w[np.isclose(w[:, 1], b), 0]) for b in (0.0, DATA["semispan"])]
    np.testing.assert_allclose(chord, [1.0, DATA["tip_chord"]], rtol=1e-3)
    assert w[:, 1].max() == pytest.approx(1218.535 / 810.491484, abs=3e-4)  # half a body of revolution, as in the TMR
    assert 0.5 * sum(chord) * DATA["semispan"] == pytest.approx(DATA["reference_area"], rel=1e-3)
    assert np.ptp(w[w[:, 1] == 0.0][:, 2]) == pytest.approx(0.0973, abs=1e-3)  # thickness


def test_first_cell_height():
    mesh, h = m6.make_grid("coarse", 50.0, DATA), m6.first_spacing(50.0)
    wing = set(mesh.boundary_nodes(["wing"]).tolist())
    height = []
    for conn in mesh.cells.values():
        for c in conn:
            on = [n for n in c if n in wing]
            if len(on) == 4 and len(c) == 8:
                x = mesh.coords
                n = np.cross(x[on[1]] - x[on[0]], x[on[2]] - x[on[0]])
                height += [abs(np.dot(x[k] - x[on[0]], n)) / np.linalg.norm(n) for k in c if k not in wing]
    assert 0.5 * h < np.median(height) < 1.1 * h  # the spacing scales with the local chord


def test_run_and_table(tmp_path, monkeypatch, capsys):
    """A step on a tiny grid; a second call reads the result."""
    monkeypatch.setitem(m6.SIZES, "coarse", {"around": 24, "wake": 4, "span": 4, "interior": 3, "growth": 3.0,
                                             "tip_step": 0.05, "nose_step": 5e-3, "trailing_step": 2e-2})
    argv = ["--y-plus", "50", "--rel-tol", "0.9", "--out", str(tmp_path), "--device", "cpu", "--quiet", "--figures", str(tmp_path)]
    assert m6.main(argv) == 0
    first = json.loads((tmp_path / "m6_coarse_y50_wall_function_result.json").read_text())
    assert first["converged"] and first["y_plus_found"][0] > 0.0 and first["CL"] > 0.0 and first["cp_rms"] > 0.0
    with monkeypatch.context() as patch:
        patch.setattr(m6, "write_grid", lambda *a: pytest.fail("the run is finished"))
        assert m6.main(argv) == 0
    text = capsys.readouterr().out
    assert "coarse y+ 50 wall function" in text and "CFL3D" in text
    assert max(len(line) for line in m6.table([first], DATA).splitlines()) <= 130
    assert (tmp_path / "onera_m6_rans_cp_light.png").exists()
    monkeypatch.setitem(m6.SIZES["coarse"], "interior", 4)  # results of other grids are not used
    assert m6.main(argv) == 0
    assert json.loads((tmp_path / "m6_coarse_y50_wall_function_result.json").read_text())["nodes"] > first["nodes"]


def test_pressure_difference_of_the_measurements():
    secs = {}
    for eta, taps in zip(DATA["stations"], DATA["pressure"]):
        t = np.array(taps)
        secs[eta] = {}
        for side in (1, -1):
            s = t[t[:, 1] == side]
            s = s[np.argsort(s[:, 0], kind="stable")]
            secs[eta][side] = s[:, 0], s[:, 2] + 0.1
    assert m6.pressure_difference(secs, DATA) == pytest.approx(0.1, abs=5e-3)
