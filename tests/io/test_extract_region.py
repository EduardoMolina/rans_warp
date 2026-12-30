"""The region script (``scripts/extract_region.py``) on a small restart file."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from rans_warp.io.restart import RestartData, write_restart
from rans_warp.mesh.generators import box_mesh
from rans_warp.physics.variables import to_conservative

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "extract_region.py"


@pytest.mark.parametrize("variables", ["primitive", "conservative"])
def test_extract_region(variables, tmp_path, capsys):
    spec = importlib.util.spec_from_file_location("extract_region", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    x = box_mesh("hex", 6).coords
    X = np.tile([1 / 1.4, 0.5, 0.0, 0.0, 1.0, 0.1], (len(x), 1))
    cold, far = np.argmin(np.linalg.norm(x - 0.5, axis=1)), np.argmin(np.linalg.norm(x, axis=1))
    X[cold, 4], X[far, 4] = 0.25, 0.125
    state = X if variables == "primitive" else to_conservative(X, "primitive")
    path = write_restart(tmp_path / "r.h5", RestartData(state, variables, x, 12, 0.1, 5.0, 2.0, "rans", "step,residual\n"))
    save = tmp_path / "region.npz"
    args = [str(path), "--center", "0.5", "0.5", "0.5", "--size", "0.2", "0.2", "0.2", "--save", str(save)]
    assert script.main(args) == 0
    whole, region = capsys.readouterr().out.split("Region")
    first = [next(ln for ln in part.splitlines() if ln.split()[:2] == ["low", "T"]).split() for part in (whole, region)]
    assert [int(ln[2]) for ln in first] == [far, cold]
    assert [float(ln[6]) for ln in first] == [0.125, 0.25]
    assert float(first[1][7]) == pytest.approx(4.0)  # density at the free-stream pressure
    with np.load(save) as d:
        assert len(d["nodes"]) == 27 and np.all(np.abs(d["coords"] - 0.5) <= 0.2)
        np.testing.assert_array_equal(d["state"], state[d["nodes"]])
        assert str(d["variables"]) == variables and str(d["history"]).startswith("step")
    assert script.main([str(path), "--center", "99", "9", "9", "--save", str(save)]) == 2
    assert script.main([str(tmp_path / "none.h5"), "--center", "0", "0", "0"]) == 2
