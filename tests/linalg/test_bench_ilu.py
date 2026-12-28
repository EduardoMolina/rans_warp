"""The timing script of the ILU preconditioners (``scripts/bench_ilu.py``) on a small case."""

import runpy
from pathlib import Path

import pytest

from rans_warp.io.mesh_io import write_mesh
from rans_warp.mesh.generators import flat_plate_mesh

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "bench_ilu.py"

CASE = """
[mesh]
file = "plate.su2"
[flow]
equations = "rans"
mach = 0.3
reynolds = 1e5
reference_temperature = 300.0
[boundaries]
plate = "no_slip_adiabatic"
symmetry = "slip_wall"
side = "slip_wall"
inflow = "farfield"
outflow = "farfield"
top = "farfield"
[discretization]
variables = "VARIABLES"
[runtime]
device = "cuda:0"
"""


@pytest.mark.parametrize("variables,precision", [("conservative", "double"), ("primitive", "single")])
def test_runs(tmp_path, monkeypatch, capsys, variables, precision):
    """Everything runs on ``--device``, also if the case names another device."""
    write_mesh(tmp_path / "plate.su2", flat_plate_mesh("hex", (2, 4, 4)))
    (tmp_path / "case.toml").write_text(CASE.replace("VARIABLES", variables))
    monkeypatch.setattr("sys.argv", ["bench_ilu.py", str(tmp_path / "case.toml"), "--device", "cpu", "--repeat", "1",
                                     "--sweeps", "2", "--ilu-precision", precision])
    runpy.run_path(str(SCRIPT), run_name="__main__")
    out = capsys.readouterr().out
    assert f"{precision}-precision factors" in out
    assert "capture on " in out and "capture off" in out
    errors = [float(line.split("=")[-1]) for line in out.splitlines() if "max |capture on - off|" in line]
    assert len(errors) == 2 and max(errors) < 1e-12
