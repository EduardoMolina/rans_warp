"""The memory measurement of a case (``scripts/memory_check.py``) on a small plate."""

import importlib.util
import re
from pathlib import Path

import pytest

from rans_warp.config.case import load_case
from rans_warp.discretization import element_matrix
from rans_warp.io.mesh_io import write_mesh
from rans_warp.mesh.generators import flat_plate_mesh
from rans_warp.solver.driver import build_discretization

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "memory_check.py"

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
variables = "primitive"
[solver]
preconditioner = "ilu0"
cfl_cap = 100.0
linear_restart = 20
[runtime]
device = "cpu"
[parallel]
devices = "cpu"
"""


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("memory_check", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_peaks(script, tmp_path, capsys, monkeypatch):
    # the plate has 216 nodes: the buffer of the Jacobian assembly would be larger than the arrays of the linear solve
    monkeypatch.setattr(element_matrix, "BUFFER_BYTES", dict.fromkeys(element_matrix.BUFFER_BYTES, 1 << 16))
    mesh = flat_plate_mesh("hex", (3, 8, 8))
    write_mesh(tmp_path / "plate.su2", mesh)
    (tmp_path / "case.toml").write_text(CASE)

    def peaks(*args):
        assert script.main([str(tmp_path / "case.toml"), *args]) == 0
        row = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("| cpu"))
        return [round(1e9 * float(x)) for x in re.findall(r"\d+\.\d{6}", row)]

    double, single, more = peaks(), peaks("--ilu-precision", "single"), peaks("--linear-restart", "50")
    assert len(double) == 3 and double[0] < double[1] <= double[2]
    pat = build_discretization(load_case(tmp_path / "case.toml"), mesh).pattern
    for d, s, m in zip(double[1:], single[1:], more[1:]):  # printed to 1000 bytes; the runs of one process differ by a few small arrays
        assert abs(d - s - 144 * (pat.nnz + mesh.n_nodes)) <= 5000  # half of the factors, 521 kB
        assert abs(m - d - 30 * 48 * mesh.n_nodes) <= 5000  # 30 more vectors, 311 kB
    assert len(peaks("--partitions", "3")) == 3


def test_errors(script, tmp_path, capsys):
    write_mesh(tmp_path / "plate.su2", flat_plate_mesh("hex", (2, 3, 3)))
    (tmp_path / "case.toml").write_text(CASE.replace('"ilu0"', '"diag"'))
    assert script.main([str(tmp_path / "case.toml"), "--ilu-precision", "single"]) == 2
    assert "error: " in capsys.readouterr().out
