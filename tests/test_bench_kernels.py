"""Which version of the code ``scripts/bench_kernels.py`` times."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("other", [False, True])
def test_times_its_own_folder_unless_pythonpath_names_another(tmp_path, other):
    """Two versions compared with ``PYTHONPATH`` must not time the same kernels twice."""
    (tmp_path / "rans_warp").mkdir()
    (tmp_path / "rans_warp" / "__init__.py").write_text('print("the other version")\nraise SystemExit(0)\n')
    path = str(tmp_path if other else tmp_path / "empty")
    out = subprocess.run([sys.executable, ROOT / "scripts" / "bench_kernels.py", "--device", "cpu", "--nodes", "27", "--kinds",
                          "hex", "--vectors", "2", "--seconds", "0"], env={**os.environ, "PYTHONPATH": path},
                         capture_output=True, text=True, check=True).stdout
    assert ("the other version" in out) == other
    if not other:
        assert str(ROOT / "src" / "rans_warp") in out and "jacobian" in out
