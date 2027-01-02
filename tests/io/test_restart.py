"""Tests of restart files (rans_warp.io.restart)."""

import h5py
import numpy as np
import pytest

from rans_warp.io.restart import FORMAT, RestartData, RestartError, read_restart, write_restart


def _data(n=5, seed=0):
    rng = np.random.default_rng(seed)
    return RestartData(state=rng.random((n, 6)), variables="primitive", coords=rng.random((n, 3)) * 10.0,
                       iteration=42, cfl=1234.5, initial_residual=2.7, residual=3.1e-5, equations="rans",
                       history="iteration,residual\n0,2.7\n42,3.1e-05\n", gamma=1.113)


def test_restart_round_trip(tmp_path):
    d = _data()
    path = write_restart(tmp_path / "r.h5", d)
    assert path == tmp_path / "r.h5"
    assert [p.name for p in tmp_path.iterdir()] == ["r.h5"]  # the temporary file was renamed
    e = read_restart(path)
    np.testing.assert_array_equal(e.state, d.state)  # bitwise
    np.testing.assert_array_equal(e.coords, d.coords)
    for k in ("variables", "iteration", "cfl", "initial_residual", "residual", "equations", "history", "gamma"):
        assert getattr(e, k) == getattr(d, k)
    assert isinstance(e.iteration, int) and isinstance(e.variables, str) and isinstance(e.history, str)


def test_restart_overwrites_an_existing_file(tmp_path):
    write_restart(tmp_path / "r.h5", _data(seed=1))
    d = _data(seed=2)
    write_restart(tmp_path / "r.h5", d)
    np.testing.assert_array_equal(read_restart(tmp_path / "r.h5").state, d.state)


def test_restart_empty_history(tmp_path):
    d = _data()
    d.history = ""
    assert read_restart(write_restart(tmp_path / "r.h5", d)).history == ""


def test_restart_errors(tmp_path):
    with pytest.raises(RestartError, match="not found"):
        read_restart(tmp_path / "missing.h5")
    with h5py.File(tmp_path / "other.h5", "w") as f:
        f.attrs["format"] = "something else"
    with pytest.raises(RestartError, match="not a rans_warp restart"):
        read_restart(tmp_path / "other.h5")
    write_restart(tmp_path / "r.h5", _data())
    with h5py.File(tmp_path / "r.h5", "a") as f:
        assert f.attrs["format"] == FORMAT
        f.attrs["version"] = 99
    with pytest.raises(RestartError, match="version 99"):
        read_restart(tmp_path / "r.h5")
    (tmp_path / "junk.h5").write_bytes(b"not hdf5")
    with pytest.raises(RestartError):
        read_restart(tmp_path / "junk.h5")


def test_restart_check_mesh():
    d = _data()
    d.check_mesh(d.coords.copy(), "rans")
    d.check_mesh(d.coords + 1e-13, None)  # round-off of a re-read grid
    with pytest.raises(RestartError, match="5 nodes, the mesh has 4"):
        d.check_mesh(d.coords[:4])
    with pytest.raises(RestartError, match="node ordering"):
        d.check_mesh(d.coords[::-1])  # same nodes, another numbering
    with pytest.raises(RestartError, match="equations = 'rans'"):
        d.check_mesh(d.coords, "navier_stokes")


def test_restart_of_another_gas(tmp_path):
    d = _data()
    d.check_mesh(d.coords, "rans", 1.113)
    with pytest.raises(RestartError, match="gamma = 1.113, the run uses 1.4"):
        d.check_mesh(d.coords, "rans", 1.4)
    # files written before the gas was recorded are from air
    write_restart(tmp_path / "r.h5", d)
    with h5py.File(tmp_path / "r.h5", "a") as f:
        del f.attrs["gamma"]
    assert read_restart(tmp_path / "r.h5").gamma == 1.4
