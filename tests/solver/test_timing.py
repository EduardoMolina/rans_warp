"""Tests of the comparison of one GPU with all (``RANS_WARP_TIMING``)."""

import numpy as np
import pytest
import warp as wp

from rans_warp.discretization.distributed import DistributedDiscretization
from rans_warp.discretization.euler import EulerDiscretization
from rans_warp.mesh.generators import box_mesh
from rans_warp.mesh.partition import partition_mesh
from rans_warp.physics.gas import FreeStream
from rans_warp.solver.ptc import PTCSettings, solve_ptc


@pytest.mark.parametrize("devices", ["cpu", pytest.param("cuda", marks=pytest.mark.multigpu)])
def test_timing_does_not_change_the_run(devices, monkeypatch, capsys):
    fs = FreeStream(mach=0.5, alpha=3.0)
    mesh = box_mesh("hex", 5, perturb=0.2, seed=1)
    bcs = {m.name: "slip_wall" if m.name == "zmin" else "farfield" for m in mesh.markers}
    devs = [d.alias for d in wp.get_cuda_devices()] if devices == "cuda" else ["cpu"]
    settings = PTCSettings(preconditioner="ilu0_colored", max_iterations=4, rel_tol=1e-30, jfnk=False, verbose=True)
    runs, out = [], []
    for value in ("0", "1"):
        monkeypatch.setenv("RANS_WARP_TIMING", value)
        disc = DistributedDiscretization(partition_mesh(mesh, max(3, len(devs))),
                                         lambda part, dev: EulerDiscretization(part.mesh, fs, bcs, device=dev), devs)
        res = solve_ptc(disc, disc.freestream_state(), settings)
        runs.append([h.residual for h in res.history])
        out.append(capsys.readouterr().out)
    np.testing.assert_array_equal(runs[0], runs[1]) if devices == "cpu" else np.testing.assert_allclose(*runs, rtol=1e-6)
    assert "timing on" not in out[0]
    table = out[1][out[1].index(f"timing on {len(devs)} device(s)"):]
    for name in ("residual", "Jacobian", "factorization", "triangular solves", "matrix product", "halo exchange"):
        assert name in table
