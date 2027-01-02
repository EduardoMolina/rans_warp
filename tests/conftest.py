"""Shared pytest configuration.

* Initializes Warp quietly once per session.
* Skips tests marked ``gpu`` when no CUDA device exists, and tests marked
  ``multigpu`` when fewer than two CUDA devices exist, so the same suite runs
  on a CPU-only laptop and on a multi-GPU node.
* ``RANS_WARP_TEST_DEVICE`` (e.g. ``cuda:0``) redirects the ``cpu_device``
  fixture, used by most discretization and solver tests, to that device, so
  the whole suite can be run on a GPU.
* Every test starts with the kernels of air: a discretization selects the ratio of
  specific heats of its gas for the whole process.
* ``multigpu`` tests run with Warp's strict array access check: by default a
  launch on one GPU silently accepts arrays of another one, and the resulting
  illegal access is reported much later, by an unrelated call.
"""

import os

import pytest
import warp as wp

from rans_warp.physics.gas import GAMMA, use_gamma
from rans_warp.runtime import initialize

# Initialize before any device query below (fixture params are evaluated at import).
initialize(quiet=True)


def pytest_collection_modifyitems(config, items):
    n_cuda = wp.get_cuda_device_count()
    skip_gpu = pytest.mark.skip(reason="requires a CUDA device")
    skip_mgpu = pytest.mark.skip(reason="requires at least two CUDA devices")
    for item in items:
        if item.get_closest_marker("gpu") and n_cuda < 1:
            item.add_marker(skip_gpu)
        if item.get_closest_marker("multigpu") and n_cuda < 2:
            item.add_marker(skip_mgpu)


@pytest.fixture(autouse=True)
def _air():
    """Tests that launch kernels without a discretization expect the gas of the last test to be gone."""
    use_gamma(GAMMA)


@pytest.fixture(autouse=True)
def _strict_launch_devices(request):
    """Reject launches with arrays of another device in ``multigpu`` tests."""
    if request.node.get_closest_marker("multigpu") is None:
        yield
        return
    mode = wp.config.launch_array_access_mode
    wp.config.launch_array_access_mode = wp.config.LaunchArrayAccessMode.STRICT
    yield
    wp.config.launch_array_access_mode = mode


@pytest.fixture(scope="session")
def cpu_device():
    """The Warp CPU device, or ``$RANS_WARP_TEST_DEVICE`` when set."""
    return wp.get_device(os.environ.get("RANS_WARP_TEST_DEVICE") or "cpu")


@pytest.fixture(scope="session", params=["cpu"] + [d.alias for d in wp.get_cuda_devices()])
def device(request):
    """Every available Warp device (CPU, plus each GPU when present)."""
    return wp.get_device(request.param)
