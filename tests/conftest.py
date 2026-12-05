"""Shared pytest configuration.

* Initializes Warp quietly once per session.
* Skips tests marked ``gpu`` when no CUDA device exists, and tests marked
  ``multigpu`` when fewer than two CUDA devices exist, so the same suite runs
  on a CPU-only laptop and on a multi-GPU node.
"""

import pytest
import warp as wp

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


@pytest.fixture(scope="session")
def cpu_device():
    """The Warp CPU device."""
    return wp.get_device("cpu")


@pytest.fixture(scope="session", params=["cpu"] + [d.alias for d in wp.get_cuda_devices()])
def device(request):
    """Every available Warp device (CPU, plus each GPU when present)."""
    return wp.get_device(request.param)
