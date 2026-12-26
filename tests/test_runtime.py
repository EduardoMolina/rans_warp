"""Tests for :mod:`rans_warp.runtime`."""

import warnings
from types import SimpleNamespace

import pytest
import warp as wp

import rans_warp
from rans_warp.runtime import (
    DeviceInfo,
    RuntimeInfo,
    assign_partitions_to_devices,
    enable_peer_access,
    initialize,
    runtime_info,
    select_devices,
    warn_shared_gpus,
)


def test_package_version():
    assert isinstance(rans_warp.__version__, str) and rans_warp.__version__


def test_initialize_is_idempotent():
    initialize()
    initialize(quiet=True)
    assert wp.get_device("cpu").is_cpu


def test_runtime_info_consistent():
    info = runtime_info()
    assert isinstance(info, RuntimeInfo)
    assert info.warp_version == wp.__version__
    aliases = [d.alias for d in info.devices]
    assert "cpu" in aliases
    assert info.cuda_device_count == wp.get_cuda_device_count()
    assert len(info.peer_access) == info.cuda_device_count
    for i, row in enumerate(info.peer_access):
        assert row[i]
    text = info.summary()
    assert wp.__version__ in text and "cpu" in text


def test_device_info_cpu():
    d = DeviceInfo.from_device(wp.get_device("cpu"))
    assert d.alias == "cpu" and not d.is_cuda
    assert d.ordinal == -1 and d.arch == 0 and d.sm_count == 0


def test_select_devices_auto():
    devices = select_devices()
    assert devices == select_devices("auto")
    if wp.is_cuda_available() and wp.get_cuda_device_count() > 0:
        assert all(d.is_cuda for d in devices)
        assert len(devices) == wp.get_cuda_device_count()
    else:
        assert [d.alias for d in devices] == ["cpu"]


def test_select_devices_cpu_and_aliases():
    assert [d.alias for d in select_devices("cpu")] == ["cpu"]
    # duplicates are removed, order kept
    assert [d.alias for d in select_devices(["cpu", "cpu"])] == ["cpu"]


@pytest.mark.parametrize("bad", ["gpu", "cuda:99", ["cuda:99"], [], 0, -1, True])
def test_select_devices_invalid(bad):
    with pytest.raises(ValueError):
        select_devices(bad)


def test_select_devices_too_many_gpus():
    with pytest.raises(ValueError):
        select_devices(wp.get_cuda_device_count() + 1)


def test_select_devices_cuda_without_gpu():
    if wp.get_cuda_device_count() > 0:
        pytest.skip("CUDA device present")
    with pytest.raises(ValueError):
        select_devices("cuda")


def test_assign_partitions_round_robin():
    cpu = wp.get_device("cpu")
    assert assign_partitions_to_devices(3, [cpu]) == [cpu, cpu, cpu]
    a, b = object(), object()  # any device-like objects
    assert assign_partitions_to_devices(5, [a, b]) == [a, b, a, b, a]


@pytest.mark.parametrize("n, devs", [(0, ["x"]), (2, [])])
def test_assign_partitions_invalid(n, devs):
    with pytest.raises(ValueError):
        assign_partitions_to_devices(n, devs)


def test_warn_shared_gpus():
    """Only for more partitions than GPUs; the CPU is shared on purpose."""
    gpu, cpu = SimpleNamespace(is_cuda=True), wp.get_device("cpu")
    with pytest.warns(RuntimeWarning, match="4 partitions share 1 GPU, "):
        warn_shared_gpus(4, [gpu])
    with pytest.warns(RuntimeWarning, match="4 partitions share 3 GPUs, "):
        warn_shared_gpus(4, [gpu] * 3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_shared_gpus(4, [gpu] * 4)
        warn_shared_gpus(2, [gpu] * 4)
        warn_shared_gpus(4, [cpu])


def test_enable_peer_access_cpu_only():
    cpu = wp.get_device("cpu")
    assert enable_peer_access([cpu]) == [[True]]


@pytest.mark.gpu
def test_select_devices_gpu():
    devices = select_devices("cuda")
    assert devices and all(d.is_cuda for d in devices)
    assert select_devices(1) == devices[:1]


@pytest.mark.multigpu
def test_enable_peer_access_multigpu():
    devices = select_devices("cuda")
    access = enable_peer_access(devices)
    n = len(devices)
    assert len(access) == n and all(len(r) == n for r in access)
    assert all(access[i][i] for i in range(n))
    for i in range(n):
        for j in range(n):
            if i != j:
                assert access[i][j] == bool(wp.is_peer_access_supported(devices[i], devices[j]))
