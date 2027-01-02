"""Warp runtime initialization and device management.

This module is the single place where ``rans_warp`` initializes Warp and
decides which compute devices a run uses. Everything else receives
:class:`warp.context.Device` objects from here.

Design notes
------------
* Warp exposes one ``"cpu"`` device and one ``"cuda:<i>"`` device per GPU
  (``wp.get_cuda_devices``). On macOS Warp is CPU-only, so ``"cpu"`` is the
  only device available there.
* Multi-GPU runs place one mesh partition per device. To exercise the
  partitioned code paths on machines with fewer devices than partitions
  (e.g. on the CPU during development), :func:`assign_partitions_to_devices`
  maps several partitions to the same device ("simulated ranks").
* Direct GPU-to-GPU (peer) copies are enabled with
  :func:`enable_peer_access` where the hardware supports them.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import warp as wp

__all__ = [
    "DeviceInfo",
    "RuntimeInfo",
    "assign_partitions_to_devices",
    "enable_peer_access",
    "initialize",
    "runtime_info",
    "select_devices",
    "usable_threads",
    "warn_shared_gpus",
]

_MAX_THREADS = 32  # each may hold work arrays of a few bytes per node of the mesh


def usable_threads(tasks: int) -> int:
    """Number of threads for independent NumPy and SciPy work on the host.

    Both release the interpreter lock in their loops.

    Parameters
    ----------
    tasks : int
        Number of independent pieces of work.

    Returns
    -------
    int
        At least 1, at most the processors this process may use (a batch system may allow fewer than there are).
    """
    usable = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    return max(1, min(tasks, usable, _MAX_THREADS))


def initialize(quiet: bool = True) -> None:
    """Initialize Warp once for the whole process.

    Calling this function more than once is harmless: Warp's own ``wp.init``
    is idempotent and only the first call loads the runtime.

    Parameters
    ----------
    quiet : bool, optional
        If ``True`` (default), suppress Warp's start-up banner and
        module-load messages by raising ``warp.config.log_level`` to
        ``warp.LOG_WARNING``; if ``False``, use Warp's default (``LOG_INFO``).

    Notes
    -----
    The memory pools of the GPUs keep what is freed. By default CUDA returns it to the
    driver whenever the program waits for a GPU, and every step would map tens of
    gigabytes again. ``RANS_WARP_KEEP_MEMORY=0`` leaves the default.

    Warp 1.19 controls its messages with ``warp.config.log_level``; the
    older ``warp.config.quiet`` flag no longer has any effect.
    """
    wp.config.log_level = wp.LOG_WARNING if quiet else wp.LOG_INFO
    wp.init()
    if os.environ.get("RANS_WARP_KEEP_MEMORY", "").strip() != "0":
        for d in wp.get_cuda_devices():
            if d.is_mempool_enabled:
                wp.set_mempool_release_threshold(d, 1.0)


@dataclass(frozen=True)
class DeviceInfo:
    """Static description of one Warp compute device.

    Attributes
    ----------
    alias : str
        Warp device alias, e.g. ``"cpu"`` or ``"cuda:0"``.
    name : str
        Hardware name reported by Warp (e.g. ``"NVIDIA A100-SXM4-80GB"``).
    is_cuda : bool
        ``True`` for a CUDA GPU, ``False`` for the CPU.
    ordinal : int
        CUDA ordinal of the GPU, ``-1`` for the CPU.
    total_memory : int
        Device memory in bytes (``0`` when Warp does not report it, e.g. CPU).
    sm_count : int
        Number of streaming multiprocessors (``0`` for the CPU).
    arch : int
        CUDA compute capability as an integer, e.g. ``80`` (``0`` for the CPU).
    """

    alias: str
    name: str
    is_cuda: bool
    ordinal: int
    total_memory: int
    sm_count: int
    arch: int

    @classmethod
    def from_device(cls, device: wp.context.Device) -> DeviceInfo:
        """Build a :class:`DeviceInfo` from a Warp device.

        Parameters
        ----------
        device : warp.context.Device
            The device to describe.

        Returns
        -------
        DeviceInfo
            Static information about ``device``.
        """
        return cls(
            alias=device.alias,
            name=device.name,
            is_cuda=bool(device.is_cuda),
            ordinal=int(device.ordinal) if device.is_cuda else -1,
            total_memory=int(device.total_memory or 0),
            sm_count=int(device.sm_count or 0) if device.is_cuda else 0,
            arch=int(device.arch or 0) if device.is_cuda else 0,
        )


@dataclass(frozen=True)
class RuntimeInfo:
    """Snapshot of the Warp runtime and the devices it can use.

    Attributes
    ----------
    warp_version : str
        Installed Warp version.
    cuda_available : bool
        Whether Warp was built with CUDA and found a driver.
    devices : tuple of DeviceInfo
        All devices Warp exposes, CPU first.
    peer_access : tuple of tuple of bool
        ``peer_access[i][j]`` tells whether CUDA device ``i`` can directly
        access memory of CUDA device ``j`` (diagonal is ``True``). Indices
        follow the order of the CUDA devices in :attr:`devices`. Empty when
        no GPU is present.
    """

    warp_version: str
    cuda_available: bool
    devices: tuple[DeviceInfo, ...]
    peer_access: tuple[tuple[bool, ...], ...]

    @property
    def cuda_device_count(self) -> int:
        """int: Number of CUDA devices."""
        return sum(1 for d in self.devices if d.is_cuda)

    def summary(self) -> str:
        """Return a human-readable, multi-line description of the runtime.

        Returns
        -------
        str
            Text listing the Warp version, every device and, if several GPUs
            are present, the peer-access matrix.
        """
        lines = [f"Warp {self.warp_version} (CUDA available: {self.cuda_available})"]
        for d in self.devices:
            if d.is_cuda:
                mem_gib = d.total_memory / 2**30
                lines.append(f"  {d.alias:<8} {d.name}  sm_{d.arch}  {d.sm_count} SMs  {mem_gib:.1f} GiB")
            else:
                lines.append(f"  {d.alias:<8} {d.name}")
        if len(self.peer_access) > 1:
            lines.append("  peer access (row can access column):")
            for i, row in enumerate(self.peer_access):
                lines.append(f"    cuda:{i}  " + " ".join("Y" if p else "." for p in row))
        return "\n".join(lines)


def runtime_info() -> RuntimeInfo:
    """Query Warp for its version, devices and GPU peer-access capabilities.

    Initializes Warp if needed.

    Returns
    -------
    RuntimeInfo
        The current runtime description.
    """
    initialize()
    devices = wp.get_devices()
    cuda = wp.get_cuda_devices()
    peer = tuple(
        tuple(a == b or bool(wp.is_peer_access_supported(a, b)) for b in cuda) for a in cuda
    )
    return RuntimeInfo(
        warp_version=wp.__version__,
        cuda_available=bool(wp.is_cuda_available()),
        devices=tuple(DeviceInfo.from_device(d) for d in devices),
        peer_access=peer,
    )


def select_devices(spec: str | int | Sequence[str] | None = None) -> list[wp.context.Device]:
    """Choose the compute devices for a run.

    Parameters
    ----------
    spec : str, int, sequence of str or None
        Which devices to use:

        * ``None`` or ``"auto"``: every CUDA device if any exist, otherwise
          ``["cpu"]``.
        * ``"cpu"``: the CPU only.
        * ``"cuda"``: every CUDA device (error if there is none).
        * an ``int`` ``n``: the first ``n`` CUDA devices.
        * a sequence of aliases, e.g. ``["cuda:0", "cuda:2"]``.

    Returns
    -------
    list of warp.context.Device
        The selected devices, without duplicates, in the requested order.

    Raises
    ------
    ValueError
        If the specification is malformed, names an unknown device, or asks
        for more GPUs than are available.
    """
    initialize()
    cuda = wp.get_cuda_devices()

    if spec is None or spec == "auto":
        return list(cuda) if cuda else [wp.get_device("cpu")]
    if spec == "cpu":
        return [wp.get_device("cpu")]
    if spec == "cuda":
        if not cuda:
            raise ValueError("Device spec 'cuda' requested but no CUDA device is available.")
        return list(cuda)
    if isinstance(spec, bool):
        raise ValueError(f"Invalid device spec: {spec!r}")
    if isinstance(spec, int):
        if spec < 1:
            raise ValueError(f"Number of devices must be >= 1, got {spec}.")
        if spec > len(cuda):
            raise ValueError(f"Requested {spec} CUDA devices but only {len(cuda)} available.")
        return list(cuda[:spec])
    if isinstance(spec, str):
        raise ValueError(f"Unknown device spec {spec!r}; use 'auto', 'cpu', 'cuda', an int or a list of aliases.")

    available = {d.alias: d for d in wp.get_devices()}
    selected: list[wp.context.Device] = []
    for alias in spec:
        if alias not in available:
            raise ValueError(f"Unknown device {alias!r}; available: {sorted(available)}.")
        if available[alias] not in selected:
            selected.append(available[alias])
    if not selected:
        raise ValueError("Empty device list.")
    return selected


def assign_partitions_to_devices(
    n_partitions: int, devices: Sequence[wp.context.Device]
) -> list[wp.context.Device]:
    """Map mesh partitions to devices, round-robin.

    With as many partitions as devices this is one partition per device.
    With more partitions than devices, several partitions share a device;
    this "simulated ranks" mode is how the multi-device code paths are tested
    on a single CPU or GPU.

    Parameters
    ----------
    n_partitions : int
        Number of mesh partitions (``>= 1``).
    devices : sequence of warp.context.Device
        Devices returned by :func:`select_devices` (non-empty).

    Returns
    -------
    list of warp.context.Device
        ``result[p]`` is the device that owns partition ``p``.

    Raises
    ------
    ValueError
        If ``n_partitions < 1`` or ``devices`` is empty.
    """
    if n_partitions < 1:
        raise ValueError(f"n_partitions must be >= 1, got {n_partitions}.")
    if len(devices) == 0:
        raise ValueError("At least one device is required.")
    return [devices[p % len(devices)] for p in range(n_partitions)]


def warn_shared_gpus(n_partitions: int, devices: Sequence[wp.context.Device]) -> None:
    """Warn if several mesh partitions have to share a GPU.

    The results are the same, but the memory of all partitions has to fit on fewer GPUs
    than meant, and times say nothing about the scaling. The usual cause is a session or
    batch job that sees only some of the GPUs of the node. No warning on the CPU, where
    sharing is how the partitioned solver is tested.

    Parameters
    ----------
    n_partitions : int
        Number of mesh partitions.
    devices : sequence of warp.context.Device
        Devices returned by :func:`select_devices`.
    """
    n = len(devices)
    if n_partitions > n and all(d.is_cuda for d in devices):
        warnings.warn(f"{n_partitions} partitions share {n} GPU{'s' if n > 1 else ''}, the only one{'s' if n > 1 else ''} in use: "
                      f"all their memory has to fit there. If the node has more GPUs, check CUDA_VISIBLE_DEVICES, the GPUs "
                      f"requested from the batch system and [parallel] devices", RuntimeWarning, stacklevel=3)


def enable_peer_access(devices: Sequence[wp.context.Device]) -> list[list[bool]]:
    """Enable direct peer-to-peer access between all pairs of CUDA devices.

    Pairs that the hardware cannot connect are left disabled; Warp then
    stages cross-device copies through host memory. CPU devices are ignored.

    Parameters
    ----------
    devices : sequence of warp.context.Device
        Devices used by the run.

    Returns
    -------
    list of list of bool
        ``result[i][j]`` is ``True`` when ``devices[i]`` can directly access
        ``devices[j]`` after the call (always ``True`` on the diagonal,
        ``False`` whenever either device is a CPU and ``i != j``).
    """
    n = len(devices)
    access = [[i == j for j in range(n)] for i in range(n)]
    for i, a in enumerate(devices):
        for j, b in enumerate(devices):
            if i == j or not (a.is_cuda and b.is_cuda):
                continue
            if wp.is_peer_access_supported(a, b):
                wp.set_peer_access_enabled(a, b, True)
                access[i][j] = True
    return access
