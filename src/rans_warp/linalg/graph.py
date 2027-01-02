"""Replay of fixed launch sequences as Warp graphs (CUDA graphs on GPUs).

Level-scheduled triangular solves issue one kernel launch per level, more
than a thousand per solve on the meshes of interest. Each ``wp.launch``
costs several microseconds of Python and driver time, so on a GPU the
solve is limited by launch overhead, not by the kernels. A sequence of
launches that always runs on the same buffers can be captured once and
replayed with a single :func:`warp.capture_launch`.

:class:`GraphRunner` wraps such a sequence (the *body*, a function without
arguments and without host synchronization). The first call runs the body
eagerly, which also loads the Warp modules it needs; the second call
captures it and launches the graph; later calls only launch. A change of
``key`` (e.g. the pointers of a matrix the body reads) captures again. If
capture fails (e.g. a CUDA device without a memory pool and a body that
allocates), the runner falls back to eager execution for good.

Capture is on by default on CUDA devices and off on the CPU (where it also
works, which the tests use). The environment variable ``RANS_WARP_CAPTURE``
(``0`` or ``1``) overrides the default, for profiling with and without it.

Launching a graph of thousands of kernels keeps the calling thread busy until
nearly all of them are queued, since the queue of a GPU holds about a thousand.
Called for one GPU after the other, the GPUs would then work in turn instead of
together. Inside :func:`launch_together` the graphs are collected and launched at
its end from one thread per device. Only the launch of a finished graph runs in
these threads, a single call of the CUDA driver. ``RANS_WARP_LAUNCH_THREADS=0``
launches one after the other.
"""

from __future__ import annotations

import os
import warnings
import weakref
from collections.abc import Callable, Hashable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import warp as wp

__all__ = ["GraphRunner", "capture_default", "launch_together"]

_waiting: list | None = None  # graphs collected by launch_together
_pool: ThreadPoolExecutor | None = None


def capture_default(device) -> bool:
    """Whether graph capture is on by default on a device.

    Parameters
    ----------
    device : warp.context.Device or str
        The device.

    Returns
    -------
    bool
        ``RANS_WARP_CAPTURE`` if set (``"0"``/``"1"``), else ``True`` on CUDA devices.
    """
    env = os.environ.get("RANS_WARP_CAPTURE", "").strip()
    if env in ("0", "1"):
        return env == "1"
    return wp.get_device(device).is_cuda


def _launch_all(graphs: list) -> None:
    """Launch graphs of one device in their order."""
    device = graphs[0].device
    if device.is_cuda:
        device.make_current()  # the CUDA context belongs to the thread
    for graph in graphs:
        wp.capture_launch(graph)


@contextmanager
def launch_together() -> Iterator[None]:
    """Launch the captured graphs of several devices at the same time, at the end of the block.

    Every :class:`GraphRunner` called inside that has its graph is launched at the end of the block, one thread per
    device; the others run at once. So nothing inside the block may depend on what a runner called in it computes.
    """
    global _waiting, _pool
    if _waiting is not None:
        raise RuntimeError("launch_together cannot be nested")
    _waiting = []
    try:
        yield
        graphs = _waiting
    finally:
        _waiting = None
    by_device: dict[str, list] = {}
    for graph in graphs:
        by_device.setdefault(graph.device.alias, []).append(graph)
    groups = list(by_device.values())
    if len(groups) < 2 or os.environ.get("RANS_WARP_LAUNCH_THREADS", "").strip() == "0":
        for group in groups:
            _launch_all(group)
        return
    if _pool is None or _pool._max_workers < len(groups):
        _pool = ThreadPoolExecutor(len(groups), thread_name_prefix="graph-launch")
    for done in [_pool.submit(_launch_all, group) for group in groups]:
        done.result()


class GraphRunner:
    """Run a fixed launch sequence, captured as a graph after its first call.

    Parameters
    ----------
    device : warp.context.Device or str
        Device the body launches on.
    body : callable
        Function that issues the launches, without arguments or, with ``owner``, of the owner. It must not read
        device data on the host, and must use the same buffers on every call
        (for a given ``key``).
    enabled : bool or None, optional
        Capture on or off; ``None`` uses :func:`capture_default`.
    owner : object, optional
        The object that holds this runner and that the body works on. It is passed to the body and kept by a weak reference only:
        a body that refers to it directly would form a cycle, and its arrays would stay allocated until Python's garbage
        collector runs, which does not know about their size.

    Attributes
    ----------
    enabled : bool
        Whether capture is (still) used.
    captures : int
        Number of captures made (for tests and diagnostics).
    """

    def __init__(self, device, body: Callable[..., None], enabled: bool | None = None, owner: object = None):
        self.device = wp.get_device(device)
        if owner is None:
            self.body = body
        else:
            ref = weakref.ref(owner)
            self.body = lambda: body(ref())
        self.enabled = capture_default(self.device) if enabled is None else bool(enabled)
        self.captures = 0
        self._graph = None
        self._key: Hashable = None
        self._warm_key: Hashable = None

    def reset(self) -> None:
        """Drop the captured graph (the next call runs eagerly, the one after captures)."""
        self._graph = None
        self._key = self._warm_key = None

    def __call__(self, key: Hashable = ()) -> None:
        """Run the body: eagerly, or by launching the graph captured for ``key``.

        Parameters
        ----------
        key : hashable, optional
            Identifies the buffers the body uses; a new key captures again.
        """
        if not self.enabled:
            self.body()
            return
        if self._graph is not None and key == self._key:
            if _waiting is not None:
                _waiting.append(self._graph)
            else:
                wp.capture_launch(self._graph)
            return
        if key != self._warm_key:  # first call for this key: eager, loads the modules
            self._graph = None
            self._warm_key = key
            self.body()
            return
        try:
            with wp.ScopedCapture(device=self.device, force_module_load=False) as cap:
                self.body()
        except Exception as err:  # noqa: BLE001 -- any capture failure: run eagerly from now on
            warnings.warn(f"graph capture failed on {self.device} ({err}); running eagerly", RuntimeWarning,
                          stacklevel=2)
            self.enabled = False
            self._graph = None
            self.body()
            return
        self._graph, self._key = cap.graph, key
        self.captures += 1
        wp.capture_launch(self._graph)
