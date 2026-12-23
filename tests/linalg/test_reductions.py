"""Inner product on the arrays' own device.

* value against NumPy, returned and written to ``out``;
* the native routine is called with the arrays' device current (Warp 1.19
  does not ensure it: a wrong device is an illegal memory access on several
  GPUs), and the caller's device is restored;
* no module calls ``warp.utils.array_inner`` directly;
* on several GPUs, arrays on each GPU while another one is current.
"""

from pathlib import Path

import numpy as np
import pytest
import warp as wp

import rans_warp
from rans_warp.linalg import reductions
from rans_warp.linalg.reductions import inner_product
from rans_warp.types import vec6d


def _arrays(device, n=50):
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(2, n, 6))
    return a, b, wp.array(a, dtype=vec6d, device=device), wp.array(b, dtype=vec6d, device=device)


def test_inner_product_value(device):
    a, b, wa, wb = _arrays(device)
    ref = float((a * b).sum())
    assert inner_product(wa, wb) == pytest.approx(ref, rel=1e-12)
    out = wp.zeros(1, dtype=wp.float64, device=device)
    assert inner_product(wa, wb, out=out) is out
    assert out.numpy()[0] == pytest.approx(ref, rel=1e-12)


def test_runs_with_the_arrays_device_current(device, monkeypatch):
    _, _, wa, wb = _arrays(device)
    entered = []

    class Scope(wp.ScopedDevice):
        def __enter__(self):
            entered.append(self.device)
            return super().__enter__()

    def spy(a, b, out=None):
        assert entered == [a.device]
        assert wp.get_device() == a.device
        return 1.0

    monkeypatch.setattr(reductions.wp, "ScopedDevice", Scope)
    monkeypatch.setattr(reductions, "array_inner", spy)
    before = wp.get_device()
    assert inner_product(wa, wb) == 1.0
    assert wp.get_device() == before


def test_array_inner_only_called_through_the_wrapper():
    root = Path(rans_warp.__file__).parent
    users = {p.relative_to(root).as_posix() for p in root.rglob("*.py")
             if "import array_inner" in p.read_text() or "utils.array_inner(" in p.read_text()}
    assert users == {"linalg/reductions.py"}


@pytest.mark.multigpu
def test_inner_product_on_every_gpu_while_another_is_current():
    devices = wp.get_cuda_devices()
    for current in devices:
        for dev in devices:
            a, b, wa, wb = _arrays(dev)
            with wp.ScopedDevice(current):
                val = inner_product(wa, wb)
            assert val == pytest.approx(float((a * b).sum()), rel=1e-12), (str(current), str(dev))
