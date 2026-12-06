"""Validation of the laminar Navier-Stokes solver: Blasius flat plate (slow)."""

import numpy as np
import pytest

from rans_warp.verification.blasius import blasius_cf, blasius_profile, flat_plate_case


@pytest.mark.slow
def test_blasius_flat_plate(cpu_device):
    """Skin friction within 3 % of Blasius along the plate, velocity profile within 1.5 % of U_inf."""
    r = flat_plate_case("hex", (16, 32, 32), reynolds=1.0e4, mach=0.2, device=cpu_device)
    assert r.converged
    sel = (r.x > 0.025) & (r.x < 0.95)  # first stations sit in the leading-edge singularity
    ratio = r.cf[sel] / blasius_cf(r.re_x[sel])
    assert np.all(np.abs(ratio - 1.0) < 0.03), ratio
    assert np.abs(r.u - blasius_profile(r.eta)).max() < 0.015


@pytest.mark.slow
def test_flat_plate_outflow_conditions(cpu_device):
    """Characteristic far-field outflow distorts the boundary layer (documented), pressure outlets do not."""
    kw = dict(kind="hex", n=(6, 12, 16), reynolds=1.0e4, mach=0.2, device=cpu_device)
    good = flat_plate_case(**kw)
    bad = flat_plate_case(outflow="farfield", top="farfield", **kw)
    sel = (good.x > 0.3) & (good.x < 0.9)
    dev_good = np.abs(good.cf[sel] / blasius_cf(good.re_x[sel]) - 1).max()
    dev_bad = np.abs(bad.cf[sel] / blasius_cf(bad.re_x[sel]) - 1).max()
    assert dev_bad > 2 * dev_good
