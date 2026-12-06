"""Validation of the SA-neg RANS solver: TMR turbulent flat plate (slow, about 30 min on CPU)."""

import numpy as np
import pytest

from rans_warp.verification.turbulent_plate import TMR_SA_CF_097, cf_correlation, turbulent_plate_case


@pytest.mark.slow
def test_turbulent_flat_plate(cpu_device):
    """Cf(x = 0.97) within 3 % of the TMR SA value; Cf near the correlation; y+ below 1."""
    r = turbulent_plate_case(device=cpu_device)
    assert r.solution.residual < 1e-5 * r.solution.initial_residual
    assert abs(r.cf_097 / TMR_SA_CF_097 - 1.0) < 0.03, r.cf_097
    assert r.y_plus < 1.0
    sel = (r.x > 0.3) & (r.x < 1.9)  # past transition from the free-stream nut, before the outflow
    ratio = r.cf[sel] / cf_correlation(5.0e6 * r.x[sel])
    assert np.all(np.abs(ratio - 1.0) < 0.12), ratio
