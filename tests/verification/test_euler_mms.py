"""Tests of the Euler manufactured solution and the order of accuracy of the Euler discretization."""

import numpy as np
import pytest

from rans_warp.physics.gas import conservative_to_primitive
from rans_warp.verification.euler_mms import EulerManufacturedSolution, euler_convergence_study, euler_flux_numpy, euler_mms

KINDS = ["tet", "hex", "prism", "pyramid", "mixed"]


def test_mms_state_and_source():
    ms = euler_mms()
    x = np.random.default_rng(0).random((30, 3))
    rho, vel, p, nut = conservative_to_primitive(ms.state(x))
    r2, v2, p2, n2 = ms.primitive(x)
    np.testing.assert_allclose(rho, r2)
    np.testing.assert_allclose(vel, v2)
    np.testing.assert_allclose(p, p2)
    np.testing.assert_allclose(nut, n2)
    assert np.all(np.linalg.norm(vel, axis=1) / np.sqrt(1.4 * p / rho) < 0.9)  # subsonic everywhere
    # source = divergence of the flux, against central differences
    h = 1e-5
    fd = sum((euler_flux_numpy(ms.state(x + h * e), e) - euler_flux_numpy(ms.state(x - h * e), e)) / (2 * h)
             for e in np.eye(3))
    np.testing.assert_allclose(ms.source(x), fd, atol=1e-8)


@pytest.mark.parametrize("kind", KINDS)
def test_euler_second_order(kind, cpu_device):
    r = euler_convergence_study(kind, (4, 8), device=cpu_device)
    assert r.orders[0] > 1.9
    assert r.n == [4, 8] and r.h[1] < r.h[0] and all(k > 0 for k in r.iterations)


@pytest.mark.slow
@pytest.mark.parametrize("shock_capturing", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_euler_second_order_three_meshes(kind, shock_capturing, cpu_device):
    r = euler_convergence_study(kind, (4, 8, 16), shock_capturing, device=cpu_device)
    assert r.orders[-1] > 1.85


def test_euler_study_reports_divergence(cpu_device):
    from rans_warp.solver.ptc import PTCSettings

    with pytest.raises(RuntimeError, match="did not converge"):
        euler_convergence_study("hex", (2,), settings=PTCSettings(max_iterations=1), device=cpu_device)


@pytest.mark.parametrize("kind", ["tet", "hex", "mixed"])
def test_euler_second_order_primitive(kind, cpu_device):
    r = euler_convergence_study(kind, (4, 8), device=cpu_device, variables="primitive")
    assert r.orders[0] > 1.9, (r.errors, r.orders)


@pytest.mark.parametrize("variables", ["conservative", "primitive"])
def test_euler_second_order_in_r134a(variables, cpu_device):
    """Kernels, far field and source with the ratio of specific heats of this gas."""
    r = euler_convergence_study("mixed", (4, 8), device=cpu_device, variables=variables, ms=EulerManufacturedSolution(gamma=1.113))
    assert r.orders[0] > 1.9, (r.errors, r.orders)
