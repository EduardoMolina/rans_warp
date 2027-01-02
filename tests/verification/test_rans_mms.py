"""Tests of the RANS (SA-neg) manufactured solution and the order of accuracy (milestone M6)."""

import numpy as np
import pytest

from rans_warp.physics.sa_neg import SAModel
from rans_warp.physics.viscous import ViscousGas
from rans_warp.verification.euler_mms import euler_flux_numpy
from rans_warp.verification.rans_mms import RANSManufacturedSolution, rans_convergence_study

KINDS = ["tet", "hex", "prism", "pyramid", "mixed"]
POSITIVE = RANSManufacturedSolution(gas=ViscousGas(reynolds=100.0))
SIGN_CHANGE = RANSManufacturedSolution(gas=ViscousGas(reynolds=100.0), nut_mean=0.5, nut_amplitude=2.0,
                                       nut_frequency=2.0)  # about 35 % of the box has nut < 0
RC_QCR = RANSManufacturedSolution(gas=ViscousGas(reynolds=100.0), turbulence=SAModel(rc=True, qcr2000=True))


@pytest.mark.parametrize("ms", [POSITIVE, SIGN_CHANGE, RC_QCR], ids=["positive", "sign-change", "rc-qcr2000"])
def test_mms_gradient_and_source(ms):
    x = np.random.default_rng(1).random((25, 3))
    h = 1e-30
    cs = np.stack([ms.state(x + 1j * h * e).imag / h for e in np.eye(3)], axis=1)
    np.testing.assert_allclose(ms.state_gradient(x), cs, rtol=1e-13, atol=1e-15)
    d = 1e-5
    fd = np.zeros((len(x), 6))
    for j, e in enumerate(np.eye(3)):
        for s in (1, -1):
            xs = x + s * d * e
            fd += s * (euler_flux_numpy(ms.state(xs), e) - ms.viscous_flux(xs)[:, j, :]) / (2 * d)
    fd[:, 5] -= ms.sa_source(x)
    np.testing.assert_allclose(ms.source(x), fd, atol=1e-7 * np.abs(fd).max())
    assert np.all(ms.wall_distance(x) > 0)


def test_sign_change_field():
    x = np.random.default_rng(2).random((2000, 3))
    nut = SIGN_CHANGE.primitive(x)[3]
    assert 0.2 < np.mean(nut < 0) < 0.6


@pytest.mark.parametrize("kind", ["tet", "hex"])
@pytest.mark.parametrize("ms", [POSITIVE, SIGN_CHANGE], ids=["positive", "sign-change"])
def test_rans_second_order(kind, ms, cpu_device):
    r = rans_convergence_study(kind, (4, 8), ms, device=cpu_device)
    assert r.orders[0] > 1.9, (r.errors, r.orders)


@pytest.mark.slow
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("ms", [POSITIVE, SIGN_CHANGE], ids=["positive", "sign-change"])
def test_rans_second_order_three_meshes(kind, ms, cpu_device):
    r = rans_convergence_study(kind, (4, 8, 16), ms, device=cpu_device)
    assert r.orders[-1] > 1.85, (r.errors, r.orders)


@pytest.mark.parametrize("kind", ["tet", "hex"])
@pytest.mark.parametrize("ms", [POSITIVE, SIGN_CHANGE], ids=["positive", "sign-change"])
def test_rans_second_order_primitive(kind, ms, cpu_device):
    r = rans_convergence_study(kind, (4, 8), ms, device=cpu_device, variables="primitive")
    assert r.orders[0] > 1.9, (r.errors, r.orders)


def test_mms_strain_gradient():
    """The exact dS_ij/dx_k of the RC term against central differences of the velocity gradient."""
    x = np.random.default_rng(3).random((20, 3))
    d = 1e-5
    for k, e in enumerate(np.eye(3)):
        Gp, Gm = RC_QCR.primitive_gradient(x + d * e)[1], RC_QCR.primitive_gradient(x - d * e)[1]
        fd = 0.5 * ((Gp - Gm) + np.swapaxes(Gp - Gm, -1, -2)) / (2 * d)
        np.testing.assert_allclose(RC_QCR.strain_gradient(x)[:, k], fd, atol=1e-8)


@pytest.mark.parametrize("kind", ["tet", "hex"])
@pytest.mark.parametrize("model", [SAModel(rc=True), SAModel(qcr2000=True), SAModel(rc=True, qcr2000=True)],
                         ids=["rc", "qcr2000", "rc-qcr2000"])
def test_rans_corrections_second_order(kind, model, cpu_device):
    """SA-neg-RC (recovered DS/Dt) and SA-neg-QCR2000 keep second order."""
    ms = RANSManufacturedSolution(gas=ViscousGas(reynolds=100.0), turbulence=model)
    r = rans_convergence_study(kind, (4, 8), ms, device=cpu_device)
    assert r.orders[0] > 1.9, (r.errors, r.orders)


@pytest.mark.parametrize("ns, kind", [((4, 8), "tet"), ((4, 8), "hex"), pytest.param((4, 8, 16), "mixed", marks=pytest.mark.slow)])
def test_rans_second_order_in_r134a(ns, kind, cpu_device):
    gas = ViscousGas(reynolds=100.0, prandtl=0.683, sutherland_temperature=243.37)
    ms = RANSManufacturedSolution(gas=gas, nut_mean=0.5, nut_amplitude=2.0, nut_frequency=2.0, gamma=1.113)
    r = rans_convergence_study(kind, ns, ms, device=cpu_device, variables="primitive")
    assert r.orders[-1] > (1.9 if len(ns) == 2 else 1.85), (r.errors, r.orders)
