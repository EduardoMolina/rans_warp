"""Tests of the MMS tools and the scalar order-of-accuracy study."""

import numpy as np
import pytest

from rans_warp.discretization.scalar_supg import AdvectionDiffusion
from rans_warp.verification.mms import (
    advection_diffusion_source, discrete_l2_error, observed_orders, scalar_convergence_study, smooth_solution,
)

KINDS = ["tet", "hex", "prism", "pyramid", "mixed"]


def test_smooth_solution_derivatives():
    ms = smooth_solution()
    x = np.random.default_rng(0).random((20, 3))
    eps = 1e-5
    fd = np.stack([(ms.u(x + eps * e) - ms.u(x - eps * e)) / (2 * eps) for e in np.eye(3)], axis=1)
    np.testing.assert_allclose(ms.grad(x), fd, atol=1e-8)
    lap = sum((ms.grad(x + eps * e)[:, k] - ms.grad(x - eps * e)[:, k]) / (2 * eps) for k, e in enumerate(np.eye(3)))
    np.testing.assert_allclose(ms.laplacian(x), lap, atol=1e-7)


def test_source_definition():
    ms = smooth_solution()
    x = np.random.default_rng(1).random((5, 3))
    f = advection_diffusion_source(ms, (1.0, 2.0, 3.0), 0.5)(x)
    np.testing.assert_allclose(f, ms.grad(x) @ [1.0, 2.0, 3.0] - 0.5 * ms.laplacian(x))


def test_error_norm_and_orders():
    assert discrete_l2_error(np.ones(3), np.zeros(3), np.array([1.0, 2.0, 1.0])) == pytest.approx(1.0)
    assert discrete_l2_error(np.array([2.0, 0.0]), np.zeros(2), np.array([1.0, 3.0])) == pytest.approx(1.0)
    np.testing.assert_allclose(observed_orders([0.4, 0.2, 0.1], [16.0, 4.0, 1.0]), [2.0, 2.0])


@pytest.mark.parametrize("kind", KINDS)
def test_second_order_advection_dominated(kind, cpu_device):
    r = scalar_convergence_study(kind, (4, 8), perturb=0.15, device=cpu_device)
    assert len(r.errors) == 2 and r.n == [4, 8]
    assert r.orders[0] > 1.9


@pytest.mark.slow
@pytest.mark.parametrize("diffusivity", [1e-3, 1.0])
@pytest.mark.parametrize("kind", KINDS)
def test_second_order_three_meshes(kind, diffusivity, cpu_device):
    problem = AdvectionDiffusion(velocity=(1.0, 0.6, 0.3), diffusivity=diffusivity)
    r = scalar_convergence_study(kind, (4, 8, 16), problem=problem, perturb=0.15, device=cpu_device)
    assert r.orders[-1] > 1.85
