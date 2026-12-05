"""Tests for :mod:`rans_warp.types`: the custom length-6 types work in kernels."""

import numpy as np
import warp as wp

from rans_warp.types import NVAR, NVAR_FLOW, Var, mat66d, vec5d, vec6d


def test_variable_layout():
    assert NVAR == 6 and NVAR_FLOW == 5
    assert [v.value for v in Var] == list(range(NVAR))
    assert Var.RHONT == NVAR - 1


def test_type_shapes():
    assert vec5d._length_ == 5 and vec6d._length_ == 6
    assert mat66d._shape_ == (6, 6)
    assert vec6d._wp_scalar_type_ == wp.float64
    assert mat66d._wp_scalar_type_ == wp.float64


@wp.kernel
def _block_matvec(A: wp.array(dtype=mat66d), x: wp.array(dtype=vec6d), y: wp.array(dtype=vec6d)):
    i = wp.tid()
    y[i] = A[i] * x[i] + wp.transpose(A[i]) * x[i]


def test_mat66_vec6_in_kernel(device):
    rng = np.random.default_rng(0)
    n = 7
    A = rng.standard_normal((n, 6, 6))
    x = rng.standard_normal((n, 6))
    wa = wp.array(A, dtype=mat66d, device=device)
    wx = wp.array(x, dtype=vec6d, device=device)
    wy = wp.zeros(n, dtype=vec6d, device=device)
    wp.launch(_block_matvec, dim=n, inputs=[wa, wx, wy], device=device)
    expected = np.einsum("nij,nj->ni", A + A.transpose(0, 2, 1), x)
    np.testing.assert_allclose(wy.numpy(), expected, rtol=1e-14, atol=1e-14)
