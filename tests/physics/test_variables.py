"""Tests of the conservative / pressure-primitive change of variables (milestone M6)."""

import numpy as np
import pytest
import warp as wp

from rans_warp.discretization.euler import EulerSettings
from rans_warp.physics import variables as var
from rans_warp.physics.gas import GAMMA, primitive_to_conservative
from rans_warp.types import mat36d, mat66d, vec6d


def _prim_states(n=7, seed=0):
    rng = np.random.default_rng(seed)
    Q = np.empty((n, 6))
    Q[:, 0] = rng.uniform(0.3, 2.0, n)  # p
    Q[:, 1:4] = rng.uniform(-1.0, 1.0, (n, 3))
    Q[:, 4] = rng.uniform(0.4, 2.5, n)  # T
    Q[:, 5] = rng.uniform(-2.0, 5.0, n)  # nut (negative values are allowed by SA-neg)
    return Q


@wp.kernel
def _eval_kernel(Q: wp.array(dtype=vec6d), V: wp.array(dtype=vec6d), vs: int, U: wp.array(dtype=vec6d),
                 Qb: wp.array(dtype=vec6d), M: wp.array(dtype=mat66d), D: wp.array(dtype=mat66d)):
    i = wp.tid()
    U[i] = var.state_conservative(Q[i], vs)
    Qb[i] = var.prim_from_cons(var.cons_from_prim(Q[i]))
    M[i] = var.state_jacobian(Q[i], vs)
    D[i] = var.state_jacobian_dir(Q[i], V[i], vs)


def _evaluate(Q, V, vs):
    n = len(Q)
    dev = "cpu"
    args = [wp.array(Q, dtype=vec6d, device=dev), wp.array(V, dtype=vec6d, device=dev), vs]
    outs = [wp.empty(n, dtype=vec6d, device=dev), wp.empty(n, dtype=vec6d, device=dev),
            wp.empty(n, dtype=mat66d, device=dev), wp.empty(n, dtype=mat66d, device=dev)]
    wp.launch(_eval_kernel, dim=n, inputs=args, outputs=outs, device=dev)
    return [o.numpy() for o in outs]


def test_numpy_conversions_round_trip():
    Q = _prim_states()
    U = var.conservative_from_primitive(Q)
    rho = GAMMA * Q[:, 0] / Q[:, 4]
    np.testing.assert_allclose(U, primitive_to_conservative(rho, Q[:, 1:4], Q[:, 0], Q[:, 5]), rtol=1e-14)
    np.testing.assert_allclose(var.primitive_from_conservative(U), Q, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(var.to_conservative(Q, "primitive"), U)
    np.testing.assert_allclose(var.from_conservative(U, "conservative"), U)
    # the free stream: p = 1/gamma, T = 1, rho = 1
    np.testing.assert_allclose(var.conservative_from_primitive(np.array([1 / GAMMA, 0.5, 0, 0, 1, 3]))[0], 1.0)


def test_warp_functions_match_numpy_and_finite_differences(cpu_device):
    Q = _prim_states()
    V = _prim_states(seed=1)
    U, Qb, M, D = _evaluate(Q, V, var.PRIMITIVE)
    np.testing.assert_allclose(U, var.conservative_from_primitive(Q), rtol=1e-14)
    np.testing.assert_allclose(Qb, Q, rtol=1e-13, atol=1e-14)
    h = 1e-6
    for c in range(6):  # columns of M = dU/dQ
        e = np.zeros(6)
        e[c] = h
        fd = (var.conservative_from_primitive(Q + e) - var.conservative_from_primitive(Q - e)) / (2 * h)
        np.testing.assert_allclose(M[:, :, c], fd, rtol=1e-8, atol=1e-9)
    # M'[v] = d/de M(Q + e v)
    Mp = _evaluate(Q + h * V, V, var.PRIMITIVE)[2]
    Mm = _evaluate(Q - h * V, V, var.PRIMITIVE)[2]
    np.testing.assert_allclose(D, (Mp - Mm) / (2 * h), rtol=1e-7, atol=1e-8)


@wp.kernel
def _tangent_kernel(X: wp.array(dtype=vec6d), v: wp.array(dtype=vec6d), w: wp.array(dtype=vec6d), GX: wp.array(dtype=mat36d),
                    vs: int, Mv: wp.array(dtype=vec6d), Dvw: wp.array(dtype=vec6d), G: wp.array(dtype=mat36d)):
    i = wp.tid()
    Mv[i] = var.state_tangent(X[i], v[i], vs)
    Dvw[i] = var.state_second(X[i], v[i], w[i], vs)
    G[i] = var.state_gradient(X[i], GX[i], vs)


@pytest.mark.parametrize("vs", [var.CONSERVATIVE, var.PRIMITIVE])
def test_products_with_the_jacobian_match_the_matrices(cpu_device, vs):
    Q, v, w = _prim_states(), _prim_states(seed=1), _prim_states(seed=2)
    GX = np.random.default_rng(3).normal(size=(len(Q), 3, 6))
    args = [wp.array(a, dtype=t, device=cpu_device) for a, t in ((Q, vec6d), (v, vec6d), (w, vec6d), (GX, mat36d))]
    out = [wp.empty(len(Q), dtype=t, device=cpu_device) for t in (vec6d, vec6d, mat36d)]
    wp.launch(_tangent_kernel, dim=len(Q), inputs=[*args, vs], outputs=out, device=cpu_device)
    M, D = _evaluate(Q, v, vs)[2:]
    np.testing.assert_allclose(out[0].numpy(), np.einsum("irc,ic->ir", M, v), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(out[1].numpy(), np.einsum("irc,ic->ir", D, w), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(out[2].numpy(), np.einsum("irc,ijc->ijr", M, GX), rtol=1e-13, atol=1e-13)


def test_conservative_set_is_the_identity(cpu_device):
    Q = var.conservative_from_primitive(_prim_states())
    U, _, M, D = _evaluate(Q, _prim_states(seed=1), var.CONSERVATIVE)
    np.testing.assert_array_equal(U, Q)
    np.testing.assert_array_equal(M, np.broadcast_to(np.eye(6), M.shape))
    np.testing.assert_array_equal(D, 0.0)


def test_variable_set_names():
    assert var.variable_set_id("conservative") == var.CONSERVATIVE
    assert var.variable_set_id("primitive") == var.PRIMITIVE
    with pytest.raises(ValueError, match="Unknown variable set"):
        var.variable_set_id("entropy")
    with pytest.raises(ValueError, match="Unknown variable set"):
        EulerSettings(variables="entropy")


@wp.kernel
def _prim_kernel(Q: wp.array(dtype=vec6d), v: wp.array(dtype=vec6d), w: wp.array(dtype=vec6d), first: wp.array(dtype=vec6d),
                 second: wp.array(dtype=vec6d), chain: wp.array(dtype=vec6d)):
    i = wp.tid()
    U = var.cons_from_prim(Q[i])
    Mv = var.state_tangent(Q[i], v[i], 1)
    first[i] = var.prim_tangent(U, Mv)
    second[i] = var.prim_second(U, Mv, var.state_tangent(Q[i], w[i], 1))
    chain[i] = var.prim_tangent(U, var.state_second(Q[i], v[i], w[i], 1))


def test_derivatives_of_the_primitive_variables(device):
    """Those of the inverse function: Q'[U'[v]] = v, and Q''[U'[v], U'[w]] + Q'[U''[v, w]] = 0."""
    Q, v, w = _prim_states(), _prim_states(seed=1), _prim_states(seed=2)
    out = [wp.empty(len(Q), dtype=vec6d, device=device) for _ in range(3)]
    wp.launch(_prim_kernel, dim=len(Q), inputs=[wp.array(a, dtype=vec6d, device=device) for a in (Q, v, w)], outputs=out,
              device=device)
    first, second, chain = (o.numpy() for o in out)
    np.testing.assert_allclose(first, v, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(second, -chain, rtol=1e-12, atol=1e-12)
    assert np.abs(second).max(axis=0).min() > 0.1  # every component is tested
