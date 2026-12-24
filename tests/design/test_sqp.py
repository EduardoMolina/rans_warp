"""Trust-region SQP on standard problems with known solutions (Hock and Schittkowski 1981)."""

import numpy as np
import pytest

from rans_warp.design.sqp import EvaluationError, SQPSettings, minimize_sqp, solve_qp

INF = np.inf
TIGHT = {"optimality_tol": 1e-6, "objective_tol": 1e-12, "constraint_tol": 1e-8, "max_iterations": 100}


def hs71(x):
    f = x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2]
    g = [x[3] * (2 * x[0] + x[1] + x[2]), x[0] * x[3], x[0] * x[3] + 1, x[0] * (x[0] + x[1] + x[2])]
    return f, g, [np.prod(x), x @ x], [np.prod(x) / x, 2 * x]


def rosenbrock(x):
    r = x[1] - x[0] ** 2
    return 100 * r**2 + (1 - x[0]) ** 2, [-400 * x[0] * r - 2 * (1 - x[0]), 200 * r], [], np.zeros((0, 2))


def hs35(x):
    f = 9 - 8 * x[0] - 6 * x[1] - 4 * x[2] + 2 * x[0] ** 2 + 2 * x[1] ** 2 + x[2] ** 2 + 2 * x[0] * x[1] + 2 * x[0] * x[2]
    g = [-8 + 4 * x[0] + 2 * x[1] + 2 * x[2], -6 + 4 * x[1] + 2 * x[0], -4 + 2 * x[2] + 2 * x[0]]
    return f, g, [x[0] + x[1] + 2 * x[2]], [[1, 1, 2]]


def circle(x):
    """Powell's example of the Maratos effect: unit steps are rejected without a second-order correction."""
    return 2 * (x @ x - 1) - x[0], 4 * x - [1, 0], [x @ x], [2 * x]


CASES = {
    "hs71": (hs71, [1, 5, 5, 1], [[1, 5]] * 4, [[25, INF], [40, 40]], 17.0140173, 25),
    "rosenbrock": (rosenbrock, [-1.2, 1], [[-2, 2]] * 2, [], 0.0, 60),
    "hs35": (hs35, [0.5] * 3, [[0, 10]] * 3, [[-INF, 3]], 1 / 9, 20),
    "circle": (circle, [np.cos(1), np.sin(1)], [[-2, 2]] * 2, [[1, 1]], -1.0, 25),
}


def _run(name, fail=None, **settings):
    fun, x0, b, cb, ref, most = CASES[name]
    points = {"values": [], "gradients": []}

    def values(x):
        points["values"].append(x.copy())
        if fail is not None and fail(x):
            raise EvaluationError("no flow")
        return fun(x)[0], np.array(fun(x)[2])

    def gradients(x):
        assert np.array_equal(points["values"][-1], x)  # at the point evaluated last
        points["gradients"].append(x.copy())
        return np.array(fun(x)[1], float), np.array(fun(x)[3], float).reshape(-1, len(x))

    r = minimize_sqp(values, gradients, x0, b, np.reshape(cb, (-1, 2)), SQPSettings(**{**TIGHT, **settings}))
    return r, points, ref, most


@pytest.mark.parametrize("name", CASES)
def test_reference_problems(name):
    r, points, ref, most = _run(name)
    assert r.converged, r.message
    assert r.objective == pytest.approx(ref, abs=1e-6 * max(1, abs(ref)))
    assert len(points["values"]) <= most
    assert len(points["gradients"]) == sum(i.accepted for i in r.history)
    # stationary Lagrangian in the variables away from their bounds
    fun, _, b, _, _, _ = CASES[name]
    _, g, _, A = fun(r.s)
    grad = np.array(g, float) - r.multipliers @ np.array(A, float).reshape(-1, len(r.s))
    inside = (r.s > np.array(b)[:, 0] + 1e-6) & (r.s < np.array(b)[:, 1] - 1e-6)
    assert np.abs(grad[inside]).max(initial=0.0) < 1e-2


def test_failed_evaluations_shorten_the_step():
    """A region without a solution between the start and the optimum's surroundings is avoided."""
    r, points, ref, _ = _run("hs35", fail=lambda x: x[1] > 0.9, radius=1.0)
    failed = [i for i in r.history if i.message]
    assert failed and not any(i.accepted for i in failed)
    assert r.converged and r.objective == pytest.approx(ref, abs=1e-6)
    # a region that cannot be avoided: the last good point is returned
    r, _, _, _ = _run("hs35", fail=lambda x: x[1] > 0.6)
    assert not r.converged and "trust region" in r.message and r.s[1] <= 0.6


def test_infeasible_problem_and_limits():
    """Constraints that cannot be met: the smallest violation, not converged."""
    r = minimize_sqp(lambda x: (x @ x, np.array([x.sum()])), lambda x: (2 * x, np.ones((1, 2))), np.zeros(2),
                     [[-1, 1]] * 2, np.array([[5.0, INF]]), SQPSettings(max_iterations=20))
    assert not r.converged and r.s == pytest.approx([1.0, 1.0])
    assert len(_run("rosenbrock", max_iterations=3)[0].history) == 4
    r = _run("hs71", max_iterations=0)[0]
    assert len(r.history) == 1 and not r.converged


def test_quadratic_problems():
    """KKT conditions of random problems with equalities, inequalities and bounds."""
    rng = np.random.default_rng(0)
    solved = 0
    for _ in range(100):
        n = int(rng.integers(3, 25))
        M = rng.normal(size=(n, n))
        B, g = M @ M.T + 0.01 * np.eye(n), rng.normal(size=n)
        C = rng.normal(size=(int(rng.integers(1, 6)), n))
        p0 = rng.uniform(-0.5, 0.5, n)
        h = C @ p0 - np.append(0.0, rng.uniform(0.0, 0.1, len(C) - 1))  # p0 is feasible, the first row an equality
        G = np.vstack([C, -C[:1], np.eye(n), -np.eye(n)])
        H = np.concatenate([h, -h[:1], -np.ones(2 * n)])
        p, lam = solve_qp(B, g, G, H)
        assert np.min(G @ p - H) > -1e-10 and np.min(lam) >= 0.0
        assert np.abs(B @ p + g - G.T @ lam).max() < 1e-9 * max(1.0, np.abs(lam).max())
        assert np.abs(lam * (G @ p - H)).max() < 1e-9 * max(1.0, np.abs(lam).max())
        solved += 1
    assert solved == 100
    with pytest.raises(ValueError, match="no solution"):
        solve_qp(np.eye(2), np.zeros(2), np.array([[1.0, 0.0], [-1.0, 0.0]]), np.array([1.0, 1.0]))


def test_ipopt_agrees():
    """The optional interior-point optimizer finds the same solution through the same interface."""
    pytest.importorskip("cyipopt")
    from rans_warp.design.ipopt import minimize_ipopt

    fun, x0, b, cb, ref, _ = CASES["hs71"]
    seen = []
    r = minimize_ipopt(lambda x: (fun(x)[0], np.array(fun(x)[2])), lambda x: (np.array(fun(x)[1]), np.array(fun(x)[3])),
                       np.array(x0, float), b, cb, SQPSettings(max_iterations=100, optimality_tol=1e-8, constraint_tol=1e-8),
                       seen.append)
    assert r.converged and r.objective == pytest.approx(ref, rel=1e-6)
    assert r.multipliers == pytest.approx(_run("hs71")[0].multipliers, rel=1e-3)
    assert seen and all(i.accepted for i in seen)
