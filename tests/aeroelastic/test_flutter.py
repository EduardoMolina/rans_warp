"""p-k flutter solutions against exact ones (milestone M16)."""

import numpy as np
import pytest

from rans_warp.aeroelastic.flutter import FrequencyInterpolation, flutter_sweep
from rans_warp.aeroelastic.structure import StructuralModel, parse_structure


def _section(mu=40.0, a=-0.2, x_alpha=0.2, r2=0.25, ratio=0.4, rho=1.0, damping=0.0):
    """Typical section in plunge (down) and pitch: chord 2, unit torsional frequency, per unit span."""
    m = mu * np.pi * rho
    M = m * np.array([[1.0, x_alpha], [x_alpha, r2]])
    K = m * np.diag([ratio**2, r2])
    return StructuralModel(("plunge", "pitch"), (np.zeros((0, 3)),) * 2, M, damping * M, K), a


def _strip_forces(k, a):
    """Theodorsen's forces per unit dynamic pressure on (plunge down, pitch) with R. T. Jones' lag function; semichord 1.

    ``k`` may be complex: ``i k`` is then the factor of the time derivatives.
    """
    s = 1j * k
    C = 0.5 + 0.0075 / (s + 0.0455) + 0.10055 / (s + 0.3)
    w = np.array([s, 1.0 + s * (0.5 - a)])  # downwash at the three-quarter chord over V
    lift = 2.0 * np.pi * (np.array([s * s, s - a * s * s]) + 2.0 * C * w)
    moment = 2.0 * np.pi * (np.array([a * s * s, -s * (0.5 - a) - (0.125 + a * a) * s * s]) + 2.0 * (a + 0.5) * C * w)
    return np.array([-lift, moment])


def _exact_flutter(structure, a, rho):
    """Flutter from the V-g method, which needs no root following: scan of k, bisection on g."""
    def solve(k):
        B = structure.mass + rho / (2.0 * k * k) * _strip_forces(k, a)
        lam = np.linalg.eigvals(np.linalg.solve(structure.stiffness, B))
        return lam[np.argsort(-lam.real)]

    ks = np.geomspace(0.6, 0.02, 1500)
    found = []
    for k0, k1 in zip(ks[:-1], ks[1:]):
        for j in range(2):
            g0, g1 = solve(k0)[j].imag, solve(k1)[j].imag
            if g0 * g1 < 0.0 and solve(k0)[j].real > 0.0:
                lo, hi = k0, k1
                for _ in range(80):
                    mid = 0.5 * (lo + hi)
                    lo, hi = (mid, hi) if solve(mid)[j].imag * g0 > 0.0 else (lo, mid)
                omega = 1.0 / np.sqrt(solve(lo)[j].real)
                found.append((omega / lo, omega, lo))
    return min(found)


@pytest.mark.parametrize("ratio", [0.2, 0.4, 0.7])
def test_typical_section(ratio):
    """Flutter speed and frequency with Theodorsen aerodynamics."""
    rho = 1.3
    structure, a = _section(rho=rho, ratio=ratio)
    V, omega, kf = _exact_flutter(structure, a, rho)
    k = np.linspace(0.0, 1.5, 151)
    q = 0.5 * rho * np.linspace(0.05, 1.5, 30) ** 2 * V**2
    for fixed in ({"density": rho}, {"velocity": V}):
        r = flutter_sweep(structure, k, np.array([_strip_forces(x, a) for x in k]), 2.0, q, **fixed)
        point = r.flutter[0]
        assert point.velocity == pytest.approx(V, rel=2e-5) and point.density == pytest.approx(rho, rel=4e-5)
        assert point.omega == pytest.approx(omega, rel=2e-5) and point.reduced_frequency == pytest.approx(kf, rel=3e-5)
        # the point satisfies the equations with the exact forces
        A = structure.stiffness - point.omega**2 * structure.mass - point.dynamic_pressure * _strip_forces(point.reduced_frequency, a)
        assert np.linalg.norm(A @ point.shape) < 1e-4 * np.linalg.norm(structure.stiffness @ point.shape)
        before = r.dynamic_pressure < point.dynamic_pressure
        assert np.all(r.damping[before] < 0.0) and np.any(r.damping[~before][0] > 0.0)
        assert not [w for w in r.warnings if "flutter point" in w or "coincide" in w], r.warnings


def test_constant_forces():
    """Forces without dependence on the frequency: every root is one of a polynomial eigenvalue problem, damped or not."""
    rng = np.random.default_rng(3)
    n = 4
    S = rng.normal(size=(n, n))
    M = np.eye(n) + 0.1 * S @ S.T
    K = np.diag([1.0, 2.0, 5.0, 9.0])
    C = 0.02 * np.eye(n)
    A0 = rng.normal(size=(n, n))
    model = StructuralModel(tuple("abcd"), (np.zeros((0, 3)),) * n, M, C, K)
    q = np.linspace(0.02, 0.6, 12)
    r = flutter_sweep(model, [0.0, 100.0], np.array([A0, A0]), 1.0, q, density=1.0)
    assert not r.warnings, r.warnings
    top = lambda x: np.block([[np.zeros((n, n)), np.eye(n)],  # noqa: E731
                              [-np.linalg.solve(M, K - x * A0), -np.linalg.solve(M, C)]])
    for x, p in zip(q, r.roots):
        exact = np.linalg.eigvals(top(x))
        exact = exact[exact.imag > 1e-9]
        got = p[p.imag > 1e-9]
        np.testing.assert_allclose(np.sort_complex(got), np.sort_complex(exact), rtol=1e-9)
    for c in r.flutter:
        assert np.abs(np.linalg.eigvals(top(c.dynamic_pressure)) - 1j * c.omega).min() < 1e-9


def test_divergence_and_stable_sweep():
    """A torsional spring: divergence where the moment slope exceeds the stiffness, no flutter."""
    model = parse_structure({"modes": [{"name": "pitch", "rotation": [0, 1, 0], "mass": 2.0, "frequency": 1.0 / np.pi, "damping": 0.1}]})
    assert model.stiffness[0, 0] == pytest.approx(8.0) and model.damping[0, 0] == pytest.approx(0.8)
    k = np.array([0.0, 0.5])
    Q = np.array([[[4.0]], [[4.0 - 1.0j]]])
    r = flutter_sweep(model, k, Q, 1.0, np.linspace(0.1, 3.0, 20), density=1.0)
    assert not r.flutter and len(r.divergence) == 1
    assert r.divergence[0].dynamic_pressure == pytest.approx(2.0, rel=1e-12) and r.divergence[0].omega == 0.0
    assert np.isnan(r.damping[-1, 0])  # no oscillation beyond


def test_unstable_from_the_start_and_warnings():
    model = parse_structure({"modes": [{"name": "h", "translation": [0, 0, 1], "frequency": 1.0}]})
    Q = np.array([[[0.0]], [[0.0 + 1.0j]]])
    r = flutter_sweep(model, [0.0, 0.01], Q, 1.0, [0.1, 0.2], velocity=1.0)
    assert r.flutter[0].dynamic_pressure < 1e-6 and any("the flutter point of" in w for w in r.warnings)


def test_interpolation():
    """Exact for cubics with the right symmetry, conjugate for negative frequencies, any order of the samples."""
    f = lambda k: np.array([[1.0 + 2.0 * k**2 + 1j * (3.0 * k)]])  # noqa: E731
    for k in ([0.0, 0.1, 0.3, 0.4], [0.3, 0.1, 0.2]):
        I = FrequencyInterpolation(k, np.array([f(x) for x in k]))
        for x in k:
            assert I(x)[0, 0] == pytest.approx(f(x)[0, 0], rel=1e-14)
        assert I(-0.17)[0, 0] == pytest.approx(np.conj(I(0.17))[0, 0], rel=1e-14)
        assert I(0.17)[0, 0] == pytest.approx(f(0.17)[0, 0], rel=1e-10)
        assert np.array_equal(I(9.0), I(max(k)))
    # fourth-order convergence for a smooth function
    g = lambda k: np.array([[1.0 / (1.0 + 2.0j * k)]])  # noqa: E731
    err = []
    for n in (6, 11, 21):
        k = np.linspace(0.0, 1.0, n)
        I = FrequencyInterpolation(k, np.array([g(x) for x in k]))
        err.append(max(abs(I(x) - g(x))[0, 0] for x in np.linspace(0.0, 0.7, 101)))
    assert err[0] / err[1] > 8.0 and err[1] / err[2] > 8.0 and err[2] < 1e-5


@pytest.mark.parametrize("kwargs, text", [
    ({}, "either"), ({"density": 1.0, "velocity": 1.0}, "either"), ({"density": -1.0}, "either"),
    ({"density": 1.0, "dynamic_pressures": [0.0, 1.0]}, "ascending"), ({"density": 1.0, "k": [0.0, 0.0]}, "different"),
    ({"density": 1.0, "Q": np.zeros((2, 3, 3))}, "1 modes")])
def test_input_checks(kwargs, text):
    model = parse_structure({"modes": [{"translation": [0, 0, 1], "frequency": 1.0}]})
    args = {"k": [0.0, 1.0], "Q": np.zeros((2, 1, 1)), "dynamic_pressures": [1.0]} | kwargs
    with pytest.raises(ValueError, match=text):
        flutter_sweep(model, args.pop("k"), args.pop("Q"), 1.0, args.pop("dynamic_pressures"), **args)
