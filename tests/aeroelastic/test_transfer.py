"""Transfer between structure and wall, and the structure file (milestone M16)."""

import json

import numpy as np
import pytest

from rans_warp.aeroelastic.structure import RigidMotion, load_structure, parse_structure
from rans_warp.aeroelastic.transfer import Transfer


def _points(method, rng, tilted=False):
    """Structural points over a swept wing or in a box, and wall nodes around them."""
    y = np.repeat(np.linspace(0.0, 3.0, 6), 5)
    x = np.tile(np.linspace(0.0, 1.0, 5), 6) + 0.5 * y
    z = np.zeros(30) if method == "plate" else 0.1 * np.tile([1.0, -1.0, 1.0, -1.0, 0.3], 6)
    s = np.stack([x, y, z], axis=1)
    w = np.stack([rng.uniform(0, 1, 200), rng.uniform(0, 3, 200), rng.uniform(-0.1, 0.1, 200)], axis=1)
    w[:, 0] += 0.5 * w[:, 1]
    if tilted:
        c, d = np.cos(0.4), np.sin(0.4)
        R = np.array([[1.0, 0.0, 0.0], [0.0, c, -d], [0.0, d, c]]) @ np.array([[c, 0.0, d], [0.0, 1.0, 0.0], [-d, 0.0, c]])
        s, w = s @ R.T + 2.0, w @ R.T + 2.0
    return s, w


@pytest.mark.parametrize("method, tilted", [("plate", False), ("plate", True), ("volume", True)])
def test_conservation(method, tilted):
    rng = np.random.default_rng(1)
    s, w = _points(method, rng, tilted)
    T = Transfer(s, w, method)
    # rigid motions are exact, off the plane of the structure too
    for _ in range(3):
        rigid = RigidMotion(*(tuple(v) for v in rng.normal(size=(3, 3))))
        np.testing.assert_allclose(T.displacement(rigid(s)), rigid(w), atol=1e-7 if method == "volume" else 1e-11)
    u, f = rng.normal(size=s.shape), rng.normal(size=w.shape)
    fs = T.forces(f)
    assert np.sum(fs * u) == pytest.approx(np.sum(f * T.displacement(u)), rel=1e-11)
    np.testing.assert_allclose(fs.sum(axis=0), f.sum(axis=0), atol=1e-7)
    np.testing.assert_allclose(np.cross(s, fs).sum(axis=0), np.cross(w, f).sum(axis=0), atol=1e-6)
    # nodes at structural points move with them
    np.testing.assert_allclose(Transfer(s, s, method).displacement(u), u, atol=1e-7)


def test_plate_bending():
    """A bent plate: the wall follows the surface and its rotation, with an error that falls with the point distance."""
    err = []
    for n in (6, 11, 21):
        x, y = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 2, n))
        s = np.stack([x.ravel(), y.ravel(), np.full(n * n, 0.3)], axis=1)
        f = lambda p: 0.1 * p[:, 1] ** 2 * (1.0 + p[:, 0])  # noqa: E731
        rng = np.random.default_rng(0)
        w = np.stack([rng.uniform(0.1, 0.9, 50), rng.uniform(0.2, 1.8, 50), rng.uniform(0.25, 0.35, 50)], axis=1)
        h = w[:, 2] - 0.3
        exact = np.stack([-h * 0.1 * w[:, 1] ** 2, -h * 0.2 * w[:, 1] * (1.0 + w[:, 0]), f(w)], axis=1)
        got = Transfer(s, w).displacement(np.stack([0 * x.ravel(), 0 * x.ravel(), f(s)], axis=1))
        err.append(np.abs(got - exact).max())
    print(err)
    assert err[2] < 2e-4 and err[0] / err[2] > 5.0


def test_transfer_errors():
    rng = np.random.default_rng(1)
    flat, w = _points("plate", rng)
    solid, _ = _points("volume", rng)
    for points, method, text in ((solid, "plate", "one plane"), (flat, "volume", "not on one plane"), (flat, "beam", "unknown"),
                                 (flat[:2], "plate", "at least three"), (np.outer(np.arange(4.0), [1, 2, 3]), "plate", "one line"),
                                 (np.concatenate([flat, flat[:1]]), "plate", "coincide")):
        with pytest.raises(ValueError, match=text):
            Transfer(points, w, method)


def test_structure_file(tmp_path):
    data = {"points": [[0, 0, 0], [1, 0, 0], [0, 1, 0]], "modes": [
        {"name": "bend", "shape": [0, 1, 2], "frequency": 2.0, "damping": 0.01},
        {"name": "full", "shape": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "mass": 4.0, "frequency": 1.0},
        {"translation": [0, 0, 1], "rotation": [0, 1, 0], "center": [0.5, 0, 0], "frequency": 3.0}]}
    path = tmp_path / "s.json"
    path.write_text(json.dumps(data))
    s = load_structure(path)
    assert s.names == ("bend", "full", "mode3") and s.n_modes == 3
    np.testing.assert_allclose(s.natural_frequencies() / (2.0 * np.pi), [1.0, 2.0, 3.0])
    np.testing.assert_allclose(s.shapes[0], [[0, 0, 0], [0, 0, 1], [0, 0, 2]])
    np.testing.assert_allclose(s.shapes[2](np.array([[1.5, 0.0, 2.0]])), [[2.0, 0.0, 0.0]])
    assert s.damping[0, 0] == pytest.approx(0.02 * 4.0 * np.pi)
    M, K = [[2.0, 0.5], [0.5, 1.0]], [[3.0, 0.0], [0.0, 4.0]]
    s = parse_structure({"modes": [{"translation": [0, 0, 1]}, {"rotation": [0, 1, 0]}], "mass_matrix": M, "stiffness_matrix": K})
    np.testing.assert_allclose(np.sort(s.natural_frequencies() ** 2), np.sort(np.linalg.eigvals(np.linalg.solve(M, K))))


@pytest.mark.parametrize("change, text", [
    ({"extra": 1}, "unknown key"), ({"modes": []}, "at least one mode"), ({"modes": [{"rotation": [0, 1, 0]}]}, "needs a frequency"),
    ({"modes": [{"frequency": 1.0}]}, "either a shape or a rigid motion"),
    ({"modes": [{"shape": [1.0], "frequency": 1.0}]}, "does not match"),
    ({"modes": [{"rotation": [0, 1], "frequency": 1.0}]}, "three components"), ({"modes": [{"turn": 1}]}, "unknown key"),
    ({"mass_matrix": [[-1.0]]}, "positive definite"), ({"stiffness_matrix": [[-1.0]]}, "negative eigenvalues"),
    ({"mass_matrix": [[1.0, 0.0]]}, "rows and columns")])
def test_structure_errors(change, text, tmp_path):
    data = {"modes": [{"translation": [0, 0, 1], "frequency": 1.0}]} | change
    path = tmp_path / "s.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=text):
        load_structure(path)
