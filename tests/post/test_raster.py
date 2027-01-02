"""Views of a surface from above and below."""

import numpy as np
import pytest

from rans_warp.post.raster import plan_view, triangles


def test_triangles_of_mixed_faces():
    tris, face = triangles(np.array([3, 0, 1, 2, 4, 2, 3, 4, 5, 3, 5, 6, 7]))
    assert tris.tolist() == [[0, 1, 2], [2, 3, 4], [5, 6, 7], [2, 4, 5]]
    assert face.tolist() == [0, 1, 2, 1]
    with pytest.raises(ValueError):
        triangles(np.array([5, 0, 1, 2, 3, 4]))


def _sheet(n, z, x0=0.0, x1=2.0):
    """A triangulated sheet at height ``z(x, y)`` over ``[x0, x1] x [0, 1]``."""
    x, y = np.meshgrid(np.linspace(x0, x1, n), np.linspace(0.0, 1.0, n), indexing="ij")
    p = np.stack([x, y, np.full_like(x, z) if np.isscalar(z) else z(x, y)], axis=-1).reshape(-1, 3)
    k = np.arange((n - 1) * n).reshape(n - 1, n)[:, :-1].ravel()
    return p, np.concatenate([np.stack([k, k + n, k + n + 1], 1), np.stack([k, k + n + 1, k + 1], 1)])


@pytest.mark.parametrize("n, chunk", [(2, 4_000_000), (40, 500), (400, 4_000_000)])  # triangles larger and smaller than pixels
def test_linear_field_is_exact_and_without_holes(n, chunk):
    p, t = _sheet(n, 0.0)
    v = plan_view(p, t, size=200, chunk=chunk)
    assert v.triangle.shape == (100, 200) and v.extent == (0.0, 2.0, 0.0, 1.0)
    assert np.all(v.triangle >= 0)
    x, y = (np.arange(200) + 0.5) / 100, 1.0 - (np.arange(100) + 0.5) / 100  # row 0 is at the largest y
    np.testing.assert_allclose(v.sample(3.0 * p[:, 0] - p[:, 1]), 3.0 * x[None, :] - y[:, None], atol=1e-9)


def test_hidden_surfaces():
    """A small sheet above a large one hides it from above only."""
    (a, ta), (b, tb) = _sheet(9, 0.0), _sheet(5, 0.3, 0.5, 1.0)
    p, t = np.concatenate([a, b]), np.concatenate([ta, tb + len(a)])
    level = {s: plan_view(p, t, s, size=100).sample(p[:, 2]) for s in ("upper", "lower")}
    assert np.all(level["lower"] == 0.0)
    assert np.all(level["upper"][:, 26:49] == pytest.approx(0.3)) and np.all(level["upper"][:, :24] == 0.0)
    with pytest.raises(ValueError):
        plan_view(p, t, "left")


def test_empty_places_and_narrow_strips():
    p, t = _sheet(5, 0.0)
    v = plan_view(p * [1.0, 0.01, 1.0], t[:4], size=100, least=20)
    assert v.triangle.shape[0] == 20 and np.any(v.triangle < 0)
    assert np.array_equal(np.isnan(v.sample(p[:, 0])), v.triangle < 0)
