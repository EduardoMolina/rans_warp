"""Tests of the geometric line construction (milestone M4)."""

import numpy as np
import pytest

from rans_warp.mesh.connectivity import build_sparsity
from rans_warp.mesh.generators import box_mesh, cluster_toward_wall
from rans_warp.mesh.lines import LineSet, build_lines, edge_length_stats


def _lines(mesh, **kw):
    pat = build_sparsity(mesh.to_device("cpu"))
    return build_lines(mesh.coords, pat, **kw), pat


def _long_lines(ls):
    return [ls.nodes[ls.offsets[k]:ls.offsets[k + 1]] for k in range(ls.n_lines) if ls.lengths()[k] > 1]


def test_cluster_toward_wall():
    m = cluster_toward_wall(box_mesh("hex", (2, 10, 2), lengths=(1.0, 2.0, 1.0), origin=(0, 1.0, 0)), beta=3.0)
    y = np.unique(m.coords[:, 1])
    assert y[0] == pytest.approx(1.0) and y[-1] == pytest.approx(3.0)
    d = np.diff(y)
    assert np.all(np.diff(d) > 0)  # spacing grows away from the wall
    assert d[0] < 0.05 * 0.2
    with pytest.raises(ValueError):
        cluster_toward_wall(m, beta=0.0)


def test_edge_length_stats():
    m = box_mesh("hex", 1, lengths=(1.0, 2.0, 4.0))
    pat = build_sparsity(m.to_device("cpu"))
    med, short = edge_length_stats(m.coords, pat.offsets.numpy(), pat.columns.numpy())
    # every node of one hexahedron: 7 edges of lengths 1, 2, 4, sqrt5, sqrt17, sqrt20, sqrt21
    np.testing.assert_allclose(short, 1.0)
    np.testing.assert_allclose(med, 4.0)


@pytest.mark.parametrize("kind", ["hex", "tet", "prism", "pyramid", "mixed"])
def test_lines_follow_the_wall_normal(kind):
    m = cluster_toward_wall(box_mesh(kind, (5, 12, 5)), beta=3.0)
    ls, pat = _lines(m)
    assert np.array_equal(np.sort(ls.nodes), np.arange(m.n_nodes))  # a partition of the nodes
    long = _long_lines(ls)
    assert len(long) >= 36  # at least one line per wall node of the 6x6 hexahedral grid
    offs, cols = pat.offsets.numpy(), pat.columns.numpy()
    for ln in long:
        x = m.coords[ln]
        np.testing.assert_allclose(x[:, [0, 2]], np.broadcast_to(x[0, [0, 2]], (len(ln), 2)), atol=1e-12)  # straight, along y
        assert np.all(np.diff(x[:, 1]) > 0) or np.all(np.diff(x[:, 1]) < 0)  # monotone
        for a, b in zip(ln[:-1], ln[1:]):
            assert b in cols[offs[a]:offs[a + 1]]  # consecutive nodes are coupled
    on_wall = [ln for ln in long if min(m.coords[ln[0], 1], m.coords[ln[-1], 1]) < 1e-12]
    assert len(on_wall) == 36  # every wall node of the grid starts a line


def test_lines_stop_where_cells_become_isotropic():
    m = cluster_toward_wall(box_mesh("hex", (5, 12, 5)), beta=3.0)
    ls, pat = _lines(m)
    y = np.unique(m.coords[:, 1])
    med, short = edge_length_stats(m.coords, pat.offsets.numpy(), pat.columns.numpy())
    for ln in _long_lines(ls):
        top = ln[np.argmax(m.coords[ln, 1])]
        # the line ends where the next wall-normal edge is no longer 4x shorter than the median
        k = np.searchsorted(y, m.coords[top, 1])
        assert med[top] < 4.0 * (y[k + 1] - y[k]) * (1 + 1e-12)
    # stricter threshold: shorter lines
    ls8, _ = _lines(m, aspect=8.0)
    assert ls8.coverage() < ls.coverage()


def test_isotropic_mesh_has_no_lines():
    ls, _ = _lines(box_mesh("tet", 4, perturb=0.1))
    assert ls.coverage() == 0.0 and ls.n_lines == 125


def test_lineset_from_lists():
    ls = LineSet.from_lists([[2, 0], [4, 3]], 6)
    assert ls.n_lines == 4 and ls.lengths().tolist() == [2, 2, 1, 1]
    assert ls.line_of().tolist() == [0, 2, 0, 1, 1, 3]
    assert ls.coverage() == pytest.approx(4 / 6)
    with pytest.raises(ValueError):
        LineSet.from_lists([[0, 1], [1, 2]], 3)
    with pytest.raises(ValueError):
        build_lines(np.zeros((1, 3)), None, aspect=0.5)
