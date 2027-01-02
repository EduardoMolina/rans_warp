"""Tests of node renumbering and of the geometric spacing of the flat-plate generator (milestone M6)."""

import numpy as np
import pytest

from rans_warp.mesh import ordering
from rans_warp.mesh.generators import box_mesh, flat_plate_mesh, geometric_spacing
from rans_warp.mesh.geometry import nodal_volumes
from rans_warp.mesh.ordering import node_graph, rcm_order, renumber_nodes
from rans_warp.mesh.topology import check_boundary


def _bandwidth(mesh):
    g = node_graph(mesh).tocoo()
    return int(np.max(np.abs(g.row - g.col)))


@pytest.mark.parametrize("kind", ["hex", "mixed"])
def test_rcm_renumbering(kind):
    mesh = box_mesh(kind, (8, 3, 3), perturb=0.1)
    perm = rcm_order(mesh)
    new = renumber_nodes(mesh, perm)
    np.testing.assert_array_equal(new.coords, mesh.coords[perm])
    assert new.cell_counts() == mesh.cell_counts()
    # same cells and faces as coordinate sets
    for ct in mesh.cells:
        a = np.sort(mesh.coords[mesh.cells[ct]].sum(axis=1), axis=0)
        b = np.sort(new.coords[new.cells[ct]].sum(axis=1), axis=0)
        np.testing.assert_allclose(a, b)
    assert new.marker_face_counts() == mesh.marker_face_counts()
    assert check_boundary(new).ok
    np.testing.assert_allclose(nodal_volumes(new.to_device("cpu")).numpy(),
                               nodal_volumes(mesh.to_device("cpu")).numpy()[perm])
    assert _bandwidth(new) <= _bandwidth(mesh)
    with pytest.raises(ValueError):
        renumber_nodes(mesh, perm[:-1])


def test_geometric_spacing():
    y = geometric_spacing(40, 1.0, 1e-5)
    assert y[0] == 0.0 and y[-1] == pytest.approx(1.0) and y[1] == pytest.approx(1e-5, rel=1e-9)
    r = np.diff(y)[1:] / np.diff(y)[:-1]
    np.testing.assert_allclose(r, r[0], rtol=1e-9)
    np.testing.assert_allclose(geometric_spacing(4, 1.0, 0.25), [0, 0.25, 0.5, 0.75, 1.0])
    with pytest.raises(ValueError):
        geometric_spacing(4, 1.0, 0.5)
    m = flat_plate_mesh("hex", (2, 4, 10), first_spacing=1e-4)
    ys = np.unique(np.round(m.coords[:, 1], 14))
    assert ys[1] == pytest.approx(1e-4)


@pytest.mark.parametrize("kind", ["hex", "tet", "mixed"])
def test_node_graph_in_blocks(kind, monkeypatch):
    """Built in blocks of rows by several threads, the graph is that of all node pairs of all cells."""
    mesh = renumber_nodes(m := box_mesh(kind, (5, 4, 3)), np.random.default_rng(0).permutation(m.n_nodes))
    pairs = np.zeros((mesh.n_nodes, mesh.n_nodes), dtype=bool)
    for conn in mesh.cells.values():
        for cell in conn:
            pairs[np.ix_(cell, cell)] = True
    for rows in (7, mesh.n_nodes, 1 << 20):
        monkeypatch.setattr(ordering, "_BLOCK_ROWS", rows)
        g = node_graph(mesh)
        np.testing.assert_array_equal(g.indptr, np.concatenate([[0], np.cumsum(pairs.sum(axis=1))]))
        np.testing.assert_array_equal(g.indices, np.nonzero(pairs)[1])  # sorted in every row: RCM depends on it
