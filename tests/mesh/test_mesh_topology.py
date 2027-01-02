"""Tests for mesh container, generators, topology checks, merging and sparsity."""

import numpy as np
import pytest
import scipy.sparse as sps
import warp as wp

from rans_warp.mesh.connectivity import build_sparsity
from rans_warp.mesh.elements import CELL_INFO, CellType, FaceType
from rans_warp.mesh.generators import box_mesh, classify_box_faces, perturb_interior_nodes
from rans_warp.mesh.merge import merge_coincident_nodes, merge_meshes
from rans_warp.mesh.mesh import Marker, UnstructuredMesh
from rans_warp.mesh.topology import check_boundary, exterior_faces, mark_exterior_faces, orient_boundary_faces

KINDS = ["hex", "tet", "prism", "pyramid", "mixed"]


# -- container ---------------------------------------------------------------
def test_mesh_container_basics(device):
    m = box_mesh("hex", (2, 3, 4))
    assert m.n_nodes == 3 * 4 * 5 and m.n_cells == 24
    assert m.cell_counts() == {CellType.HEX: 24}
    assert m.n_boundary_faces == 2 * (2 * 3 + 3 * 4 + 2 * 4)
    assert m.marker_face_counts()["xmin"] == 12
    assert set(m.marker_faces("zmax")[FaceType.QUAD].ravel()) <= set(range(m.n_nodes))
    with pytest.raises(KeyError):
        m.marker_index("nope")
    assert "hexa" in m.summary() and "xmin" in m.summary()
    lo, hi = m.bounding_box()
    np.testing.assert_allclose(lo, 0)
    np.testing.assert_allclose(hi, 1)
    d = m.to_device(device)
    assert d.n_nodes == m.n_nodes and d.cells[CellType.HEX].shape == (24, 8)
    m.validate()


@pytest.mark.parametrize(
    "mutate",
    [
        lambda m: m.cells[CellType.HEX].__setitem__((0, 0), 10_000),
        lambda m: m.faces[FaceType.QUAD].__setitem__((0, 0), -1),
        lambda m: m.face_markers[FaceType.QUAD].__setitem__(0, 99),
        lambda m: m.coords.__setitem__((0, 0), np.nan),
        lambda m: setattr(m, "face_markers", {**m.face_markers, FaceType.QUAD: m.face_markers[FaceType.QUAD][:-1]}),
    ],
)
def test_validate_detects_errors(mutate):
    m = box_mesh("hex", 2)
    mutate(m)
    with pytest.raises(ValueError):
        m.validate()


# -- generators ----------------------------------------------------------------
@pytest.mark.parametrize(
    "kind, counts",
    [("hex", {CellType.HEX: 24}), ("tet", {CellType.TET: 144}), ("prism", {CellType.PRISM: 48}),
     ("pyramid", {CellType.PYR: 144})],
)
def test_generator_counts(kind, counts):
    assert box_mesh(kind, (2, 3, 4)).cell_counts() == counts


@pytest.mark.parametrize("kind", KINDS)
def test_generated_meshes_are_conforming(kind):
    m = box_mesh(kind, (3, 2, 2), perturb=0.1)
    ext = exterior_faces(m)
    assert ext.n_nonmanifold == 0
    assert check_boundary(m, ext).ok
    names = {mk.name for mk in m.markers}
    assert {"xmin", "xmax", "ymin", "ymax", "zmin"} <= names
    if kind == "mixed":
        assert set(m.cell_counts()) == set(CellType) and "cap" in names
    else:
        assert "zmax" in names and "cap" not in names


def test_generator_errors():
    with pytest.raises(ValueError):
        box_mesh("polyhedra")
    with pytest.raises(ValueError):
        box_mesh("hex", (0, 1, 1))
    with pytest.raises(ValueError):
        box_mesh("mixed", (1, 2, 2))


def test_perturb_keeps_boundary_nodes():
    m = box_mesh("tet", 3)
    p = perturb_interior_nodes(m, 0.05, seed=3)
    on_bnd = np.unique(np.concatenate([f.ravel() for f in m.faces.values()]))
    np.testing.assert_array_equal(p.coords[on_bnd], m.coords[on_bnd])
    interior = np.setdiff1d(np.arange(m.n_nodes), on_bnd)
    assert np.all(np.abs(p.coords[interior] - m.coords[interior]).max(axis=1) > 0)


# -- topology checks --------------------------------------------------------------
def test_check_boundary_detects_problems():
    m = box_mesh("prism", 2)
    q = m.faces[FaceType.QUAD]
    t = m.faces[FaceType.TRI]
    # drop one quad, reverse one triangle, duplicate one triangle, add an interior face
    interior = CELL_INFO[CellType.PRISM].faces_of_type(FaceType.QUAD)
    inner_face = None
    ext_keys = {tuple(sorted(f)) for f in exterior_faces(m).faces[FaceType.QUAD]}
    for c in m.cells[CellType.PRISM]:
        for lf in interior:
            f = c[lf]
            if tuple(sorted(f)) not in ext_keys:
                inner_face = f
                break
        if inner_face is not None:
            break
    faces = {
        FaceType.QUAD: np.vstack([q[1:], inner_face]),
        FaceType.TRI: np.vstack([t[:1, ::-1], t[1:], t[2:3]]),
    }
    marks = {FaceType.QUAD: np.zeros(len(faces[FaceType.QUAD]), int), FaceType.TRI: np.zeros(len(faces[FaceType.TRI]), int)}
    bad = UnstructuredMesh(m.coords, m.cells, faces, marks, [Marker("all")])
    r = check_boundary(bad)
    assert not r.ok
    assert (r.n_unmarked, r.n_not_exterior, r.n_inward, r.n_duplicate) == (1, 1, 1, 1)

    fixed, n_flipped = orient_boundary_faces(bad)
    assert n_flipped == 1 and check_boundary(fixed).n_inward == 0


def test_mark_exterior_faces_custom_rule():
    m = box_mesh("hex", 2)
    marked = mark_exterior_faces(m, lambda ft, f, x: np.where(x[f][:, :, 2].mean(axis=1) > 0.99, "top", "rest"))
    assert marked.marker_face_counts() == {"rest": 20, "top": 4}


def test_classify_box_faces_tolerance():
    cls = classify_box_faces([0, 0, 0], [1, 1, 1])
    x = np.array([[0, 0.2, 0.3], [0, 0.4, 0.3], [0, 0.4, 0.8], [0.5, 0.5, 0.5]])
    assert list(cls(FaceType.TRI, np.array([[0, 1, 2], [0, 1, 3]]), x)) == ["xmin", "cap"]


# -- merging -----------------------------------------------------------------------
def _split_zones(m):
    """Split a box mesh into two zones at x = 0.5, with duplicated interface nodes."""
    conn = m.cells[CellType.HEX]
    left = m.coords[conn].mean(axis=1)[:, 0] < 0.5
    zones = []
    for sel in (left, ~left):
        c = conn[sel]
        used = np.unique(c)
        remap = np.full(m.n_nodes, -1)
        remap[used] = np.arange(len(used))
        faces, marks = {}, {}
        for ft in FaceType:
            keep = np.all(np.isin(m.faces[ft], used), axis=1) if len(m.faces[ft]) else np.zeros(0, bool)
            faces[ft] = remap[m.faces[ft][keep]]
            marks[ft] = m.face_markers[ft][keep]
        zones.append(UnstructuredMesh(m.coords[used], {CellType.HEX: remap[c]}, faces, marks, m.markers))
    return zones


def test_merge_zones_recovers_mesh():
    m = box_mesh("hex", (4, 2, 2))
    zones = _split_zones(m)
    assert sum(z.n_nodes for z in zones) > m.n_nodes
    merged = merge_meshes(zones)
    assert merged.n_nodes == m.n_nodes and merged.n_cells == m.n_cells
    assert merged.marker_face_counts() == m.marker_face_counts()
    assert check_boundary(merged).ok
    unmerged = merge_meshes(zones, merge_nodes=False)
    assert unmerged.n_nodes == sum(z.n_nodes for z in zones)


def test_merge_coincident_nodes_noop():
    m = box_mesh("tet", 2)
    same, n = merge_coincident_nodes(m)
    assert n == 0 and same is m
    assert merge_meshes([m]) is m


def test_merge_marker_bc_types():
    a = box_mesh("hex", 1)
    b = box_mesh("hex", 1, origin=(1, 0, 0))
    a.markers[0] = Marker(a.markers[0].name, "")
    b.markers = [Marker(mk.name, "BCWall") for mk in b.markers]
    merged = merge_meshes([a, b])
    assert all(mk.bc_type == "BCWall" for mk in merged.markers)
    assert merged.n_nodes == 12


# -- sparsity --------------------------------------------------------------------
def _reference_pattern(m):
    rows, cols = [], []
    for c in m.cells.values():
        nv = c.shape[1]
        rows.append(np.repeat(c, nv, axis=1).ravel())
        cols.append(np.tile(c, (1, nv)).ravel())
    r, c = np.concatenate(rows), np.concatenate(cols)
    return sps.coo_matrix((np.ones(len(r)), (r, c)), shape=(m.n_nodes, m.n_nodes)).tocsr()


@pytest.mark.parametrize("kind", KINDS)
def test_sparsity_pattern(kind, device):
    m = box_mesh(kind, (3, 2, 2))
    sp = build_sparsity(m.to_device(device))
    ref = _reference_pattern(m)
    ref.sort_indices()
    assert sp.nnz == ref.nnz and sp.n_rows == m.n_nodes
    np.testing.assert_array_equal(sp.offsets.numpy(), ref.indptr)
    np.testing.assert_array_equal(sp.columns.numpy(), ref.indices)
    np.testing.assert_array_equal(sp.row_lengths(), np.diff(ref.indptr))

    # every element slot maps to the block (conn[a], conn[b])
    offsets, columns = sp.offsets.numpy(), sp.columns.numpy()
    for ct, c in m.cells.items():
        blocks = sp.element_blocks[ct].numpy()
        nv = c.shape[1]
        row = np.repeat(c, nv, axis=1)
        col = np.tile(c, (1, nv))
        assert np.all(blocks >= 0)
        np.testing.assert_array_equal(columns[blocks], col)
        assert np.all((blocks >= offsets[row]) & (blocks < offsets[row + 1]))

    diag = sp.diagonal_blocks().numpy()
    np.testing.assert_array_equal(columns[diag], np.arange(m.n_nodes))


@wp.kernel
def _count_kernel(blocks: wp.array2d(dtype=wp.int32), values: wp.array(dtype=wp.float64)):
    e, k = wp.tid()
    wp.atomic_add(values, blocks[e, k], wp.float64(1.0))


def test_assembly_through_element_blocks(device):
    """Scatter 1 per element slot: A_ij = number of cells containing both i and j."""
    m = box_mesh("mixed", (3, 2, 2))
    sp = build_sparsity(m.to_device(device))
    A = sp.make_matrix(wp.float64)
    np.testing.assert_array_equal(A.offsets.numpy()[: m.n_nodes + 1], sp.offsets.numpy())
    np.testing.assert_array_equal(A.columns.numpy()[: sp.nnz], sp.columns.numpy())
    for blocks in sp.element_blocks.values():
        wp.launch(_count_kernel, dim=blocks.shape, inputs=[blocks, A.values], device=device)
    ref = _reference_pattern(m)
    ref.sort_indices()
    np.testing.assert_array_equal(A.values.numpy()[: sp.nnz], ref.data)


def test_make_matrix_6x6(device):
    from rans_warp.types import mat66d

    m = box_mesh("tet", 2)
    sp = build_sparsity(m.to_device(device))
    A = sp.make_matrix(mat66d)
    assert A.block_shape == (6, 6) and A.nnz == sp.nnz
    assert np.all(A.values.numpy()[: sp.nnz] == 0)


def test_boundary_nodes():
    m = box_mesh("hex", 2)
    assert len(m.boundary_nodes()) == 27 - 1
    xmin = m.boundary_nodes(["xmin"])
    assert len(xmin) == 9 and np.all(m.coords[xmin, 0] == 0.0)
    both = m.boundary_nodes(["xmin", "xmax"])
    assert len(both) == 18 and both.dtype == np.int32
    assert np.all(np.diff(both) > 0)
    with pytest.raises(KeyError):
        m.boundary_nodes(["nope"])


@pytest.mark.parametrize("kind", ["hex", "tet", "mixed"])
def test_ramp_and_bump_meshes(kind):
    from rans_warp.mesh.generators import bump_mesh, ramp_mesh

    r = ramp_mesh(kind, (12, 6), length=2.0, height=1.0, ramp_start=0.55, angle=10.0)
    assert check_boundary(r).ok
    x = r.coords
    wall = r.boundary_nodes(["ymin"])
    xr = 0.5  # moved to the nearest grid line (spacing 1/6)
    expected = np.where(x[wall, 0] > xr, (x[wall, 0] - xr) * np.tan(np.radians(10.0)), 0.0)
    np.testing.assert_allclose(x[wall, 1], expected, atol=1e-12)
    np.testing.assert_allclose(x[r.boundary_nodes(["ymax"]), 1], 1.0)

    b = bump_mesh(kind, (12, 4), bump_height=0.1)
    assert check_boundary(b).ok
    xb = b.coords[b.boundary_nodes(["ymin"])]
    expected = np.where(np.abs(xb[:, 0]) <= 0.5, 0.1 * np.sin(np.pi * (xb[:, 0] + 0.5)) ** 2, 0.0)
    np.testing.assert_allclose(xb[:, 1], expected, atol=1e-12)
    assert xb[:, 0].min() == pytest.approx(-1.5) and xb[:, 0].max() == pytest.approx(1.5)


def test_map_mesh_rejects_inversion():
    from rans_warp.mesh.generators import map_mesh

    m = box_mesh("hex", 2)
    with pytest.raises(ValueError, match="inverts"):
        map_mesh(m, lambda x: x * np.array([-1.0, 1.0, 1.0]))
    shifted = map_mesh(m, lambda x: x + 1.0)
    np.testing.assert_allclose(shifted.coords, m.coords + 1.0)
    assert shifted.markers == m.markers


@pytest.mark.parametrize("kind", KINDS)
def test_exterior_faces_of_the_listed_faces(kind):
    """Only faces between nodes of boundary faces: for a complete list all exterior faces, in the same order."""
    m = box_mesh(kind, (3, 2, 4))
    full, listed = exterior_faces(m), exterior_faces(m, listed=True)
    for ft in FaceType:
        np.testing.assert_array_equal(listed.faces[ft], full.faces[ft])
        np.testing.assert_array_equal(listed.owner_type[ft], full.owner_type[ft])
        np.testing.assert_array_equal(listed.owner_cell[ft], full.owner_cell[ft])
        assert listed.owner_cell[ft].dtype == full.owner_cell[ft].dtype
    # a part of the list, as on a partition: the faces of one marker find the same cells, the far side is left out
    keep = {ft: mk == m.marker_index("zmin") for ft, mk in m.face_markers.items()}
    part = UnstructuredMesh(m.coords, m.cells, {ft: f[keep[ft]] for ft, f in m.faces.items()},
                            {ft: mk[keep[ft]] for ft, mk in m.face_markers.items()}, m.markers)
    some = exterior_faces(part, listed=True)
    for ft in FaceType:
        owner = {tuple(sorted(f)): (t, c) for f, t, c in zip(full.faces[ft].tolist(), full.owner_type[ft], full.owner_cell[ft])}
        got = {tuple(sorted(f)): (t, c) for f, t, c in zip(some.faces[ft].tolist(), some.owner_type[ft], some.owner_cell[ft])}
        assert all(owner[f] == c for f, c in got.items())
        assert {tuple(sorted(f)) for f in part.faces[ft].tolist()} <= set(got)
        assert len(got) < len(owner) or not owner
