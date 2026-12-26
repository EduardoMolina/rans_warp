"""Tests of the GMF mesh and solution files (``.meshb``, ``.solb``)."""

import numpy as np
import pytest

from rans_warp.io.mesh_io import read_mesh, write_mesh
from rans_warp.io.meshb import MeshbError, read_meshb, read_solb, write_meshb, write_solb
from rans_warp.mesh.elements import FaceType
from rans_warp.mesh.generators import box_mesh


@pytest.mark.parametrize("kind", ["tet", "hex", "prism", "pyramid", "mixed"])
def test_mesh_round_trip(kind, tmp_path):
    mesh = box_mesh(kind, 2)
    path = write_mesh(tmp_path / "box.meshb", mesh)
    for back in (read_meshb(path), read_mesh(path)):
        np.testing.assert_array_equal(back.coords, mesh.coords)
        assert {ct for ct, c in back.cells.items() if len(c)} == {ct for ct, c in mesh.cells.items() if len(c)}
        for ct, c in back.cells.items():
            np.testing.assert_array_equal(c, mesh.cells[ct])
        for ft in FaceType:
            np.testing.assert_array_equal(back.faces[ft], mesh.faces[ft])
            np.testing.assert_array_equal(back.face_markers[ft], mesh.face_markers[ft])
        assert [m.name for m in back.markers] == [m.name for m in mesh.markers]


def test_markers_without_names(tmp_path):
    write_meshb(tmp_path / "box.meshb", box_mesh("tet", 1))
    (tmp_path / "box.mapbc").unlink()
    assert [m.name for m in read_meshb(tmp_path / "box.meshb").markers] == [str(i) for i in range(1, 7)]


def _file(version, blocks):
    """GMF bytes of ``(keyword, counts, record array)`` blocks, written independently of the module."""
    pos, integer = ("<i4" if version == 2 else "<i8"), ("<i8" if version == 4 else "<i4")
    out = np.array([1, version], "<i4").tobytes()
    for key, counts, data in blocks:
        body = np.array(counts, "<i4" if key == 3 else integer).tobytes() + data(integer)
        out += np.array([key], "<i4").tobytes()
        out += np.array([len(out) + np.dtype(pos).itemsize + len(body)], pos).tobytes() + body
    return out + np.array([54], "<i4").tobytes() + np.array([0], pos).tobytes()


@pytest.mark.parametrize("version", [2, 3, 4])
def test_versions(version, tmp_path):
    x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])

    def vertices(integer):
        return b"".join(p.astype("<f8").tobytes() + np.array([0], integer).tobytes() for p in x)

    path = tmp_path / "one.meshb"
    path.write_bytes(_file(version, [
        (3, [3], lambda i: b""), (4, [4], vertices),
        (5, [1], lambda i: np.array([1, 2, 9], i).tobytes()),  # an edge, to be skipped
        (6, [1], lambda i: np.array([1, 3, 2, 7], i).tobytes()),
        (8, [1], lambda i: np.array([1, 2, 3, 4, 0], i).tobytes())]))
    mesh = read_meshb(path)
    np.testing.assert_array_equal(mesh.coords, x)
    assert mesh.n_cells == 1 and [m.name for m in mesh.markers] == ["7"]
    np.testing.assert_array_equal(mesh.faces[FaceType.TRI], [[0, 2, 1]])


def test_solution_round_trip(tmp_path):
    v = np.random.default_rng(0).standard_normal((7, 6))
    path = tmp_path / "v.solb"
    write_solb(path, v[:, 0])
    np.testing.assert_array_equal(read_solb(path), v[:, :1])
    for matrix in (False, True):
        write_solb(path, v, matrix)
        np.testing.assert_array_equal(read_solb(path), v)
    with pytest.raises(MeshbError, match="six"):
        write_solb(path, v[:, :5], matrix=True)


def test_damaged_files(tmp_path):
    path = tmp_path / "box.meshb"
    write_meshb(path, box_mesh("tet", 1))
    raw = path.read_bytes()
    with pytest.raises(MeshbError, match="no values"):
        read_solb(path)
    for bad, match in ((raw[:-60], "missing"), (b"", "not a"), (np.array([2, 2], "<i4").tobytes() + raw[8:], "supported")):
        path.write_bytes(bad)
        with pytest.raises(MeshbError, match=match):
            read_meshb(path)
