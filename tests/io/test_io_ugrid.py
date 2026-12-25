"""Tests for the UGRID and .mapbc reader/writer."""

import numpy as np
import pytest

from rans_warp.cli import main
from rans_warp.io import inspect_mesh, read_mesh, write_mesh
from rans_warp.io.ugrid import UGRIDError, find_mapbc, read_mapbc, read_ugrid, write_ugrid
from rans_warp.mesh.elements import CellType
from rans_warp.mesh.generators import box_mesh
from rans_warp.mesh.geometry import cell_volumes_numpy
from rans_warp.mesh.mesh import Marker

SUFFIXES = ["", ".b8", ".b4", ".b8l", ".r8", ".r4", ".lb8", ".lb4", ".lb8l", ".lr8", ".lr4"]


def _same(a, b, rtol=1e-15):
    np.testing.assert_allclose(a.coords, b.coords, rtol=rtol)
    assert a.cell_counts() == b.cell_counts()
    for ct in a.cells:
        np.testing.assert_array_equal(a.cells[ct], b.cells[ct])
    for ft in a.faces:
        np.testing.assert_array_equal(a.faces[ft], b.faces[ft])
    assert a.markers == b.markers
    assert a.marker_face_counts() == b.marker_face_counts()


@pytest.mark.parametrize("suffix", SUFFIXES)
def test_round_trip(tmp_path, suffix):
    m = box_mesh("mixed", (3, 2, 2), perturb=0.1)
    p = tmp_path / f"m.v1{suffix}.ugrid"
    write_ugrid(p, m)
    assert find_mapbc(p) == tmp_path / "m.v1.mapbc"
    _same(m, read_ugrid(p), rtol=1e-6 if "4" in suffix else 1e-15)


# Written by hand from the format description: a prism with triangles 1 2 3 and 4 5 6, and a pyramid
# on its quadrilateral 1 4 5 2 (third node = apex, base 1 4 5 2), with inward boundary faces.
ASCII = """7 5 2 0 1 1 0
0 0 0  1 0 0  0 1 0  0 0 1  1 0 1  0 1 1  0.5 -1 0.5
1 2 3
4 6 5
1 7 2
4 5 7
1 4 7
2 3 6 5
1 4 6 3
7 7 9 9 9 7 7
{pyr}
1 2 3 4 5 6
"""


def test_pyramid_ordering(tmp_path):
    p = tmp_path / "p.ugrid"
    # base quadrilateral seen by the pyramid: 2 5 4 1 toward the apex 7
    p.write_text(ASCII.format(pyr="4 5 7 1 2"))
    m = read_ugrid(p)
    assert sorted(m.cells[CellType.PYR][0][:4]) == [0, 1, 3, 4] and m.cells[CellType.PYR][0][4] == 6
    for ct in (CellType.PYR, CellType.PRISM):
        vol, _ = cell_volumes_numpy(m.coords, m.cells[ct], ct)
        np.testing.assert_allclose(vol, 1 / 3 if ct == CellType.PYR else 0.5)
    assert [k.name for k in m.markers] == ["7", "9"]


def test_missing_and_inward_faces(tmp_path):
    p = tmp_path / "p.ugrid"
    text = ASCII.format(pyr="4 5 7 1 2").replace("7 5 2 0", "7 6 2 0").replace("1 4 7\n", "1 4 7\n2 7 5\n")
    p.write_text(text.replace("7 7 9 9 9 7 7", "7 7 9 9 9 9 7 7"))
    b = inspect_mesh(read_mesh(p)).boundary
    assert (b.n_exterior, b.n_boundary, b.n_unmarked, b.n_not_exterior, b.n_inward) == (8, 8, 0, 0, 0)


def test_mapbc_families(tmp_path):
    m = box_mesh("hex", 2)
    p = tmp_path / "m.lb8.ugrid"
    write_ugrid(p, m)
    (tmp_path / "m.mapbc").unlink()
    assert [k.name for k in read_ugrid(p).markers] == [str(i + 1) for i in range(6)]
    f = tmp_path / "m.lb8.mapbc"
    f.write_text("6 ! surfaces\n1 4000 wing\n2 4000 wing\n\n3 6662 sym\n4 5000 far\n5 7031 far\n6 5000 far\n")
    m = read_ugrid(p)
    assert m.markers == [Marker("wing", "BCWallViscous"), Marker("sym", "BCSymmetryPlane"),
                         Marker("far_5000", "BCFarfield"), Marker("far_7031", "")]
    assert m.marker_face_counts() == {"wing": 8, "sym": 4, "far_5000": 8, "far_7031": 4}
    other = tmp_path / "other.txt"
    other.write_text("1\n2 3000\n")  # no family name, and surfaces that are not listed
    assert [k.name for k in read_ugrid(p, mapbc=other).markers] == ["1", "2", "3", "4", "5", "6"]
    assert read_ugrid(p, mapbc=other).markers[1].bc_type == "BCWallInviscid"


@pytest.mark.parametrize("text", ["", "x\n", "2\n1 4000 a\n", "1\n1 wall\n", "2\n1 4000 a\n1 5000 b\n"])
def test_mapbc_errors(tmp_path, text):
    p = tmp_path / "bad.mapbc"
    p.write_text(text)
    with pytest.raises(UGRIDError):
        read_mapbc(p)


def test_wrong_storage_is_an_error(tmp_path):
    m = box_mesh("hex", 2)
    for written in SUFFIXES:
        src = tmp_path / f"m{written}.ugrid"
        write_ugrid(src, m)
        for name in SUFFIXES:
            if name == written:
                continue
            bad = tmp_path / f"bad{name}.ugrid"
            bad.write_bytes(src.read_bytes())
            # float64 data read as float32 leaves bytes over, which could be volume data: then the
            # connectivity is out of range
            with pytest.raises((UGRIDError, ValueError)):
                read_ugrid(bad)
        data = src.read_bytes()
        src.write_bytes(data[: len(data) // 2])
        with pytest.raises(UGRIDError):
            read_ugrid(src)


def test_convert_and_same_mesh_as_cgns(tmp_path, capsys):
    m = box_mesh("mixed", (3, 3, 2), perturb=0.1)
    write_mesh(tmp_path / "m.cgns", m)
    assert main(["--device", "cpu", "convert", str(tmp_path / "m.cgns"), str(tmp_path / "m.b8.ugrid")]) == 0
    a, b = read_mesh(tmp_path / "m.cgns"), read_mesh(tmp_path / "m.b8.ugrid")
    np.testing.assert_array_equal(a.coords, b.coords)
    assert a.marker_face_counts() == b.marker_face_counts()
    assert main(["--device", "cpu", "mesh-info", str(tmp_path / "m.b8.ugrid")]) == 0
    assert "invalid cells: 0" in capsys.readouterr().out
