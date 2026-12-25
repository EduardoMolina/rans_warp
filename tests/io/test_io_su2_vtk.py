"""Tests for the SU2 reader/writer, PyVista output, read_mesh/write_mesh and the CLI."""

import xml.etree.ElementTree as ET

import numpy as np
import pytest
import pyvista as pv

from rans_warp.cli import main
from rans_warp.io import inspect_mesh, read_mesh, write_mesh
from rans_warp.io.cgns import write_cgns_hdf5
from rans_warp.io.pyvista_io import (
    PvdWriter, boundary_to_pyvista, from_pyvista, to_pyvista, write_boundary, write_volume,
)
from rans_warp.io.su2 import SU2Error, read_su2, write_su2
from rans_warp.mesh.elements import CELL_INFO, CellType, FaceType
from rans_warp.mesh.generators import box_mesh
from rans_warp.mesh.geometry import cell_volumes
from rans_warp.mesh.mesh import UnstructuredMesh
from rans_warp.mesh.topology import check_boundary

KINDS = ["hex", "tet", "prism", "pyramid", "mixed"]


def _same(a, b):
    np.testing.assert_allclose(a.coords, b.coords, rtol=1e-15)
    assert a.cell_counts() == b.cell_counts()
    for ct in a.cells:
        np.testing.assert_array_equal(a.cells[ct], b.cells[ct])
    assert [m.name for m in a.markers] == [m.name for m in b.markers]
    assert a.marker_face_counts() == b.marker_face_counts()


# -- SU2 ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind", KINDS)
def test_su2_round_trip(tmp_path, kind):
    m = box_mesh(kind, (3, 2, 2), perturb=0.1)
    write_su2(tmp_path / "m.su2", m)
    _same(m, read_su2(tmp_path / "m.su2"))


SMALL_SU2 = """%
% two tetrahedra, no element/point indices, comments and odd spacing
%
NDIME=3
NPOIN= 5 5
0 0 0
1 0 0
0 1 0
0 0 1
1  1  1
NELEM= 2
10 0 1 2 3
% comment inside the file
10 1 2 3 4
NMARK= 2
MARKER_TAG= wall
MARKER_ELEMS= 3
5 0 2 1
5 0 1 3
5 0 3 2
MARKER_TAG=farfield
MARKER_ELEMS= 3
5 1 4 3
5 2 3 4
5 1 2 4
"""


def test_su2_variants(tmp_path):
    p = tmp_path / "small.su2"
    p.write_text(SMALL_SU2)
    m = read_su2(p)
    assert m.n_nodes == 5 and m.cell_counts() == {CellType.TET: 2}
    assert m.marker_face_counts() == {"wall": 3, "farfield": 3}
    assert all(mk.bc_type == "" for mk in m.markers)
    assert check_boundary(m).ok


def test_su2_skips_extra_sections(tmp_path):
    """Sections we do not read (periodic info, FFD boxes) are skipped with their data lines."""
    extra = (
        "NPERIODIC= 1\nPERIODIC_INDEX= 0\n0.0 0.0 0.0\n0.0 0.0 0.0\n0.0 0.0 0.0\n"
        "FFD_NBOX= 1\nFFD_TAG= WING\nFFD_CORNER_POINTS= 2\n-0.04 0 -0.05\n0.85 0 -0.05\n"
        "FFD_CONTROL_POINTS= 1\n0 0 0 -0.04 0 -0.05\n"
    )
    p = tmp_path / "ffd.su2"
    p.write_text(SMALL_SU2 + extra)
    m = read_su2(p)
    assert m.n_nodes == 5 and m.marker_face_counts() == {"wall": 3, "farfield": 3}
    # and between sections, before the markers
    head, sep, tail = SMALL_SU2.partition("NMARK")
    p.write_text(head + extra + sep + tail)
    assert read_su2(p).marker_face_counts() == {"wall": 3, "farfield": 3}


def test_su2_multizone(tmp_path):
    a = box_mesh("hex", 2)
    b = box_mesh("hex", 2, origin=(1, 0, 0))
    write_su2(tmp_path / "a.su2", a)
    write_su2(tmp_path / "b.su2", b)
    text = "NZONE= 2\nIZONE= 1\n" + (tmp_path / "a.su2").read_text() + "IZONE= 2\n" + (tmp_path / "b.su2").read_text()
    (tmp_path / "ab.su2").write_text(text)
    m = read_su2(tmp_path / "ab.su2")
    assert m.n_cells == 16 and m.n_nodes == 2 * 27 - 9
    assert read_su2(tmp_path / "ab.su2", merge_zones=False).n_nodes == 54


@pytest.mark.parametrize(
    "text, match",
    [
        ("NDIME= 2\n", "2-D mesh"),
        ("NDIME= 1\n", "not supported"),
        ("NDIME= 3\nNELEM= 1\n11 0 1 2 3\n", "unsupported"),
        ("NDIME= 3\nNELEM= 1\n5 0 1 2\nNPOIN= 3\n0 0 0\n1 0 0\n0 1 0\n", "not a 3-D cell"),
        ("NDIME= 3\nNELEM= 2\n10 0 1 2 3\n", "end of file"),
        ("NDIME= 3\nNELEM= 1\n10 0 1 2 3\n", "NPOIN"),
        ("NDIME= 3\nthis is junk\n", "keyword"),
        ("% nothing\n", "no mesh"),
        ("NDIME= 3\nNELEM= 2\n10 0 1 2 3 0\n10 0 1 2 3\nNPOIN= 4\n0 0 0\n1 0 0\n0 1 0\n0 0 1\n", "inconsistent"),
        ("NDIME= 3\nNPOIN= 4\n0 0 0\n1 0 0\n0 1 0\n0 0 1\nNELEM= 1\n10 0 1 2 3\nNMARK= 1\nMARKER_TAG= w\n", "MARKER_ELEMS"),
    ],
)
def test_su2_errors(tmp_path, text, match):
    p = tmp_path / "bad.su2"
    p.write_text(text)
    with pytest.raises(SU2Error, match=match):
        read_su2(p)


def test_same_mesh_from_cgns_and_su2(tmp_path):
    m = box_mesh("mixed", (3, 3, 2), perturb=0.1)
    write_su2(tmp_path / "m.su2", m)
    write_cgns_hdf5(tmp_path / "m.cgns", m, mixed=True)
    _same(read_mesh(tmp_path / "m.su2"), read_mesh(tmp_path / "m.cgns"))


# -- PyVista --------------------------------------------------------------------------
@pytest.mark.parametrize("kind", KINDS)
def test_vtk_volumes_match(kind):
    """VTK computes the same signed volumes: the CGNS node order is the VTK order."""
    m = box_mesh(kind, (3, 2, 2), perturb=0.15)
    grid = to_pyvista(m)
    assert grid.n_cells == m.n_cells
    vtk_vol = grid.compute_cell_sizes(length=False, area=False, volume=True)["Volume"]
    ours = np.concatenate([cell_volumes(m.to_device())[ct][0].numpy() for ct in CellType if ct in m.cells])
    np.testing.assert_allclose(vtk_vol, ours, rtol=1e-10)
    np.testing.assert_array_equal(np.unique(grid.cell_data["cell_type"]), sorted(int(c) for c in m.cells))


def test_vtu_and_vtp_files(tmp_path):
    m = box_mesh("mixed", (3, 2, 2))
    rho = 1.0 + m.coords[:, 0]
    vel = np.tile([1.0, 0.0, 0.0], (m.n_nodes, 1))
    write_volume(tmp_path / "v.vtu", m, point_data={"density": rho, "velocity": vel},
                 cell_data={"id": np.arange(m.n_cells)})
    g = pv.read(tmp_path / "v.vtu")
    np.testing.assert_allclose(g.point_data["density"], rho)
    assert g.point_data["velocity"].shape == (m.n_nodes, 3)
    back = read_mesh(tmp_path / "v.vtu")
    assert back.cell_counts() == m.cell_counts() and back.n_boundary_faces == 0

    write_boundary(tmp_path / "b.vtp", m, point_data={"density": rho})
    s = pv.read(tmp_path / "b.vtp")
    assert s.n_cells == m.n_boundary_faces
    counts = np.bincount(s.cell_data["marker"], minlength=len(m.markers))
    assert dict(zip([mk.name for mk in m.markers], counts.tolist())) == m.marker_face_counts()
    np.testing.assert_allclose(s.point_data["density"], rho[s.point_data["node_id"]])

    wall = boundary_to_pyvista(m, markers=["zmin"])
    assert wall.n_cells == m.marker_face_counts()["zmin"]
    assert boundary_to_pyvista(UnstructuredMesh(m.coords, m.cells)).n_cells == 0


def test_from_pyvista_requires_volume_cells():
    with pytest.raises(ValueError):
        from_pyvista(pv.UnstructuredGrid({5: np.array([[0, 1, 2]])}, np.eye(3)))


def test_pvd_writer(tmp_path):
    pvd = PvdWriter(tmp_path / "out" / "series.pvd")
    for i, t in enumerate([0.0, 0.5]):
        pvd.add(t, tmp_path / "out" / f"sol_{i:04d}.vtu")
    path = pvd.write()
    root = ET.parse(path).getroot()
    sets = root.find("Collection").findall("DataSet")
    assert [s.get("file") for s in sets] == ["sol_0000.vtu", "sol_0001.vtu"]
    assert [float(s.get("timestep")) for s in sets] == [0.0, 0.5]


# -- read_mesh / write_mesh -------------------------------------------------------------
def test_read_mesh_fixes_orientation(tmp_path):
    m = box_mesh("mixed", (3, 2, 2))
    cells = {}
    for ct, c in m.cells.items():
        c = c.copy()
        c[::2] = c[::2][:, list(CELL_INFO[ct].mirror)]
        cells[ct] = c
    faces = {ft: f.copy() for ft, f in m.faces.items()}
    faces[FaceType.QUAD][::3] = faces[FaceType.QUAD][::3, ::-1]
    bad = UnstructuredMesh(m.coords, cells, faces, m.face_markers, m.markers)
    write_su2(tmp_path / "bad.su2", bad)

    raw = read_mesh(tmp_path / "bad.su2", fix=False)
    report = inspect_mesh(raw)
    assert report.orientation.n_flipped > 0 and report.boundary.n_inward > 0
    assert "inward boundary faces" in report.text()

    fixed = read_mesh(tmp_path / "bad.su2")
    rep = inspect_mesh(fixed)
    assert rep.orientation.n_flipped == 0 and rep.boundary.ok
    assert rep.min_volume > 0
    assert rep.volume == pytest.approx(inspect_mesh(m).volume, rel=1e-12)


def test_write_mesh_dispatch(tmp_path):
    m = box_mesh("tet", 2)
    for ext in (".cgns", ".su2", ".vtu"):
        assert write_mesh(tmp_path / f"m{ext}", m).exists()
    with pytest.raises(ValueError):
        write_mesh(tmp_path / "m.msh", m)


# -- CLI ------------------------------------------------------------------------------
def test_cli(tmp_path, capsys):
    m = box_mesh("mixed", (3, 2, 2))
    write_su2(tmp_path / "m.su2", m)
    assert main(["mesh-info", str(tmp_path / "m.su2")]) == 0
    out = capsys.readouterr().out
    assert "pyramid" in out and "inward boundary faces: 0" in out
    assert main(["convert", str(tmp_path / "m.su2"), str(tmp_path / "m.cgns"), "--boundary", str(tmp_path / "b.vtp")]) == 0
    assert (tmp_path / "m.cgns").exists() and (tmp_path / "b.vtp").exists()
    _same(m, read_mesh(tmp_path / "m.cgns"))
    assert main(["devices"]) == 0
    assert "cpu" in capsys.readouterr().out
