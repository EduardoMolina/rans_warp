"""Tests for the CGNS/HDF5 reader and writer and the ADF conversion path."""

import os
import stat
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from rans_warp.io.cgns import CGNSError, read_cgns, write_cgns_hdf5
from rans_warp.io.cgns.adf import (
    ADFConversionError, adf_to_hdf5, convert_adf_to_hdf5, detect_cgns_format, find_adf_converter, read_adf,
)
from rans_warp.mesh.elements import CellType, FaceType
from rans_warp.mesh.generators import box_mesh
from rans_warp.mesh.mesh import Marker
from rans_warp.mesh.topology import check_boundary

from adf_writer import hdf5_to_adf  # tests/io helper (rootdir-relative import)


def assert_same_mesh(a, b, markers=True):
    np.testing.assert_allclose(a.coords, b.coords, rtol=0, atol=0)
    assert a.cell_counts() == b.cell_counts()
    for ct in a.cells:
        np.testing.assert_array_equal(a.cells[ct], b.cells[ct])
    if markers:
        assert [m.name for m in a.markers] == [m.name for m in b.markers]
        assert a.marker_face_counts() == b.marker_face_counts()
        for ft in FaceType:
            ka = {tuple(sorted(f)) + (m,) for f, m in zip(a.faces[ft], a.face_markers[ft])}
            kb = {tuple(sorted(f)) + (m,) for f, m in zip(b.faces[ft], b.face_markers[ft])}
            assert ka == kb


@pytest.fixture(scope="module")
def mixed_mesh():
    m = box_mesh("mixed", (4, 3, 2), perturb=0.1, seed=5)
    bc = {"xmin": "BCFarfield", "zmin": "BCWallViscous", "cap": "BCSymmetryPlane"}
    m.markers = [Marker(mk.name, bc.get(mk.name, "")) for mk in m.markers]
    return m


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"mixed": True},
        {"mixed": True, "element_start_offset": False},
        {"bc_location": "Vertex"},
        {"mixed": True, "bc_location": "Vertex"},
    ],
)
def test_round_trip(tmp_path, mixed_mesh, options):
    path = tmp_path / "mesh.cgns"
    write_cgns_hdf5(path, mixed_mesh, **options)
    assert detect_cgns_format(path) == "hdf5"
    back = read_cgns(path)
    assert_same_mesh(mixed_mesh, back)
    assert [m.bc_type for m in back.markers] == [m.bc_type for m in mixed_mesh.markers]
    assert check_boundary(back).ok


def test_file_layout_follows_cgns(tmp_path, mixed_mesh):
    path = tmp_path / "mesh.cgns"
    write_cgns_hdf5(path, mixed_mesh)
    with h5py.File(path) as f:
        assert f.attrs["label"].startswith(b"Root Node")
        assert " format" in f and " hdf5version" in f
        base = f["Base"]
        assert base.attrs["label"] == b"CGNSBase_t"
        assert list(base[" data"][()]) == [3, 3]
        zone = base["Zone"]
        assert zone.attrs["type"] == b"I4"
        assert zone[" data"].shape == (3, 1)
        assert bytes(zone["ZoneType"][" data"][()].astype(np.uint8)) == b"Unstructured"
        assert zone["GridCoordinates"]["CoordinateX"].attrs["type"] == b"R8"
        assert zone["ZoneBC"]["xmin"]["PointList"][" data"].shape[1] == 1


def test_multizone(tmp_path):
    m = box_mesh("hex", (4, 2, 2))
    conn = m.cells[CellType.HEX]
    left = m.coords[conn].mean(axis=1)[:, 0] < 0.5
    paths = []
    for k, sel in enumerate((left, ~left)):
        c = conn[sel]
        used = np.unique(c)
        remap = np.full(m.n_nodes, -1)
        remap[used] = np.arange(len(used))
        faces, marks = {}, {}
        for ft in FaceType:
            keep = np.all(np.isin(m.faces[ft], used), axis=1)
            faces[ft], marks[ft] = remap[m.faces[ft][keep]], m.face_markers[ft][keep]
        from rans_warp.mesh.mesh import UnstructuredMesh

        z = UnstructuredMesh(m.coords[used], {CellType.HEX: remap[c]}, faces, marks, m.markers)
        p = tmp_path / f"z{k}.cgns"
        write_cgns_hdf5(p, z, zone_name=f"Zone{k}")
        paths.append(p)
    with h5py.File(paths[0], "a") as f0, h5py.File(paths[1]) as f1:
        f1.copy(f1["Base/Zone1"], f0["Base"], name="Zone1")
    merged = read_cgns(paths[0])
    assert merged.n_nodes == m.n_nodes and merged.n_cells == m.n_cells
    assert merged.marker_face_counts() == m.marker_face_counts()
    assert check_boundary(merged).ok
    separate = read_cgns(paths[0], merge_zones=False)
    assert separate.n_nodes > m.n_nodes


def test_faces_without_bc_get_section_markers(tmp_path, mixed_mesh):
    path = tmp_path / "mesh.cgns"
    write_cgns_hdf5(path, mixed_mesh)
    with h5py.File(path, "a") as f:
        del f["Base/Zone/ZoneBC"]
    back = read_cgns(path)
    names = {m.name for m in back.markers}
    assert "xmin_quad" in names and "cap_tri" in names
    assert back.n_boundary_faces == mixed_mesh.n_boundary_faces


def test_vertex_bc_without_face_sections(tmp_path, mixed_mesh):
    path = tmp_path / "mesh.cgns"
    write_cgns_hdf5(path, mixed_mesh, bc_location="Vertex")
    with h5py.File(path, "a") as f:
        zone = f["Base/Zone"]
        for name in list(zone):
            if name.endswith("_tri") or name.endswith("_quad"):
                del zone[name]
    back = read_cgns(path)
    # each box side is recovered from its node set; edges shared by two sides go to the first BC listed
    assert back.n_boundary_faces == mixed_mesh.n_boundary_faces
    assert check_boundary(back).ok


def _set_data(group, data):
    del group[" data"]
    group.create_dataset(" data", data=data)


def test_unsupported_element_type(tmp_path, mixed_mesh):
    path = tmp_path / "mesh.cgns"
    write_cgns_hdf5(path, mixed_mesh)
    with h5py.File(path, "a") as f:
        _set_data(f["Base/Zone/Tetra"], np.array([11, 0], dtype=np.int32))  # TETRA_10
    with pytest.raises(CGNSError, match="TETRA_10"):
        read_cgns(path)


def test_structured_zone_rejected(tmp_path, mixed_mesh):
    path = tmp_path / "mesh.cgns"
    write_cgns_hdf5(path, mixed_mesh)
    with h5py.File(path, "a") as f:
        _set_data(f["Base/Zone/ZoneType"], np.frombuffer(b"Structured", dtype=np.int8))
    with pytest.raises(CGNSError, match="Unstructured"):
        read_cgns(path)


def test_missing_base_and_bad_files(tmp_path, mixed_mesh):
    path = tmp_path / "mesh.cgns"
    write_cgns_hdf5(path, mixed_mesh)
    with pytest.raises(CGNSError):
        read_cgns(path, base="Other")
    junk = tmp_path / "junk.cgns"
    junk.write_bytes(b"not a cgns file at all")
    assert detect_cgns_format(junk) == "unknown"
    with pytest.raises(CGNSError):
        read_cgns(junk)


def test_writer_rejects_bad_options(tmp_path, mixed_mesh):
    with pytest.raises(ValueError):
        write_cgns_hdf5(tmp_path / "x.cgns", mixed_mesh, bc_location="CellCenter")
    with pytest.raises(ValueError):
        write_cgns_hdf5(tmp_path / "x.cgns", mixed_mesh, zone_name="Z" * 40)


# -- ADF ----------------------------------------------------------------------
ADF_HEADER = b"@(#)ADF Database Version A02011>" + b"\0" * 64
OAT15A = Path(__file__).resolve().parents[2] / "cases/Oat15a/ONERA-OAT15A_HeldenMesh_Unstrucred_REV02_Level-1.cgns"


def _fake_converter(tmp_path, source, exit_code=0):
    script = tmp_path / "fake_adf2hdf.py"
    body = f"import shutil, sys\nshutil.copy({str(source)!r}, sys.argv[-1])\n" if exit_code == 0 else \
        f"import sys\nsys.stderr.write('boom')\nsys.exit({exit_code})\n"
    script.write_text(f"#!{sys.executable}\n{body}")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script


@pytest.mark.parametrize("high_bit", [True, False])
def test_adf_signature(tmp_path, high_bit):
    adf = tmp_path / "grid.cgns"
    prefix = b"\xc0\xa8\xa3\xa9" if high_bit else b"@(#)"
    adf.write_bytes(prefix + ADF_HEADER[4:])
    assert detect_cgns_format(adf) == "adf"


@pytest.mark.parametrize("endian,chunks,mixed", [("<", 1, False), (">", 1, True), ("<", 3, True)])
def test_adf_round_trip(tmp_path, mixed_mesh, monkeypatch, endian, chunks, mixed):
    monkeypatch.delenv("RANS_WARP_ADF2HDF", raising=False)
    hdf = tmp_path / "ref.cgns"
    write_cgns_hdf5(hdf, mixed_mesh, mixed=mixed)
    adf = tmp_path / "grid_adf.cgns"
    hdf5_to_adf(hdf, adf, endian=endian, chunks=chunks)
    assert detect_cgns_format(adf) == "adf"
    assert_same_mesh(mixed_mesh, read_cgns(adf))
    root = read_adf(adf)
    assert root.child("Base") is not None and root.child("Base").label == "CGNSBase_t"


def test_adf_tree_matches_hdf5(tmp_path, mixed_mesh):
    hdf = tmp_path / "ref.cgns"
    write_cgns_hdf5(hdf, mixed_mesh)
    adf = tmp_path / "grid_adf.cgns"
    hdf5_to_adf(hdf, adf, endian=">", chunks=2)
    back = tmp_path / "back.cgns"
    adf_to_hdf5(adf, back)
    with h5py.File(hdf) as a, h5py.File(back) as b:
        def walk(ga, gb):
            assert sorted(k for k in ga if k != " data") == sorted(k for k in gb if k != " data")
            for k, v in ga.items():
                if k == " data":
                    np.testing.assert_array_equal(v[()], gb[k][()])
                    assert v.shape == gb[k].shape
                elif isinstance(v, h5py.Group):
                    assert v.attrs["label"] == gb[k].attrs["label"]
                    walk(v, gb[k])
        walk(a, b)


def test_adf_corrupt(tmp_path):
    adf = tmp_path / "grid.cgns"
    adf.write_bytes(ADF_HEADER)
    with pytest.raises(ADFConversionError):
        read_cgns(adf)


@pytest.mark.skipif(not OAT15A.exists(), reason="OAT15A grid not present (not in git)")
def test_adf_real_file():
    mesh = read_cgns(OAT15A)
    assert mesh.n_nodes == 2340
    assert mesh.cell_counts() == {CellType.PRISM: 242, CellType.HEX: 1014}
    assert check_boundary(mesh).n_unmarked == 0


@pytest.mark.skipif(os.name == "nt", reason="shebang scripts")
def test_adf_external_converter(tmp_path, mixed_mesh, monkeypatch):
    hdf = tmp_path / "ref.cgns"
    write_cgns_hdf5(hdf, mixed_mesh)
    adf = tmp_path / "grid_adf.cgns"
    adf.write_bytes(ADF_HEADER)
    monkeypatch.setenv("RANS_WARP_ADF2HDF", str(_fake_converter(tmp_path, hdf)))
    assert_same_mesh(mixed_mesh, read_cgns(adf))


@pytest.mark.skipif(os.name == "nt", reason="shebang scripts")
def test_adf_converter_failure(tmp_path, monkeypatch):
    adf = tmp_path / "grid.cgns"
    adf.write_bytes(ADF_HEADER)
    monkeypatch.setenv("RANS_WARP_ADF2HDF", str(_fake_converter(tmp_path, None, exit_code=3)))
    with pytest.raises(ADFConversionError, match="exit 3"):
        convert_adf_to_hdf5(adf, tmp_path)


def test_find_converter_env_only(monkeypatch):
    monkeypatch.setenv("RANS_WARP_ADF2HDF", "/opt/tools/adf2hdf")
    assert find_adf_converter() == ["/opt/tools/adf2hdf"]
    monkeypatch.delenv("RANS_WARP_ADF2HDF")
    assert find_adf_converter() is None
