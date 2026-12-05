"""Minimal writer of unstructured CGNS/HDF5 files.

Writes one base and one zone with:

* ``GridCoordinates`` (double precision);
* volume elements, either one section per cell type or a single ``MIXED``
  section (with or without ``ElementStartOffset``, i.e. CGNS 4 or CGNS 3
  style);
* one face section per marker and face type;
* one ``Family_t`` (with ``FamilyBC``) and one ``BC_t`` per marker, located at
  ``FaceCenter`` (face element numbers) or ``Vertex`` (node numbers).

It follows the CGNS HDF5 node layout (groups with ``name``/``label``/``type``/
``flags`` attributes and a ``" data"`` dataset). It is used to create test
fixtures and to convert SU2 meshes to CGNS; it does not write solutions.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from rans_warp.io.cgns import codes
from rans_warp.mesh.elements import CELL_INFO, FACE_INFO, CellType, FaceType
from rans_warp.mesh.mesh import UnstructuredMesh

__all__ = ["write_cgns_hdf5"]

_CGNS_VERSION = 4.2


def _set_attrs(g: h5py.Group, name: str, label: str, dtype: str):
    g.attrs.create("name", name.encode("ascii"), dtype="S33")
    g.attrs.create("label", label.encode("ascii"), dtype="S33")
    g.attrs.create("type", dtype.encode("ascii"), dtype="S3")
    g.attrs.create("flags", np.array([1], dtype=np.int32))


def _node(parent: h5py.Group, name: str, label: str, data=None) -> h5py.Group:
    if len(name) > 32:
        raise ValueError(f"CGNS node names are limited to 32 characters: {name!r}")
    g = parent.create_group(name, track_order=True)
    if data is None:
        _set_attrs(g, name, label, "MT")
        return g
    if isinstance(data, str):
        arr = np.frombuffer(data.encode("ascii"), dtype=np.int8)
        code = "C1"
    else:
        arr = np.ascontiguousarray(data)
        if arr.dtype.kind == "f":
            code = "R8" if arr.dtype.itemsize == 8 else "R4"
        elif arr.dtype.kind in "iu":
            code = "I8" if arr.dtype.itemsize == 8 else "I4"
            arr = arr.astype(np.int64 if code == "I8" else np.int32)
        else:
            raise TypeError(f"Unsupported CGNS data type {arr.dtype}")
    _set_attrs(g, name, label, code)
    g.create_dataset(" data", data=arr)
    return g


def _int_dtype(max_value: int):
    return np.int32 if max_value < np.iinfo(np.int32).max else np.int64


def write_cgns_hdf5(
    path: str | Path,
    mesh: UnstructuredMesh,
    *,
    mixed: bool = False,
    element_start_offset: bool = True,
    bc_location: str = "FaceCenter",
    base_name: str = "Base",
    zone_name: str = "Zone",
) -> None:
    """Write a mesh as an unstructured CGNS/HDF5 file.

    Parameters
    ----------
    path : str or pathlib.Path
        Output file (overwritten).
    mesh : UnstructuredMesh
        Mesh to write.
    mixed : bool, optional
        Write all volume cells in one ``MIXED`` section (default: one section
        per cell type).
    element_start_offset : bool, optional
        With ``mixed``, also write ``ElementStartOffset`` (CGNS 4 layout).
    bc_location : {"FaceCenter", "Vertex"}, optional
        How boundary conditions reference the boundary.
    base_name, zone_name : str, optional
        Node names.

    Raises
    ------
    ValueError
        For an unknown ``bc_location`` or names longer than 32 characters.
    """
    if bc_location not in ("FaceCenter", "Vertex"):
        raise ValueError(f"bc_location must be 'FaceCenter' or 'Vertex', got {bc_location!r}")
    n_cells, n_faces = mesh.n_cells, mesh.n_boundary_faces
    idt = _int_dtype(max(mesh.n_nodes, n_cells + n_faces) + 1)

    with h5py.File(path, "w", track_order=True) as f:
        f.attrs.create("name", b"HDF5 MotherNode", dtype="S33")
        f.attrs.create("label", b"Root Node of HDF5 File", dtype="S33")
        f.attrs.create("type", b"MT", dtype="S3")
        f.create_dataset(" format", data=np.frombuffer(b"IEEE_LITTLE_32", dtype=np.int8))
        f.create_dataset(" hdf5version", data=np.frombuffer(b"HDF5 Version 1.12.0".ljust(33, b"\0"), dtype=np.int8))
        _node(f, "CGNSLibraryVersion", "CGNSLibraryVersion_t", np.array([_CGNS_VERSION], dtype=np.float32))

        base = _node(f, base_name, "CGNSBase_t", np.array([3, 3], dtype=np.int32))
        for mk in mesh.markers:
            fam = _node(base, mk.name, "Family_t")
            _node(fam, "FamilyBC", "FamilyBC_t", mk.bc_type or "BCTypeUserDefined")

        zone = _node(base, zone_name, "Zone_t", np.array([[mesh.n_nodes], [n_cells], [0]], dtype=idt))
        _node(zone, "ZoneType", "ZoneType_t", "Unstructured")
        gc = _node(zone, "GridCoordinates", "GridCoordinates_t")
        for k, axis in enumerate(("CoordinateX", "CoordinateY", "CoordinateZ")):
            _node(gc, axis, "DataArray_t", np.ascontiguousarray(mesh.coords[:, k]))

        next_id = 1

        def section(name, code, conn_flat, n_elem, offsets=None):
            nonlocal next_id
            sec = _node(zone, name, "Elements_t", np.array([code, 0], dtype=np.int32))
            _node(sec, "ElementRange", "IndexRange_t", np.array([next_id, next_id + n_elem - 1], dtype=idt))
            if offsets is not None:
                _node(sec, "ElementStartOffset", "DataArray_t", offsets.astype(idt))
            _node(sec, "ElementConnectivity", "DataArray_t", conn_flat.astype(idt))
            first = next_id
            next_id += n_elem
            return first

        present = [ct for ct in CellType if ct in mesh.cells]
        if mixed:
            parts, lengths = [], []
            for ct in present:
                c = mesh.cells[ct]
                info = CELL_INFO[ct]
                block = np.concatenate([np.full((len(c), 1), info.cgns_code), c.astype(np.int64) + 1], axis=1)
                parts.append(block.ravel())
                lengths.append(np.full(len(c), info.n_nodes + 1))
            lengths = np.concatenate(lengths)
            offsets = np.concatenate([[0], np.cumsum(lengths)]) if element_start_offset else None
            section("Elements", codes.MIXED, np.concatenate(parts), n_cells, offsets)
        else:
            for ct in present:
                c = mesh.cells[ct]
                section(CELL_INFO[ct].name.capitalize(), CELL_INFO[ct].cgns_code, c.ravel() + 1, len(c))

        bc_ids: dict[int, list[np.ndarray]] = {}
        for mi, mk in enumerate(mesh.markers):
            for ft in FaceType:
                sel = mesh.face_markers[ft] == mi
                if not np.any(sel):
                    continue
                fc = mesh.faces[ft][sel]
                name = mk.name if len(mk.name) <= 26 else mk.name[:26]
                first = section(f"{name}_{FACE_INFO[ft].name}", FACE_INFO[ft].cgns_code, fc.ravel() + 1, len(fc))
                bc_ids.setdefault(mi, []).append(np.arange(first, first + len(fc)))

        zbc = _node(zone, "ZoneBC", "ZoneBC_t")
        for mi, mk in enumerate(mesh.markers):
            bc = _node(zbc, mk.name, "BC_t", "FamilySpecified")
            _node(bc, "FamilyName", "FamilyName_t", mk.name)
            if bc_location == "FaceCenter":
                ids = np.concatenate(bc_ids.get(mi, [np.zeros(0, np.int64)]))
            else:
                nodes = [mesh.faces[ft][mesh.face_markers[ft] == mi].ravel() for ft in FaceType]
                ids = np.unique(np.concatenate(nodes)) + 1
            _node(bc, "GridLocation", "GridLocation_t", bc_location)
            _node(bc, "PointList", "IndexArray_t", ids.astype(idt).reshape(-1, 1))
