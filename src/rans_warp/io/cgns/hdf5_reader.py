"""Reader for unstructured CGNS files stored in HDF5.

The CGNS HDF5 mapping stores every CGNS node as an HDF5 group whose
attributes ``name``, ``label`` (the SIDS type, e.g. ``"Zone_t"``) and ``type``
(data type code ``MT``, ``I4``, ``I8``, ``R4``, ``R8``, ``C1``) describe the
node, with the node's data in a dataset named ``" data"``. Multi-dimensional
arrays appear with reversed dimensions (Fortran order); every array read here
is simply flattened.

Supported content (3-D unstructured zones):

* ``GridCoordinates_t`` with ``CoordinateX/Y/Z`` (single or double precision);
* ``Elements_t`` sections of type ``TETRA_4``, ``PYRA_5``, ``PENTA_6``,
  ``HEXA_8``, ``TRI_3``, ``QUAD_4`` and ``MIXED`` (CGNS 4 sections with
  ``ElementStartOffset`` and CGNS 3 sections without it). ``NODE`` and
  ``BAR_2`` elements are ignored; other types (high order, ``NGON_n``,
  ``NFACE_n``) are rejected;
* ``ZoneBC_t``/``BC_t`` with ``PointList``, ``PointRange`` (or the deprecated
  ``ElementList``/``ElementRange``), at ``GridLocation`` ``FaceCenter`` (face
  element numbers) or ``Vertex`` (node numbers);
* ``FamilyName_t`` under ``BC_t`` and ``Family_t``/``FamilyBC_t`` under the
  base, which give the marker name and the BC type.

Marker rules: a face referenced by a BC gets the marker named after the BC's
family (or the BC node name when it has no family). Face elements that no BC
references get a marker named after their element section.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np

from rans_warp.io.cgns import codes
from rans_warp.mesh.elements import FACE_INFO, CellType, FaceType
from rans_warp.mesh.merge import merge_meshes
from rans_warp.mesh.mesh import Marker, UnstructuredMesh

__all__ = ["CGNSError", "read_cgns_hdf5"]

_NO_BC_TYPES = {"", "Null", "BCTypeNull", "BCTypeUserDefined", "UserDefined", "FamilySpecified"}


class CGNSError(ValueError):
    """Raised for CGNS content that is invalid or not supported."""


# ----------------------------------------------------------------------------
# Low-level node access
# ----------------------------------------------------------------------------
def _attr_str(group: h5py.Group, key: str) -> str:
    v = group.attrs.get(key, b"")
    if isinstance(v, np.ndarray):
        v = v.tobytes()
    if isinstance(v, bytes):
        v = v.decode("ascii", errors="replace")
    return str(v).rstrip("\x00 ").strip()


def _label(group: h5py.Group) -> str:
    return _attr_str(group, "label")


def _data(group: h5py.Group) -> np.ndarray | None:
    ds = group.get(" data")
    if ds is None:
        return None
    return np.asarray(ds[()])


def _data_str(group: h5py.Group) -> str:
    d = _data(group)
    if d is None:
        return ""
    return d.astype(np.uint8).tobytes().decode("ascii", errors="replace").rstrip("\x00 ").strip()


def _children(group: h5py.Group, label: str | None = None) -> list[tuple[str, h5py.Group]]:
    out = []
    for name, obj in group.items():
        if isinstance(obj, h5py.Group) and (label is None or _label(obj) == label):
            out.append((name, obj))
    return out


def _child(group: h5py.Group, name: str) -> h5py.Group | None:
    obj = group.get(name)
    return obj if isinstance(obj, h5py.Group) else None


# ----------------------------------------------------------------------------
# Sections
# ----------------------------------------------------------------------------
@dataclass
class _FaceBlock:
    face_type: FaceType
    conn: np.ndarray  # (n, nn), 0-based
    ids: np.ndarray  # CGNS element numbers (1-based)
    section: str


@dataclass
class _ZoneElements:
    cells: dict[CellType, list[np.ndarray]] = field(default_factory=dict)
    faces: list[_FaceBlock] = field(default_factory=list)
    ignored: dict[str, int] = field(default_factory=dict)


def _reject(code: int, section: str):
    name = codes.ELEMENT_NAMES.get(code, f"code {code}")
    raise CGNSError(
        f"Element section {section!r}: element type {name} is not supported "
        "(only linear TETRA_4, PYRA_5, PENTA_6, HEXA_8, TRI_3, QUAD_4 and MIXED)."
    )


def _add_typed(out: _ZoneElements, code: int, conn: np.ndarray, ids: np.ndarray, section: str):
    if code in codes.CGNS_TO_CELL:
        out.cells.setdefault(codes.CGNS_TO_CELL[code], []).append(conn)
    elif code in codes.CGNS_TO_FACE:
        out.faces.append(_FaceBlock(codes.CGNS_TO_FACE[code], conn, ids, section))
    elif code in (codes.NODE, codes.BAR_2):
        name = codes.ELEMENT_NAMES[code]
        out.ignored[name] = out.ignored.get(name, 0) + len(conn)
    else:
        _reject(code, section)


def _mixed_offsets(conn: np.ndarray, n_elem: int, section: str) -> np.ndarray:
    """Walk a CGNS-3 style MIXED connectivity to recover element offsets."""
    offsets = np.empty(n_elem + 1, dtype=np.int64)
    flat = conn.tolist()
    p = 0
    for i in range(n_elem):
        offsets[i] = p
        code = flat[p]
        nn = codes.ELEMENT_NODE_COUNT.get(code)
        if nn is None:
            _reject(code, section)
        p += 1 + nn
    offsets[n_elem] = p
    if p != len(flat):
        raise CGNSError(f"MIXED section {section!r}: connectivity length does not match the element range.")
    return offsets


def _read_section(name: str, sec: h5py.Group, out: _ZoneElements):
    header = _data(sec)
    if header is None or header.size < 1:
        raise CGNSError(f"Element section {name!r} has no element type.")
    code = int(header.ravel()[0])
    rng_node = _child(sec, "ElementRange")
    conn_node = _child(sec, "ElementConnectivity")
    if rng_node is None or conn_node is None:
        raise CGNSError(f"Element section {name!r} lacks ElementRange or ElementConnectivity.")
    start, end = (int(v) for v in _data(rng_node).ravel()[:2])
    n_elem = end - start + 1
    conn = _data(conn_node).ravel().astype(np.int64)
    ids_all = np.arange(start, end + 1, dtype=np.int64)

    if code == codes.MIXED:
        off_node = _child(sec, "ElementStartOffset")
        offsets = (
            _data(off_node).ravel().astype(np.int64)
            if off_node is not None
            else _mixed_offsets(conn, n_elem, name)
        )
        if len(offsets) != n_elem + 1:
            raise CGNSError(f"MIXED section {name!r}: ElementStartOffset has wrong length.")
        types = conn[offsets[:-1]]
        for t in np.unique(types):
            t = int(t)
            nn = codes.ELEMENT_NODE_COUNT.get(t)
            if nn is None:
                _reject(t, name)
            sel = np.nonzero(types == t)[0]
            idx = offsets[sel][:, None] + 1 + np.arange(nn)[None, :]
            _add_typed(out, t, conn[idx] - 1, ids_all[sel], name)
    elif code in (codes.NGON_n, codes.NFACE_n):
        _reject(code, name)
    else:
        supported = code in codes.CGNS_TO_CELL or code in codes.CGNS_TO_FACE or code in (codes.NODE, codes.BAR_2)
        nn = codes.ELEMENT_NODE_COUNT.get(code)
        if nn is None or not supported:
            _reject(code, name)
        if conn.size != n_elem * nn:
            raise CGNSError(f"Element section {name!r}: connectivity size does not match the element range.")
        _add_typed(out, code, conn.reshape(n_elem, nn) - 1, ids_all, name)


# ----------------------------------------------------------------------------
# Boundary conditions
# ----------------------------------------------------------------------------
@dataclass
class _BC:
    name: str
    marker: str
    bc_type: str
    location: str
    points: np.ndarray  # 1-based ids (elements or vertices)


def _read_points(bc: h5py.Group, bc_name: str) -> tuple[np.ndarray, str | None]:
    """Return (ids, implied_location) from PointList/PointRange/ElementList/ElementRange."""
    for key, implied in (("PointList", None), ("PointRange", None), ("ElementList", "FaceCenter"),
                         ("ElementRange", "FaceCenter")):
        node = _child(bc, key)
        if node is None:
            continue
        d = _data(node).ravel().astype(np.int64)
        if key.endswith("Range"):
            if d.size < 2:
                raise CGNSError(f"BC {bc_name!r}: {key} must have two values.")
            d = np.arange(d[0], d[1] + 1, dtype=np.int64)
        return d, implied
    raise CGNSError(f"BC {bc_name!r} has no PointList, PointRange, ElementList or ElementRange.")


def _read_bcs(zone: h5py.Group, families: dict[str, str]) -> list[_BC]:
    bcs = []
    for _, zbc in _children(zone, "ZoneBC_t"):
        for name, bc in _children(zbc, "BC_t"):
            bc_type = _data_str(bc)
            fam_nodes = _children(bc, "FamilyName_t")
            family = _data_str(fam_nodes[0][1]) if fam_nodes else ""
            if bc_type == "FamilySpecified" or (bc_type in _NO_BC_TYPES and family):
                bc_type = families.get(family, "")
            if bc_type in _NO_BC_TYPES:
                bc_type = ""
            loc_nodes = _children(bc, "GridLocation_t")
            location = _data_str(loc_nodes[0][1]) if loc_nodes else ""
            points, implied = _read_points(bc, name)
            location = location or implied or "Vertex"
            bcs.append(_BC(name, family or name, bc_type, location, points))
    return bcs


def _read_families(base: h5py.Group) -> dict[str, str]:
    fams = {}
    for name, fam in _children(base, "Family_t"):
        fbc = _children(fam, "FamilyBC_t")
        fams[name] = _data_str(fbc[0][1]) if fbc else ""
    return fams


# ----------------------------------------------------------------------------
# Zones
# ----------------------------------------------------------------------------
def _read_coordinates(zone: h5py.Group, zname: str, n_vertices: int) -> np.ndarray:
    gcs = _children(zone, "GridCoordinates_t")
    if not gcs:
        raise CGNSError(f"Zone {zname!r} has no GridCoordinates.")
    gc = dict(gcs).get("GridCoordinates", gcs[0][1])
    xyz = []
    for axis in ("CoordinateX", "CoordinateY", "CoordinateZ"):
        node = _child(gc, axis)
        if node is None:
            raise CGNSError(f"Zone {zname!r}: missing {axis} (only Cartesian 3-D coordinates are supported).")
        xyz.append(_data(node).ravel().astype(np.float64))
    coords = np.stack(xyz, axis=1)
    if coords.shape[0] != n_vertices:
        raise CGNSError(f"Zone {zname!r}: {coords.shape[0]} coordinates but zone size says {n_vertices}.")
    return coords


def _read_zone(zname: str, zone: h5py.Group, families: dict[str, str]) -> UnstructuredMesh:
    ztype = _children(zone, "ZoneType_t")
    if ztype and _data_str(ztype[0][1]) != "Unstructured":
        raise CGNSError(f"Zone {zname!r} is {_data_str(ztype[0][1])}; only Unstructured zones are supported.")
    sizes = _data(zone).ravel()
    coords = _read_coordinates(zone, zname, int(sizes[0]))

    elems = _ZoneElements()
    for sname, sec in _children(zone, "Elements_t"):
        _read_section(sname, sec, elems)
    if elems.ignored:
        warnings.warn(f"Zone {zname!r}: ignored lower-dimensional elements {elems.ignored}.", stacklevel=3)
    cells = {ct: np.concatenate(v) for ct, v in elems.cells.items()}
    if not cells:
        raise CGNSError(f"Zone {zname!r} has no volume elements.")

    # boundary faces: gather all face elements per face type
    faces = {ft: [b for b in elems.faces if b.face_type == ft] for ft in FaceType}
    f_conn = {ft: np.concatenate([b.conn for b in bl]) if bl else np.zeros((0, FACE_INFO[ft].n_nodes), np.int64)
              for ft, bl in faces.items()}
    f_ids = {ft: np.concatenate([b.ids for b in bl]) if bl else np.zeros(0, np.int64) for ft, bl in faces.items()}
    f_sec = {ft: np.concatenate([np.full(len(b.ids), b.section, dtype=object) for b in bl]) if bl
             else np.zeros(0, dtype=object) for ft, bl in faces.items()}

    bcs = _read_bcs(zone, families)
    if not any(len(v) for v in f_conn.values()) and bcs:
        # no face elements in the file: use the exterior faces of the volume mesh
        from rans_warp.mesh.topology import exterior_faces

        ext = exterior_faces(UnstructuredMesh(coords, cells))
        for ft in FaceType:
            f_conn[ft] = ext.faces[ft].astype(np.int64)
            f_ids[ft] = np.full(len(ext.faces[ft]), -1, dtype=np.int64)
            f_sec[ft] = np.full(len(ext.faces[ft]), "", dtype=object)

    marker_names: list[str] = []
    marker_bc: dict[str, str] = {}
    assigned = {ft: np.full(len(f_conn[ft]), -1, dtype=np.int64) for ft in FaceType}

    def marker_id(name: str, bc_type: str = "") -> int:
        if name not in marker_names:
            marker_names.append(name)
        if bc_type and not marker_bc.get(name):
            marker_bc[name] = bc_type
        return marker_names.index(name)

    n_conflicts = 0
    for bc in bcs:
        mid = marker_id(bc.marker, bc.bc_type)
        for ft in FaceType:
            if not len(f_conn[ft]):
                continue
            if bc.location in ("FaceCenter", "CellCenter", "EdgeCenter"):
                order = np.argsort(f_ids[ft])
                pos = np.searchsorted(f_ids[ft][order], bc.points)
                pos = np.minimum(pos, len(order) - 1)
                hit = f_ids[ft][order][pos] == bc.points
                sel = order[pos[hit]]
            elif bc.location == "Vertex":
                in_set = np.zeros(len(coords) + 1, dtype=bool)
                in_set[bc.points[(bc.points >= 1) & (bc.points <= len(coords))] - 1] = True
                sel = np.nonzero(np.all(in_set[f_conn[ft]], axis=1))[0]
            else:
                raise CGNSError(f"BC {bc.name!r}: GridLocation {bc.location!r} is not supported.")
            n_conflicts += int(np.sum(assigned[ft][sel] >= 0))
            free = sel[assigned[ft][sel] < 0]
            assigned[ft][free] = mid
    if n_conflicts:
        warnings.warn(f"Zone {zname!r}: {n_conflicts} boundary faces belong to several BCs; first one kept.",
                      stacklevel=3)

    # faces not referenced by any BC: marker named after their section
    for ft in FaceType:
        un = assigned[ft] < 0
        for sec_name in dict.fromkeys(f_sec[ft][un].tolist()):
            if sec_name == "":
                continue
            assigned[ft][un & (f_sec[ft] == sec_name)] = marker_id(sec_name)
        keep = assigned[ft] >= 0
        f_conn[ft], assigned[ft] = f_conn[ft][keep], assigned[ft][keep]

    markers = [Marker(n, marker_bc.get(n, "")) for n in marker_names]
    mesh = UnstructuredMesh(coords, cells, f_conn, assigned, markers)
    mesh.validate()
    return mesh


def read_cgns_hdf5(
    path: str | Path, base: str | None = None, merge_zones: bool = True, rel_tol: float = 1e-10
) -> UnstructuredMesh:
    """Read an unstructured CGNS/HDF5 file.

    Parameters
    ----------
    path : str or pathlib.Path
        CGNS file in HDF5 format.
    base : str, optional
        Name of the ``CGNSBase_t`` to read; by default the first base with
        cell dimension 3.
    merge_zones : bool, optional
        Fuse coincident nodes between zones (default ``True``).
    rel_tol : float, optional
        Relative tolerance for fusing nodes.

    Returns
    -------
    UnstructuredMesh
        The mesh, with markers from the boundary conditions.

    Raises
    ------
    CGNSError
        If the file holds no suitable base/zone or uses unsupported features.
    """
    with h5py.File(path, "r") as f:
        bases = _children(f, "CGNSBase_t")
        if base is not None:
            bases = [(n, g) for n, g in bases if n == base]
            if not bases:
                raise CGNSError(f"No CGNSBase_t named {base!r} in {path}.")
        chosen = None
        for name, g in bases:
            dims = _data(g)
            if dims is not None and int(dims.ravel()[0]) == 3:
                chosen = (name, g)
                break
        if chosen is None:
            raise CGNSError(f"No 3-D CGNSBase_t found in {path}.")
        _, bnode = chosen
        families = _read_families(bnode)
        zones = [_read_zone(zn, z, families) for zn, z in _children(bnode, "Zone_t")]
    if not zones:
        raise CGNSError(f"Base {chosen[0]!r} in {path} has no zones.")
    return merge_meshes(zones, merge_nodes=merge_zones, rel_tol=rel_tol)
