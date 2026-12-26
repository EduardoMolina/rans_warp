"""Reader and writer for AFLR3/UGRID volume meshes (``.ugrid``) and FUN3D ``.mapbc`` files.

The part of the file name before ``.ugrid`` gives the storage
(``grid.lb8.ugrid`` is little-endian, 64-bit reals):

========  ==================================================================
suffix    storage
========  ==================================================================
(none)    ASCII, free format
``b8``    C binary, big-endian, float64 coordinates, int32 integers
``b4``    C binary, big-endian, float32, int32
``b8l``   C binary, big-endian, float64, int64
``r8``    Fortran unformatted, big-endian, float64, int32
``r4``    Fortran unformatted, big-endian, float32, int32
========  ==================================================================

and the same names with a leading ``l`` (``lb8``, ``lb4``, ``lb8l``, ``lr8``,
``lr4``) for little-endian files. The size of a binary file is checked against
its header, so a wrong suffix is an error and not a garbled mesh.

Contents, in this order: the seven counts (nodes, boundary triangles, boundary
quadrilaterals, tetrahedra, pyramids, prisms, hexahedra), the coordinates, the
triangles, the quadrilaterals, the surface ID of every triangle and
quadrilateral, and the four cell types. Node numbers are 1-based. Anything
after the hexahedra (optional volume data) is ignored.

* Node ordering equals the CGNS ordering used by ``rans_warp`` except for
  pyramids: a UGRID pyramid is a prism with nodes 3 and 6 collapsed, so its
  apex is the third node and its base is ``1 4 5 2``.
* UGRID boundary faces usually point into the domain;
  :func:`~rans_warp.io.mesh_io.read_mesh` turns them outward.

Surface IDs become markers. With a ``.mapbc`` file, whose lines are ``<surface
ID> <boundary-condition number> <family name>`` after a first line with their
number, a marker carries the family name and :attr:`Marker.bc_type` is the CGNS
type that corresponds to the FUN3D number (:data:`MAPBC_TYPES`; empty for the
others). Surfaces with the same family and number are merged into one marker.
Without a ``.mapbc`` entry, the marker is named after the surface ID (``"3"``).
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

from rans_warp.mesh.elements import CELL_INFO, CellType, FaceType
from rans_warp.mesh.mesh import Marker, UnstructuredMesh

__all__ = ["MAPBC_TYPES", "UGRIDError", "find_mapbc", "markers_from_ids", "read_mapbc", "read_ugrid", "write_mapbc",
           "write_ugrid"]

#: FUN3D boundary-condition numbers with a CGNS ``BCType_t`` equivalent.
MAPBC_TYPES = {
    3000: "BCWallInviscid",  # tangency
    4000: "BCWallViscous",  # no-slip wall
    5000: "BCFarfield",  # Riemann invariants
    5050: "BCFarfield",  # free stream
    6661: "BCSymmetryPlane",  # x, y, z symmetry
    6662: "BCSymmetryPlane",
    6663: "BCSymmetryPlane",
}

# suffix -> (real type, integer type, Fortran records)
_STORAGE = {
    "b8": (">f8", ">i4", False),
    "b4": (">f4", ">i4", False),
    "b8l": (">f8", ">i8", False),
    "r8": (">f8", ">i4", True),
    "r4": (">f4", ">i4", True),
}
_STORAGE |= {"l" + k: (r.replace(">", "<"), i.replace(">", "<"), f) for k, (r, i, f) in _STORAGE.items()}

_CELLS = (CellType.TET, CellType.PYR, CellType.PRISM, CellType.HEX)
_PYR_ORDER = [0, 3, 4, 1, 2]  # UGRID -> CGNS; it is its own inverse


class UGRIDError(ValueError):
    """Raised for invalid or unsupported UGRID or ``.mapbc`` content."""


def _storage(path: Path) -> tuple[str, str | None]:
    """File name without ``.ugrid`` and storage suffix, and the storage suffix (``None``: ASCII)."""
    stem = path.name[: -len(".ugrid")] if path.name.lower().endswith(".ugrid") else path.name
    base, dot, suffix = stem.rpartition(".")
    if dot and suffix.lower() in _STORAGE:
        return base, suffix.lower()
    return stem, None


def find_mapbc(path: str | Path) -> Path | None:
    """The ``.mapbc`` file next to a UGRID file.

    Parameters
    ----------
    path : str or pathlib.Path
        UGRID file, e.g. ``wing.lb8.ugrid``.

    Returns
    -------
    pathlib.Path or None
        ``wing.mapbc`` or ``wing.lb8.mapbc``, whichever exists first.
    """
    path = Path(path)
    base, suffix = _storage(path)
    names = [f"{base}.mapbc"] + ([f"{base}.{suffix}.mapbc"] if suffix else [])
    return next((path.with_name(n) for n in names if path.with_name(n).is_file()), None)


def read_mapbc(path: str | Path) -> dict[int, tuple[int, str]]:
    """Read a FUN3D ``.mapbc`` file.

    Parameters
    ----------
    path : str or pathlib.Path
        The file. Blank lines and text after ``!`` or ``#`` are ignored.

    Returns
    -------
    dict of int to (int, str)
        Boundary-condition number and family name per surface ID (the name is
        the surface ID when the line has none).

    Raises
    ------
    UGRIDError
        For malformed lines, repeated surface IDs or missing entries.
    """
    path = Path(path)
    lines = [ln for ln in (raw.split("!")[0].split("#")[0].split() for raw in path.read_text().splitlines()) if ln]
    try:
        n = int(lines[0][0])
        rows = [(int(ln[0]), int(ln[1]), " ".join(ln[2:]).strip("'\"") or ln[0]) for ln in lines[1:n + 1]]
    except (IndexError, ValueError) as exc:
        raise UGRIDError(f"{path}: expected a count, then '<surface ID> <bc number> <name>' lines.") from exc
    if len(rows) != n:
        raise UGRIDError(f"{path}: {len(rows)} entries, the first line announces {n}.")
    out = {tag: (bc, name) for tag, bc, name in rows}
    if len(out) != n:
        raise UGRIDError(f"{path}: repeated surface IDs.")
    return out


def markers_from_ids(ids: np.ndarray, mapbc: dict[int, tuple[int, str]]) -> tuple[list[Marker], np.ndarray]:
    """Markers of the surface IDs in use.

    Parameters
    ----------
    ids : numpy.ndarray
        Surface ID of every boundary face.
    mapbc : dict of int to (int, str)
        Boundary-condition number and name per surface ID (:func:`read_mapbc`); an ID without an entry is its own name.

    Returns
    -------
    markers : list of Marker
        One marker per name and condition.
    index : numpy.ndarray
        ``int32`` index in ``markers`` of every face.

    Raises
    ------
    UGRIDError
        If two markers would get the same name.
    """
    tags, inverse = np.unique(ids, return_inverse=True)
    keys = [mapbc.get(int(t), (None, str(t))) for t in tags]  # (bc number, name)
    unique = list(dict.fromkeys(keys))
    names = [name for _, name in unique]
    markers = [
        # a family with several conditions: keep them apart
        Marker(f"{name}_{bc}" if names.count(name) > 1 else name, MAPBC_TYPES.get(bc, ""))
        for bc, name in unique
    ]
    if len({m.name for m in markers}) != len(markers):
        raise UGRIDError(f"Ambiguous marker names: {sorted(m.name for m in markers)}.")
    index = np.array([unique.index(k) for k in keys], dtype=np.int32)
    return markers, index[inverse.reshape(-1)] if len(tags) else np.zeros(0, dtype=np.int32)


def _expected_items(n: np.ndarray) -> tuple[int, int]:
    """Number of reals and of integers after the header."""
    nodes, tri, quad, tet, pyr, prism, hexa = (int(v) for v in n)
    return 3 * nodes, 4 * tri + 5 * quad + 4 * tet + 5 * pyr + 6 * prism + 8 * hexa


def _open_binary(path: Path, suffix: str):
    """Counts and a function reading the next ``count`` items, for a binary file."""
    real, integer, fortran = _STORAGE[suffix]
    rdt, idt = np.dtype(real), np.dtype(integer)
    size = path.stat().st_size
    mark = 4 if fortran else 0
    counts = np.fromfile(path, dtype=idt, count=7, offset=mark)
    ok = len(counts) == 7 and counts[0] > 0 and np.all(counts >= 0)
    if ok:
        n_real, n_int = _expected_items(counts)
        body = n_real * rdt.itemsize + n_int * idt.itemsize
        ok = size >= 4 * mark + 7 * idt.itemsize + body
        if ok and fortran:
            head = np.fromfile(path, dtype=idt, count=1)
            record = np.fromfile(path, dtype=idt, count=1, offset=3 * mark - 4 + 28)
            ok = head[0] == 28 and record[0] >= body
    if not ok:
        raise UGRIDError(
            f"{path}: the size of the file ({size} bytes) or its header does not fit the {suffix!r} storage given by "
            "the file name (truncated file, wrong suffix, or Fortran records over 2 GiB, which are not supported)."
        )
    offset = 3 * mark + 7 * idt.itemsize

    def read(count: int, is_real: bool) -> np.ndarray:
        nonlocal offset
        dt = rdt if is_real else idt
        data = np.fromfile(path, dtype=dt, count=count, offset=offset)
        offset += count * dt.itemsize
        return data.astype(np.float64 if is_real else np.int64 if dt.itemsize == 8 else np.int32, copy=False)

    return counts, read


def _open_ascii(path: Path):
    """The same for an ASCII file."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # numpy: text that is not a number ends the data
        data = np.fromfile(path, dtype=np.float64, sep=" ")
    counts = data[:7].astype(np.int64) if len(data) >= 7 else np.zeros(7, dtype=np.int64)
    if counts[0] <= 0 or np.any(counts < 0) or len(data) < 7 + sum(_expected_items(counts)):
        raise UGRIDError(f"{path}: not an ASCII UGRID file, or truncated (binary files are named e.g. "
                         "grid.b8.ugrid or grid.lb8.ugrid).")
    pos = 7

    def read(count: int, is_real: bool) -> np.ndarray:
        nonlocal pos
        out = data[pos:pos + count]
        pos += count
        return out if is_real else out.astype(np.int64)

    return counts, read


def read_ugrid(path: str | Path, mapbc: str | Path | None = None) -> UnstructuredMesh:
    """Read an AFLR3/UGRID volume mesh.

    Parameters
    ----------
    path : str or pathlib.Path
        ``.ugrid`` file; its name gives the storage (see the module description).
    mapbc : str or pathlib.Path, optional
        FUN3D ``.mapbc`` file with the marker names (default:
        :func:`find_mapbc`).

    Returns
    -------
    UnstructuredMesh
        The mesh, one marker per family (or per surface ID).

    Raises
    ------
    UGRIDError
        For malformed files or a storage that does not match the file name.
    """
    path = Path(path)
    _, suffix = _storage(path)
    counts, read = _open_ascii(path) if suffix is None else _open_binary(path, suffix)
    n_nodes, n_tri, n_quad = (int(v) for v in counts[:3])
    if n_nodes >= np.iinfo(np.int32).max:
        raise UGRIDError(f"{path}: {n_nodes} nodes are too many for 32-bit indices.")

    def connectivity(n: int, k: int) -> np.ndarray:
        conn = read(n * k, False).reshape(n, k)
        if n and (conn.min() < 1 or conn.max() > n_nodes):
            raise UGRIDError(f"{path}: connectivity refers to missing nodes.")
        conn = conn.astype(np.int32, copy=False)
        conn -= 1
        return conn

    coords = read(3 * n_nodes, True).reshape(n_nodes, 3)
    faces = {FaceType.TRI: connectivity(n_tri, 3), FaceType.QUAD: connectivity(n_quad, 4)}
    ids = read(n_tri + n_quad, False)
    cells = {}
    for ct, n in zip(_CELLS, counts[3:]):
        conn = connectivity(int(n), CELL_INFO[ct].n_nodes)
        cells[ct] = conn[:, _PYR_ORDER] if ct == CellType.PYR else conn

    mapbc = find_mapbc(path) if mapbc is None else Path(mapbc)
    markers, index = markers_from_ids(ids, {} if mapbc is None else read_mapbc(mapbc))
    mesh = UnstructuredMesh(coords, cells, faces, {FaceType.TRI: index[:n_tri], FaceType.QUAD: index[n_tri:]},
                            markers)
    mesh.validate()
    return mesh


def write_ugrid(path: str | Path, mesh: UnstructuredMesh) -> None:
    """Write a UGRID file and the ``.mapbc`` file with its marker names.

    Surface IDs are the marker numbers from 1. Markers whose
    :attr:`Marker.bc_type` has no entry in :data:`MAPBC_TYPES` get the
    boundary-condition number 0, which the reader leaves without a type.

    Parameters
    ----------
    path : str or pathlib.Path
        Output file (overwritten, like ``<name>.mapbc`` next to it); its name
        gives the storage.
    mesh : UnstructuredMesh
        Mesh to write.

    Raises
    ------
    UGRIDError
        If a Fortran record would exceed 2 GiB.
    """
    path = Path(path)
    base, suffix = _storage(path)
    faces = [mesh.faces[ft] for ft in FaceType]
    empty = {ct: np.zeros((0, CELL_INFO[ct].n_nodes), dtype=np.int32) for ct in _CELLS}
    cells = [mesh.cells.get(ct, empty[ct]) for ct in _CELLS]
    cells[1] = cells[1][:, _PYR_ORDER]
    counts = np.array([mesh.n_nodes, *map(len, faces), *map(len, cells)], dtype=np.int64)
    ids = np.concatenate([mesh.face_markers[ft] for ft in FaceType])
    if suffix is None:
        with open(path, "w") as f:
            f.write(" ".join(str(n) for n in counts) + "\n")
            np.savetxt(f, mesh.coords, fmt="%.17g")
            for conn in (*faces, ids[:, None], *cells):
                np.savetxt(f, conn + 1, fmt="%d")
    else:
        real, integer, fortran = _STORAGE[suffix]
        n_real, n_int = _expected_items(counts)
        body = n_real * np.dtype(real).itemsize + n_int * np.dtype(integer).itemsize
        if fortran and body > np.iinfo(np.int32).max:
            raise UGRIDError(f"{path}: Fortran records over 2 GiB are not supported; use a C binary suffix (lb8).")
        with open(path, "wb") as f:

            def mark(n):
                if fortran:
                    np.array([n], dtype=integer).tofile(f)

            mark(28)
            counts.astype(integer).tofile(f)
            mark(28)
            mark(body)
            mesh.coords.astype(real).tofile(f)
            for conn in (*faces, ids, *cells):
                (conn + 1).astype(integer).tofile(f)
            mark(body)
    write_mapbc(path.with_name(f"{base}.mapbc"), mesh)


def write_mapbc(path: str | Path, mesh: UnstructuredMesh) -> None:
    """Write the ``.mapbc`` file of a mesh: number, boundary-condition number and name of every marker.

    Parameters
    ----------
    path : str or pathlib.Path
        Output file (overwritten).
    mesh : UnstructuredMesh
        The mesh.
    """
    codes = {}
    for code, name in MAPBC_TYPES.items():
        codes.setdefault(name, code)
    codes["BCWallViscousHeatFlux"] = codes["BCWall"] = codes["BCWallViscous"]
    # the direction of a symmetry plane: the axis its nodes do not extend along
    with open(path, "w") as f:
        f.write(f"{len(mesh.markers)}\n")
        for i, m in enumerate(mesh.markers):
            code = codes.get(m.bc_type, 0)
            if m.bc_type == "BCSymmetryPlane" and mesh.marker_face_counts()[m.name]:
                code = 6661 + int(np.argmin(np.ptp(mesh.coords[mesh.boundary_nodes([m.name])], axis=0)))
            f.write(f"{i + 1} {code} {m.name}\n")
