"""Binary mesh and solution files of the GMF library (``.meshb`` and ``.solb``), as refine and Tucanos use them.

A file is a list of blocks after the header ``(1, version)``: a keyword, the position of the next block in the file and the data.
Read and written here are

* ``.meshb``: vertices, triangles and quadrilaterals with a surface number, tetrahedra, pyramids, prisms and hexahedra;
* ``.solb``: values at the vertices (scalars, vectors, symmetric matrices).

Other blocks (edges, corners, parameters on a geometry) are skipped. Versions 2 to 4 are read, all with 64-bit reals: version 3
has 64-bit positions, version 4 also 64-bit integers. Version 2 is written, version 3 above 2 GiB. The surface numbers are the
marker numbers from 1; the names go to a ``.mapbc`` file next to the mesh, as for UGRID files (:mod:`rans_warp.io.ugrid`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from rans_warp.io.ugrid import markers_from_ids, read_mapbc, write_mapbc
from rans_warp.mesh.elements import CELL_INFO, CellType, FaceType
from rans_warp.mesh.mesh import UnstructuredMesh

__all__ = ["MeshbError", "read_meshb", "read_solb", "write_meshb", "write_solb"]

_DIMENSION, _VERTICES, _END, _SOLUTION = 3, 4, 54, 62
_FACES = {6: FaceType.TRI, 7: FaceType.QUAD}
_CELLS = {8: CellType.TET, 49: CellType.PYR, 9: CellType.PRISM, 10: CellType.HEX}
#: Values per entry of the solution types: scalar, vector, symmetric matrix (3-D).
_SIZES = {1: 1, 2: 3, 3: 6}


class MeshbError(ValueError):
    """Raised for invalid or unsupported ``.meshb`` and ``.solb`` content."""


def _blocks(path: Path) -> tuple[bytes, str, dict[int, int]]:
    """The file, the type of its integers and the position of the data of every keyword."""
    raw = path.read_bytes()
    if len(raw) < 8:
        raise MeshbError(f"{path}: not a .meshb or .solb file.")
    code, version = np.frombuffer(raw, "<i4", 2)
    if code != 1 or version not in (2, 3, 4):
        raise MeshbError(f"{path}: byte order or version not supported (code {code}, version {version}).")
    pos_type, int_type = "<i4" if version == 2 else "<i8", "<i8" if version == 4 else "<i4"
    at, out = 8, {}
    head = 4 + np.dtype(pos_type).itemsize
    while at + head <= len(raw):
        key = int(np.frombuffer(raw, "<i4", 1, at)[0])
        if key == _END:
            return raw, int_type, out
        out[key] = at + head
        following = int(np.frombuffer(raw, pos_type, 1, at + 4)[0])
        if following <= at:
            break
        at = following
    raise MeshbError(f"{path}: the end of the file is missing.")


def _table(raw: bytes, at: int, n: int, record: np.dtype, path: Path) -> np.ndarray:
    if at + n * record.itemsize > len(raw):
        raise MeshbError(f"{path}: the file is shorter than its counts say.")
    return np.frombuffer(raw, record, n, at)


def read_meshb(path: str | Path, mapbc: str | Path | None = None) -> UnstructuredMesh:
    """Read a ``.meshb`` file.

    Parameters
    ----------
    path : str or pathlib.Path
        The file.
    mapbc : str or pathlib.Path, optional
        Names of the surfaces (default: ``<name>.mapbc`` next to the file, if there is one).

    Returns
    -------
    UnstructuredMesh
        The mesh; markers without a name are called by their surface number.

    Raises
    ------
    MeshbError
        For a file that is not three-dimensional, has no vertices or is damaged.
    """
    path = Path(path)
    raw, itype, at = _blocks(path)
    isize = np.dtype(itype).itemsize
    if _DIMENSION not in at or int(np.frombuffer(raw, "<i4", 1, at[_DIMENSION])[0]) != 3:
        raise MeshbError(f"{path}: only three-dimensional meshes are supported.")
    if _VERTICES not in at:
        raise MeshbError(f"{path}: no vertices.")

    def count(key):
        return int(np.frombuffer(raw, itype, 1, at[key])[0])

    nodes = _table(raw, at[_VERTICES] + isize, count(_VERTICES), np.dtype([("x", "<f8", 3), ("ref", itype)]), path)

    def elements(key, nv):
        t = _table(raw, at[key] + isize, count(key), np.dtype([("v", itype, nv), ("ref", itype)]), path)
        return t["v"].astype(np.int32) - 1, t["ref"].astype(np.int64)

    faces, ids = {}, {}
    for key, ft in _FACES.items():
        n = 3 if ft == FaceType.TRI else 4
        faces[ft], ids[ft] = elements(key, n) if key in at else (np.zeros((0, n), np.int32), np.zeros(0, np.int64))
    cells = {ct: elements(key, CELL_INFO[ct].n_nodes)[0] for key, ct in _CELLS.items() if key in at and count(key)}
    if mapbc is None and path.with_suffix(".mapbc").is_file():
        mapbc = path.with_suffix(".mapbc")
    markers, index = markers_from_ids(np.concatenate([ids[ft] for ft in _FACES.values()]),
                                      {} if mapbc is None else read_mapbc(mapbc))
    n_tri = len(ids[FaceType.TRI])
    return UnstructuredMesh(nodes["x"].copy(), cells, faces, {FaceType.TRI: index[:n_tri], FaceType.QUAD: index[n_tri:]},
                            markers)


def _write(path: Path, blocks: list[tuple[int, list[np.ndarray]]]) -> None:
    """Write blocks of arrays; the position of the next block follows from their sizes."""
    size = sum(16 + sum(a.nbytes for a in arrays) for _, arrays in blocks)
    version, pos_type = (2, "<i4") if size < 2**31 - 64 else (3, "<i8")
    head = 4 + np.dtype(pos_type).itemsize
    with open(path, "wb") as f:
        np.array([1, version], "<i4").tofile(f)
        at = 8
        for key, arrays in blocks:
            at += head + sum(a.nbytes for a in arrays)
            np.array([key], "<i4").tofile(f)
            np.array([at], pos_type).tofile(f)
            for a in arrays:
                a.tofile(f)
        np.array([_END], "<i4").tofile(f)
        np.array([0], pos_type).tofile(f)


def _i4(*values) -> np.ndarray:
    return np.array(values, "<i4")


def write_meshb(path: str | Path, mesh: UnstructuredMesh) -> None:
    """Write a ``.meshb`` file and the ``.mapbc`` file with its marker names.

    Parameters
    ----------
    path : str or pathlib.Path
        Output file (overwritten, like ``<name>.mapbc`` next to it).
    mesh : UnstructuredMesh
        Mesh to write.
    """
    path = Path(path)
    nodes = np.zeros(mesh.n_nodes, dtype=[("x", "<f8", 3), ("ref", "<i4")])
    nodes["x"] = mesh.coords
    blocks = [(_DIMENSION, [_i4(3)]), (_VERTICES, [_i4(len(nodes)), nodes])]
    for table, conn, ref in ((_FACES, mesh.faces, mesh.face_markers), (_CELLS, mesh.cells, None)):
        for key, kind in table.items():
            v = conn.get(kind)
            if v is None or not len(v):
                continue
            r = np.zeros(len(v), "<i4") if ref is None else np.asarray(ref[kind], "<i4") + 1
            blocks.append((key, [_i4(len(v)), np.column_stack([v + 1, r]).astype("<i4")]))
    _write(path, blocks)
    write_mapbc(path.with_suffix(".mapbc"), mesh)


def read_solb(path: str | Path) -> np.ndarray:
    """Values at the vertices from a ``.solb`` file.

    Parameters
    ----------
    path : str or pathlib.Path
        The file.

    Returns
    -------
    numpy.ndarray
        ``(n_nodes, n_values)``: the entries of the file one after the other. A symmetric matrix takes six values in the order
        of the file: xx, xy, yy, xz, yz, zz.

    Raises
    ------
    MeshbError
        For a file without values at the vertices.
    """
    path = Path(path)
    raw, itype, at = _blocks(path)
    if _SOLUTION not in at:
        raise MeshbError(f"{path}: no values at the vertices.")
    isize = np.dtype(itype).itemsize
    n, n_types = (int(v) for v in np.frombuffer(raw, itype, 2, at[_SOLUTION]))
    types = np.frombuffer(raw, itype, n_types, at[_SOLUTION] + 2 * isize)
    width = sum(_SIZES[int(t)] for t in types)
    return _table(raw, at[_SOLUTION] + (2 + n_types) * isize, n * width, np.dtype("<f8"), path).reshape(n, width).copy()


def write_solb(path: str | Path, values: np.ndarray, matrix: bool = False) -> None:
    """Write values at the vertices to a ``.solb`` file.

    Parameters
    ----------
    path : str or pathlib.Path
        Output file.
    values : numpy.ndarray
        ``(n_nodes,)`` or ``(n_nodes, n_values)``.
    matrix : bool, optional
        The six columns are one symmetric matrix (see :func:`read_solb`) instead of six scalars.

    Raises
    ------
    MeshbError
        If ``matrix`` is given without six columns.
    """
    v = np.asarray(values, "<f8")
    v = v[:, None] if v.ndim == 1 else v
    if matrix and v.shape[1] != 6:
        raise MeshbError(f"a symmetric matrix has six values, got {v.shape[1]}")
    types = [3] if matrix else [1] * v.shape[1]
    _write(Path(path), [(_DIMENSION, [_i4(3)]), (_SOLUTION, [_i4(len(v), len(types), *types), np.ascontiguousarray(v)])])
