"""Reader and writer for the SU2 native (ASCII) mesh format.

Format summary (3-D)::

    NDIME= 3
    NELEM= <n>
    <vtk_type> <node> ... [<element index>]      (one line per cell)
    NPOIN= <n> [<n_domain>]
    <x> <y> <z> [<point index>]                  (one line per node)
    NMARK= <m>
    MARKER_TAG= <name>
    MARKER_ELEMS= <k>
    <vtk_type> <node> ...                        (one line per boundary face)
    ...

* Node indices are 0-based. Element types use VTK ids (tetra 10, hexahedron
  12, prism 13, pyramid 14; triangle 5, quadrilateral 9) and VTK node
  ordering, which for these linear cells equals the CGNS ordering used by
  ``rans_warp`` (no reordering is needed).
* Lines starting with ``%`` are comments; keywords may be written with or
  without a space after ``=``; sections may appear in any order.
* Multi-zone files (``NZONE=`` / ``IZONE=``) are read zone by zone and merged.
* SU2 markers carry no boundary-condition type: :attr:`Marker.bc_type` is empty.
* 2-D files (``NDIME= 2``) are extruded to one layer of cells if a ``width`` is given
  (:func:`rans_warp.mesh.extrude.extrude_plane_mesh`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from rans_warp.mesh.elements import CELL_INFO, FACE_INFO, CellType, FaceType, cell_type_from_vtk, face_type_from_vtk
from rans_warp.mesh.extrude import extrude_plane_mesh
from rans_warp.mesh.merge import merge_meshes
from rans_warp.mesh.mesh import Marker, UnstructuredMesh

__all__ = ["SU2Error", "read_su2", "write_su2"]

_NODE_COUNT = {3: 2, 5: 3, 9: 4, 10: 4, 12: 8, 13: 6, 14: 5}
_NODE_COUNT_LUT = np.zeros(16, dtype=np.int64)
for _t, _n in _NODE_COUNT.items():
    _NODE_COUNT_LUT[_t] = _n


class SU2Error(ValueError):
    """Raised for invalid or unsupported SU2 mesh content."""


def _keyword(line: str) -> tuple[str, str] | None:
    if "=" not in line:
        return None
    key, _, value = line.partition("=")
    return key.strip().upper(), value.strip()


class _Lines:
    """Iterator over the meaningful lines of an SU2 file."""

    def __init__(self, lines: list[str]):
        self.lines = lines
        self.i = 0

    def next_keyword(self) -> tuple[str, str] | None:
        while self.i < len(self.lines):
            line = self.lines[self.i].strip()
            self.i += 1
            if not line or line.startswith("%"):
                continue
            kw = _keyword(line)
            if kw is None:
                raise SU2Error(f"Line {self.i}: expected a keyword, got {line[:60]!r}")
            return kw
        return None

    def skip_data(self) -> None:
        """Skip the data lines (non-keyword lines) of a section we do not read."""
        while self.i < len(self.lines):
            line = self.lines[self.i].strip()
            if line and not line.startswith("%") and _keyword(line) is not None:
                return
            self.i += 1

    def block(self, n: int, what: str) -> list[str]:
        out = []
        while len(out) < n:
            if self.i >= len(self.lines):
                raise SU2Error(f"Unexpected end of file while reading {what} ({len(out)} of {n} lines).")
            line = self.lines[self.i]
            self.i += 1
            s = line.strip()
            if s and not s.startswith("%"):
                out.append(s)
        return out


def _parse_elements(lines: list[str], what: str) -> dict[int, np.ndarray]:
    """Parse element lines into {vtk_type: connectivity (n, nn)}."""
    if not lines:
        return {}
    types = np.fromiter((int(l.split(None, 1)[0]) for l in lines), dtype=np.int64, count=len(lines))
    tokens = np.fromstring("\n".join(lines), dtype=np.int64, sep=" ")
    unknown = set(np.unique(types).tolist()) - set(_NODE_COUNT)
    if unknown:
        raise SU2Error(f"{what}: unsupported element type(s) {sorted(unknown)}.")
    nn = _NODE_COUNT_LUT[types]
    extra = tokens.size - int(np.sum(nn + 1))
    if extra not in (0, len(lines)):
        raise SU2Error(f"{what}: inconsistent number of entries per line.")
    per_line = nn + 1 + (1 if extra else 0)
    starts = np.concatenate([[0], np.cumsum(per_line)[:-1]])
    out = {}
    for t in np.unique(types):
        sel = types == t
        k = _NODE_COUNT[int(t)]
        idx = starts[sel][:, None] + 1 + np.arange(k)[None, :]
        out[int(t)] = tokens[idx]
    return out


def _read_zone(lines: _Lines, stop_at_izone: bool, width: float | None = None) -> tuple[UnstructuredMesh | None, bool]:
    ndime = None
    plane: dict[int, list[np.ndarray]] = {5: [], 9: []}  # triangles and quadrilaterals of a 2-D file
    edges: dict[str, np.ndarray] = {}
    cells: dict[CellType, list[np.ndarray]] = {}
    coords = None
    faces: dict[FaceType, list[np.ndarray]] = {}
    marks: dict[FaceType, list[np.ndarray]] = {}
    markers: list[Marker] = []
    more_zones = False
    while True:
        save = lines.i
        kw = lines.next_keyword()
        if kw is None:
            break
        key, value = kw
        if key == "IZONE" and stop_at_izone and (ndime is not None or coords is not None):
            lines.i = save
            more_zones = True
            break
        if key in ("NZONE", "IZONE"):
            continue
        if key == "NDIME":
            ndime = int(value.split()[0])
            if ndime not in (2, 3):
                raise SU2Error(f"NDIME= {ndime} is not supported.")
            if ndime == 2 and width is None:
                raise SU2Error("This is a 2-D mesh (NDIME= 2). Give a width to extrude it to one layer of cells: "
                               "rans-warp convert INPUT OUTPUT --width W")
        elif key == "NELEM":
            n = int(value.split()[0])
            for t, conn in _parse_elements(lines.block(n, "NELEM"), "NELEM").items():
                if ndime == 2:
                    if t not in plane:
                        raise SU2Error(f"NELEM: element type {t} is not a 2-D cell.")
                    plane[t].append(conn)
                    continue
                ct = cell_type_from_vtk(t)
                if ct is None:
                    raise SU2Error(f"NELEM: element type {t} is not a 3-D cell.")
                cells.setdefault(ct, []).append(conn)
        elif key == "NPOIN":
            n = int(value.split()[0])
            data = np.fromstring("\n".join(lines.block(n, "NPOIN")), dtype=np.float64, sep=" ")
            if n == 0 or data.size % n:
                raise SU2Error("NPOIN: inconsistent number of entries per line.")
            per = data.size // n
            dim = ndime or 3
            if per < dim:
                raise SU2Error(f"NPOIN: expected at least {dim} coordinates per point.")
            coords = data.reshape(n, per)[:, :dim]
        elif key == "NMARK":
            for _ in range(int(value.split()[0])):
                kw_tag = lines.next_keyword()
                kw_n = lines.next_keyword()
                if kw_tag is None or kw_tag[0] != "MARKER_TAG" or kw_n is None or kw_n[0] != "MARKER_ELEMS":
                    raise SU2Error("NMARK: expected MARKER_TAG= and MARKER_ELEMS= lines.")
                name, k = kw_tag[1], int(kw_n[1].split()[0])
                if ndime == 2:
                    found = _parse_elements(lines.block(k, f"marker {name!r}"), f"marker {name!r}")
                    if set(found) - {3}:
                        raise SU2Error(f"Marker {name!r}: the faces of a 2-D mesh must be lines (type 3).")
                    edges[name] = found.get(3, np.zeros((0, 2), dtype=np.int64))
                    continue
                mid = len(markers)
                markers.append(Marker(name))
                for t, conn in _parse_elements(lines.block(k, f"marker {name!r}"), f"marker {name!r}").items():
                    ft = face_type_from_vtk(t)
                    if ft is None:
                        raise SU2Error(f"Marker {name!r}: element type {t} is not a surface face.")
                    faces.setdefault(ft, []).append(conn)
                    marks.setdefault(ft, []).append(np.full(len(conn), mid))
        else:
            # sections we do not need (e.g. NPERIODIC/PERIODIC_INDEX, FFD_* boxes):
            # skip the keyword and its data lines
            lines.skip_data()
    if coords is None and not cells and not any(plane.values()):
        return None, more_zones
    if coords is None:
        raise SU2Error("No NPOIN section found.")
    if ndime == 2:
        tri, quad = (np.concatenate(v) if v else np.zeros((0, k), dtype=np.int64) for k, v in ((3, plane[5]), (4, plane[9])))
        return extrude_plane_mesh(coords, tri, quad, edges, width), more_zones
    mesh = UnstructuredMesh(
        coords,
        {ct: np.concatenate(v) for ct, v in cells.items()},
        {ft: np.concatenate(v) for ft, v in faces.items()},
        {ft: np.concatenate(v) for ft, v in marks.items()},
        markers,
    )
    mesh.validate()
    return mesh, more_zones


def read_su2(path: str | Path, merge_zones: bool = True, rel_tol: float = 1e-10, width: float | None = None
             ) -> UnstructuredMesh:
    """Read a mesh in SU2 native ASCII format.

    Parameters
    ----------
    path : str or pathlib.Path
        ``.su2`` file.
    merge_zones : bool, optional
        For multi-zone files, fuse coincident nodes between zones (default
        ``True``).
    rel_tol : float, optional
        Relative tolerance for fusing nodes.
    width : float, optional
        Span of the layer of cells a 2-D file is extruded to (needed for 2-D files, ignored for 3-D ones).

    Returns
    -------
    UnstructuredMesh
        The mesh with one marker per ``MARKER_TAG``.

    Raises
    ------
    SU2Error
        For malformed files, unsupported element types, or a 2-D file without ``width``.
    """
    with open(path) as f:
        lines = _Lines(f.read().splitlines())
    zones = []
    while True:
        mesh, more = _read_zone(lines, stop_at_izone=True, width=width)
        if mesh is not None:
            zones.append(mesh)
        if not more:
            break
    if not zones:
        raise SU2Error(f"{path}: no mesh found.")
    return merge_meshes(zones, merge_nodes=merge_zones, rel_tol=rel_tol)


def write_su2(path: str | Path, mesh: UnstructuredMesh) -> None:
    """Write a mesh in SU2 native ASCII format.

    Element and point lines carry their index as the last entry, as SU2
    itself writes them.

    Parameters
    ----------
    path : str or pathlib.Path
        Output file (overwritten).
    mesh : UnstructuredMesh
        Mesh to write.
    """
    with open(path, "w") as f:
        f.write("%\n% Written by rans_warp\n%\nNDIME= 3\n")
        f.write(f"NELEM= {mesh.n_cells}\n")
        idx = 0
        for ct in CellType:
            if ct not in mesh.cells:
                continue
            c = mesh.cells[ct]
            block = np.concatenate(
                [np.full((len(c), 1), CELL_INFO[ct].vtk_id), c, np.arange(idx, idx + len(c))[:, None]], axis=1
            )
            np.savetxt(f, block, fmt="%d", delimiter=" ")
            idx += len(c)
        f.write(f"NPOIN= {mesh.n_nodes}\n")
        pts = np.concatenate([mesh.coords, np.arange(mesh.n_nodes)[:, None]], axis=1)
        np.savetxt(f, pts, fmt=["%.17g", "%.17g", "%.17g", "%d"], delimiter=" ")
        f.write(f"NMARK= {len(mesh.markers)}\n")
        for mi, mk in enumerate(mesh.markers):
            parts = []
            for ft in FaceType:
                sel = mesh.face_markers[ft] == mi
                fc = mesh.faces[ft][sel]
                if len(fc):
                    parts.append((ft, fc))
            f.write(f"MARKER_TAG= {mk.name}\nMARKER_ELEMS= {sum(len(p[1]) for p in parts)}\n")
            for ft, fc in parts:
                block = np.concatenate([np.full((len(fc), 1), FACE_INFO[ft].vtk_id), fc], axis=1)
                np.savetxt(f, block, fmt="%d", delimiter=" ")
