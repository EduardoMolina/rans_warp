"""Conversion of meshes and nodal fields to PyVista/VTK objects and files.

* Volume: :class:`pyvista.UnstructuredGrid` with native VTK tetra, pyramid,
  wedge and hexahedron cells, written as ``.vtu``.
* Boundary: :class:`pyvista.PolyData` of the boundary faces with a
  ``marker`` cell array (marker names in the field data), written as ``.vtp``.
* Time series: ``.pvd`` collection files (:class:`PvdWriter`).

The node ordering of the linear CGNS cells used by ``rans_warp`` equals the
VTK ordering, so connectivity is passed through unchanged. Cells appear in the
VTK grid grouped by type in :class:`~rans_warp.mesh.elements.CellType` order
(tetrahedra, pyramids, prisms, hexahedra); cell data must follow that order.
"""

from __future__ import annotations

import os
from pathlib import Path
from xml.sax.saxutils import quoteattr

import numpy as np
import pyvista as pv

from rans_warp.mesh.elements import CELL_INFO, FACE_INFO, CellType, FaceType, cell_type_from_vtk
from rans_warp.mesh.mesh import UnstructuredMesh

__all__ = [
    "PvdWriter",
    "boundary_to_pyvista",
    "from_pyvista",
    "to_pyvista",
    "write_boundary",
    "write_volume",
]


def _attach(target, data: dict | None, where: str):
    if not data:
        return
    store = target.point_data if where == "point" else target.cell_data
    for name, values in data.items():
        store[name] = np.asarray(values)


def to_pyvista(
    mesh: UnstructuredMesh, point_data: dict | None = None, cell_data: dict | None = None
) -> pv.UnstructuredGrid:
    """Build a PyVista unstructured grid from a mesh.

    Parameters
    ----------
    mesh : UnstructuredMesh
        Mesh to convert.
    point_data : dict of str to array_like, optional
        Nodal fields, first dimension ``n_nodes``.
    cell_data : dict of str to array_like, optional
        Cell fields in :class:`CellType` order, first dimension ``n_cells``.

    Returns
    -------
    pyvista.UnstructuredGrid
        Grid with a ``cell_type`` cell array (:class:`CellType` values).
    """
    cells = {CELL_INFO[ct].vtk_id: mesh.cells[ct] for ct in CellType if ct in mesh.cells}
    grid = pv.UnstructuredGrid(cells, mesh.coords) if cells else pv.UnstructuredGrid()
    if cells:
        grid.cell_data["cell_type"] = np.concatenate(
            [np.full(len(mesh.cells[ct]), int(ct), dtype=np.int8) for ct in CellType if ct in mesh.cells]
        )
    _attach(grid, point_data, "point")
    _attach(grid, cell_data, "cell")
    return grid


def boundary_to_pyvista(
    mesh: UnstructuredMesh, point_data: dict | None = None, markers: list[str] | None = None
) -> pv.PolyData:
    """Build a PyVista surface of the boundary faces.

    Only nodes used by the selected faces are kept; their indices in the
    volume mesh are stored in the ``node_id`` point array.

    Parameters
    ----------
    mesh : UnstructuredMesh
        Mesh with boundary faces.
    point_data : dict of str to array_like, optional
        Nodal fields of the volume mesh (first dimension ``n_nodes``); they
        are restricted to the surface nodes.
    markers : list of str, optional
        Marker names to include (default: all).

    Returns
    -------
    pyvista.PolyData
        Surface with ``marker`` cell data and ``marker_names`` field data.
    """
    ids = None if markers is None else {mesh.marker_index(m) for m in markers}
    face_lists, marker_ids = [], []
    for ft in FaceType:
        f, m = mesh.faces[ft], mesh.face_markers[ft]
        if ids is not None:
            sel = np.isin(m, list(ids))
            f, m = f[sel], m[sel]
        if len(f):
            face_lists.append(f)
            marker_ids.append(m)
    if not face_lists:
        return pv.PolyData()
    used = np.unique(np.concatenate([f.ravel() for f in face_lists]))
    remap = np.full(mesh.n_nodes, -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    flat = np.concatenate(
        [np.concatenate([np.full((len(f), 1), f.shape[1]), remap[f]], axis=1).ravel() for f in face_lists]
    )
    surf = pv.PolyData(mesh.coords[used], faces=flat)
    surf.cell_data["marker"] = np.concatenate(marker_ids).astype(np.int32)
    surf.point_data["node_id"] = used.astype(np.int64)
    surf.field_data["marker_names"] = np.array([mk.name for mk in mesh.markers])
    if point_data:
        for name, values in point_data.items():
            surf.point_data[name] = np.asarray(values)[used]
    return surf


def write_volume(path: str | Path, mesh: UnstructuredMesh, point_data=None, cell_data=None, binary=True) -> Path:
    """Write the volume mesh and fields to a VTK ``.vtu`` file.

    Parameters
    ----------
    path : str or pathlib.Path
        Output path (``.vtu``).
    mesh : UnstructuredMesh
        Mesh.
    point_data, cell_data : dict, optional
        Fields, see :func:`to_pyvista`.
    binary : bool, optional
        Binary (default) or ASCII VTK XML.

    Returns
    -------
    pathlib.Path
        The written file.
    """
    path = Path(path)
    to_pyvista(mesh, point_data, cell_data).save(path, binary=binary)
    return path


def write_boundary(path: str | Path, mesh: UnstructuredMesh, point_data=None, markers=None, binary=True) -> Path:
    """Write the boundary surface and fields to a VTK ``.vtp`` file.

    Parameters
    ----------
    path : str or pathlib.Path
        Output path (``.vtp``).
    mesh : UnstructuredMesh
        Mesh with boundary faces.
    point_data : dict, optional
        Nodal fields of the volume mesh.
    markers : list of str, optional
        Marker names to include (default: all).
    binary : bool, optional
        Binary (default) or ASCII VTK XML.

    Returns
    -------
    pathlib.Path
        The written file.
    """
    path = Path(path)
    boundary_to_pyvista(mesh, point_data, markers).save(path, binary=binary)
    return path


def from_pyvista(grid: pv.UnstructuredGrid) -> UnstructuredMesh:
    """Build a mesh (without boundary markers) from a PyVista unstructured grid.

    Parameters
    ----------
    grid : pyvista.UnstructuredGrid
        Grid with tetra, pyramid, wedge and/or hexahedron cells.

    Returns
    -------
    UnstructuredMesh
        Mesh with the grid's 3-D cells; other cell types are ignored.

    Raises
    ------
    ValueError
        If the grid contains no supported 3-D cell.
    """
    cells = {}
    for vtk_id, conn in grid.cells_dict.items():
        ct = cell_type_from_vtk(vtk_id)
        if ct is not None:
            cells[ct] = np.asarray(conn)
    if not cells:
        raise ValueError("The grid contains no tetra, pyramid, wedge or hexahedron cells.")
    return UnstructuredMesh(np.asarray(grid.points, dtype=np.float64), cells)


class PvdWriter:
    """Writer of a ``.pvd`` collection that lists time-stamped VTK files.

    Parameters
    ----------
    path : str or pathlib.Path
        The ``.pvd`` file. Dataset paths are stored relative to its folder.

    Examples
    --------
    >>> pvd = PvdWriter("results/solution.pvd")      # doctest: +SKIP
    >>> pvd.add(0.0, "results/sol_0000.vtu")          # doctest: +SKIP
    >>> pvd.write()                                   # doctest: +SKIP
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.entries: list[tuple[float, str, int]] = []

    def add(self, time: float, dataset: str | Path, part: int = 0) -> None:
        """Register a dataset at a given time.

        Parameters
        ----------
        time : float
            Physical (or iteration) time.
        dataset : str or pathlib.Path
            Path of the ``.vtu``/``.vtp`` file.
        part : int, optional
            Part number, for several datasets at the same time.
        """
        rel = os.path.relpath(Path(dataset), self.path.parent)
        self.entries.append((float(time), rel, int(part)))

    def write(self) -> Path:
        """Write (or rewrite) the collection file.

        Returns
        -------
        pathlib.Path
            The ``.pvd`` file.
        """
        lines = ['<?xml version="1.0"?>', '<VTKFile type="Collection" version="0.1">', "  <Collection>"]
        for t, rel, part in self.entries:
            lines.append(f'    <DataSet timestep="{t!r}" part="{part}" file={quoteattr(rel)}/>')
        lines += ["  </Collection>", "</VTKFile>", ""]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("\n".join(lines))
        return self.path
