"""Remeshers behind one interface: metric from a nodal field, new mesh, interpolated state.

A remesher is made once, from the first mesh. The geometry of the loop is its surface or, with Tucanos, a separate and finer
surface mesh (``surface``). Calling it with a mesh, the
conservative state, the nodal field that drives the adaptation and the number of cells wanted returns the new mesh, with the same
markers, and the state on it. In both programs the metric is the one that minimizes the :math:`L^p` norm of the interpolation
error of the field for a given size (:ref:`sec-adaptation-metric`).

* :class:`TucanosRemesher` calls the Python bindings of Tucanos (https://github.com/tucanos/tucanos, LGPL-2.1). It is not on PyPI:
  with Rust installed, ``pip install ./pytucanos`` in a clone of its repository (``-C metis=true`` for ``remesh_parts``).
* :class:`RefineRemesher` runs the ``ref`` program of NASA's refine (https://github.com/nasa/refine, Apache-2.0) on files.
"""

from __future__ import annotations

import logging
import subprocess
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from rans_warp.config.adaptation import AdaptationConfig
from rans_warp.io.mesh_io import read_mesh
from rans_warp.io.meshb import read_solb, write_meshb, write_solb
from rans_warp.mesh.elements import CellType, FaceType
from rans_warp.mesh.mesh import UnstructuredMesh
from rans_warp.physics.gas import GAMMA, conservative_to_primitive

__all__ = ["AdaptationError", "RefineRemesher", "TucanosRemesher", "mach_number", "make_remesher", "sharp_edges", "wall_cells"]


class AdaptationError(RuntimeError):
    """The adaptation cannot go on: unsuitable mesh, missing remesher, failed remeshing or files that do not match."""


def mach_number(U: np.ndarray) -> np.ndarray:
    """Local Mach number of a conservative state.

    Parameters
    ----------
    U : numpy.ndarray
        Conservative nodal values ``(n_nodes, 6)``.

    Returns
    -------
    numpy.ndarray
        ``(n_nodes,)``.
    """
    rho, vel, p, _ = conservative_to_primitive(U)
    return np.linalg.norm(vel, axis=1) / np.sqrt(GAMMA * p / rho)


@contextmanager
def _without_messages(logger: str) -> Iterator[None]:
    """Drop what a logger writes; the messages of Tucanos pass through Python's logging."""
    log, drop = logging.getLogger(logger), lambda record: False
    log.addFilter(drop)
    try:
        yield
    finally:
        log.removeFilter(drop)


def _check_tetrahedra(mesh: UnstructuredMesh) -> None:
    other = [ct.name.lower() for ct, c in mesh.cells.items() if ct != CellType.TET and len(c)]
    if other or not len(mesh.cells.get(CellType.TET, ())):
        raise AdaptationError(f"adaptation needs a mesh of tetrahedra only; this one has {', '.join(other) or 'none'}")


def _check_result(new: UnstructuredMesh, state: np.ndarray, volume: float, change: float = 0.01) -> None:
    """Refuse meshes with inverted cells, another domain or a wrong boundary, and states that are none.

    ``change`` is the relative difference of the volume from ``volume`` that is allowed.
    """
    x = new.coords[new.cells[CellType.TET]]
    v = np.einsum("ij,ij->i", np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), x[:, 3] - x[:, 0]) / 6.0
    if not v.min() > 0.0:
        raise AdaptationError(f"the remesher returned {int((v <= 0).sum())} cells without a positive volume")
    if abs(v.sum() / volume - 1.0) > change:
        raise AdaptationError(f"remeshing changed the volume of the domain from {volume:.6g} to {v.sum():.6g}")
    f = new.coords[new.faces[FaceType.TRI]] - new.coords.mean(axis=0)
    enclosed = np.einsum("ij,ij->i", np.cross(f[:, 0], f[:, 1]), f[:, 2]).sum() / 6.0  # faces missing, doubled or inward
    if abs(enclosed / v.sum() - 1.0) > 1e-6:
        raise AdaptationError(f"the boundary faces of the new mesh enclose a volume of {enclosed:.6g}, its cells {v.sum():.6g}")
    if not np.isfinite(state).all() or not state[:, 0].min() > 0.0:
        raise AdaptationError("the interpolated state is not finite or has no positive density")


def _volume(mesh: UnstructuredMesh) -> float:
    x = mesh.coords[mesh.cells[CellType.TET]]
    return float(np.abs(np.einsum("ij,ij->i", np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), x[:, 3] - x[:, 0])).sum() / 6.0)


def sharp_edges(surface: UnstructuredMesh, angle: float = 40.0) -> dict[str, float]:
    """Length of the edges inside a marker at which the surface bends by more than an angle.

    A remesher keeps the edges between markers. An edge inside a marker is not kept: nodes slide over it.

    Parameters
    ----------
    surface : UnstructuredMesh
        Mesh whose triangles are the surface.
    angle : float, optional
        Angle between the normals of two neighbouring triangles, in degrees.

    Returns
    -------
    dict of str to float
        Total length of these edges over the largest extent of the marker, for markers that have some.
    """
    tri, mark = surface.faces[FaceType.TRI], surface.face_markers[FaceType.TRI]
    x = surface.coords[tri]
    n = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]
    ends = tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    owner = np.repeat(np.arange(len(tri)), 3)
    forward = ends[:, 0] < ends[:, 1]
    key = np.sort(ends, axis=1).astype(np.int64) @ np.array([surface.n_nodes, 1])
    order = np.lexsort((owner, key))
    pair = np.flatnonzero(key[order[1:]] == key[order[:-1]])
    a, b = order[pair], order[pair + 1]
    same = mark[owner[a]] == mark[owner[b]]
    a, b = a[same], b[same]
    # two triangles with the same orientation run through their common edge in opposite directions
    cos = np.einsum("ij,ij->i", n[owner[a]], n[owner[b]]) * np.where(forward[a] != forward[b], 1.0, -1.0)
    sharp = a[cos < np.cos(np.radians(angle))]
    length = np.linalg.norm(np.diff(surface.coords[ends[sharp]], axis=1)[:, 0], axis=1)
    total = np.bincount(mark[owner[sharp]], length, minlength=len(surface.markers))
    return {m.name: float(v / np.ptp(surface.coords[tri[mark == i]].reshape(-1, 3), axis=0).max())
            for i, (m, v) in enumerate(zip(surface.markers, total)) if v > 0.0}


def wall_cells(mesh: UnstructuredMesh, marker: int) -> tuple[np.ndarray, np.ndarray]:
    """Tetrahedra with a face on a wall.

    Parameters
    ----------
    mesh : UnstructuredMesh
        Mesh of tetrahedra.
    marker : int
        Index of the marker.

    Returns
    -------
    faces : numpy.ndarray
        Nodes on the wall ``(n, 3)``.
    heights : numpy.ndarray
        Distance of the fourth node from the plane of these ``(n,)``.
    """
    on = np.zeros(mesh.n_nodes, dtype=bool)
    on[mesh.faces[FaceType.TRI][mesh.face_markers[FaceType.TRI] == marker]] = True
    cells = mesh.cells[CellType.TET]
    cells = cells[on[cells].sum(axis=1) == 3]
    wall = on[cells]
    faces = cells[wall].reshape(-1, 3)
    x = mesh.coords[faces]
    n = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
    return faces, np.abs(np.einsum("ij,ij->i", mesh.coords[cells[~wall]] - x[:, 0], n)) / np.linalg.norm(n, axis=1)


def _is_flat(surface: UnstructuredMesh, marker: int) -> bool:
    """Whether the triangles of a marker lie in one plane (also if it has none)."""
    x = surface.coords[np.unique(surface.faces[FaceType.TRI][surface.face_markers[FaceType.TRI] == marker])]
    if not len(x):
        return True
    x = x - x.mean(axis=0)
    normal = np.linalg.eigh(x.T @ x)[1][:, 0]
    return bool(np.abs(x @ normal).max() < 1e-6 * np.ptp(x, axis=0).max())


#: Positions in the six stored entries of a symmetric matrix (xx, yy, zz, xy, yz, xz) as Tucanos orders them, and back.
FULL = np.array([[0, 3, 5], [3, 1, 4], [5, 4, 2]])
PACKED = np.array([[0, 1, 2, 0, 1, 0], [0, 1, 2, 1, 2, 2]])


def _intersect(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Metric whose sizes are at most those of two metrics, by simultaneous reduction."""
    chol = np.linalg.cholesky(a[:, FULL])
    inv = np.linalg.inv(chol)
    w, v = np.linalg.eigh(inv @ b[:, FULL] @ inv.transpose(0, 2, 1))
    p = chol @ v
    return np.einsum("nik,nk,njk->nij", p, np.maximum(w, 1.0), p)[:, PACKED[0], PACKED[1]]


class TucanosRemesher:
    """Tucanos, with the surface of the first mesh or a separate surface mesh as the geometry.

    Parameters
    ----------
    mesh : UnstructuredMesh
        First mesh, of tetrahedra.
    settings : AdaptationConfig
        Norm, size limits, gradation, surface and its tolerance, height of the cells at the walls, parts remeshed at a time.
    walls : sequence of str, optional
        Markers that ``surface_tol`` applies to and whose distance is measured, if they are not flat (default: all).
    layers : sequence of str, optional
        Markers that ``wall_spacing`` applies to, those with a boundary layer (default: none).

    Attributes
    ----------
    warnings : list of str
        What may be wrong with the geometry or slow.
    spacing : float or None
        ``wall_spacing`` of the last mesh made, raised if it needs too many cells (``None``: not applied).

    Raises
    ------
    AdaptationError
        If the mesh has other cells, Tucanos is not installed or the surface lacks a marker of the mesh.
    """

    #: Cells made per cell asked for: 1.5 to 1.8 on plates, wedges and boxes from 5,000 to 42,000 cells.
    CELLS_PER_TARGET = 1.7

    #: Relative difference of the volume from that of a separate surface: a sphere of triangles with edges h = R / 5 lacks 2 %.
    VOLUME_CHANGE = 0.05

    #: Largest factor by which one adaptation lowers the cells at the walls to ``wall_spacing``. The remesher interpolates the
    #: metric between the nodes of the old mesh, geometrically: a cell with sizes h and r h at its ends becomes about r / ln(r)
    #: cells, of which a boundary layer needs few.
    SPACING_STEP = 4.0

    #: Largest part of the cells for ``surface_tol`` and ``wall_spacing`` together; the rest follows the flow.
    LAYER_SHARE = 0.5

    #: Fewest nodes per part with ``remesh_parts``, also in the zones between the parts, which are divided again up to
    #: ``PART_LEVELS - 1`` times. These zones are ``PART_LAYERS`` cells wide on either side.
    PART_NODES, PART_LEVELS, PART_LAYERS = 5000, 5, 2

    def __init__(self, mesh: UnstructuredMesh, settings: AdaptationConfig, walls: Sequence[str] | None = None,
                 layers: Sequence[str] = ()):
        _check_tetrahedra(mesh)
        try:
            import pytucanos
        except ImportError as exc:
            raise AdaptationError("remesher = \"tucanos\" needs the package pytucanos (not on PyPI: with Rust installed, "
                                  "'pip install ./pytucanos' in a clone of https://github.com/tucanos/tucanos)") from exc
        self.tuc = pytucanos
        self.settings = settings
        self.markers = mesh.markers
        self.volume = _volume(mesh)
        extent = float(np.ptp(mesh.coords, axis=0).max())
        self.h_min = min(1e-6 * extent, settings.wall_spacing or np.inf) if settings.h_min is None else settings.h_min
        self.h_max = 0.25 * extent if settings.h_max is None else settings.h_max
        fine = mesh if settings.surface is None else self._read_surface(settings.surface, mesh)
        self.warnings = [f"marker {name!r} has sharp edges inside it, which the remesher does not keep; divide it there"
                         for name, length in sharp_edges(fine).items() if length > 0.5]  # less: a few edges at a corner
        if settings.remesh_parts > 1 and not getattr(pytucanos, "HAVE_METIS", False):
            self.warnings.append("remesh_parts saves little time, because Tucanos was built without METIS: with libmetis-dev installed, "
                                 "'pip install -C metis=true ./pytucanos' in a clone of https://github.com/tucanos/tucanos")
        used, tri = np.unique(fine.faces[FaceType.TRI], return_inverse=True)
        surface = pytucanos.BoundaryMesh3d(
            fine.coords[used], tri.reshape(-1, 3).astype(pytucanos.Idx), (fine.face_markers[FaceType.TRI] + 1).astype(np.int16),
            np.zeros((0, 2), dtype=pytucanos.Idx), np.zeros(0, dtype=np.int16))
        surface.fix()
        self.geometry = pytucanos.LinearGeometry3d(surface)
        self.walls = [i for i, m in enumerate(mesh.markers) if (walls is None or m.name in walls) and not _is_flat(fine, i)]
        self.layers = [i for i, m in enumerate(mesh.markers) if m.name in layers]
        if settings.wall_spacing is not None and not self.layers:
            raise AdaptationError("wall_spacing needs a no-slip wall")
        self.spacing: float | None = None
        self.change = 0.01 if settings.surface is None else self.VOLUME_CHANGE

    @staticmethod
    def _read_surface(path: Path, mesh: UnstructuredMesh) -> UnstructuredMesh:
        """The triangles of a surface file, with the markers numbered as in ``mesh``."""
        if not path.is_file():
            raise AdaptationError(f"surface mesh {path} not found")
        fine = read_mesh(path, fix=False)
        if len(fine.faces[FaceType.QUAD]):
            raise AdaptationError(f"{path}: the surface must consist of triangles")
        number = {m.name: i for i, m in enumerate(mesh.markers)}
        there = {name for name, count in fine.marker_face_counts().items() if count}
        missing = sorted(name for name, count in mesh.marker_face_counts().items() if count and name not in there)
        if missing:
            raise AdaptationError(f"{path} has no triangles of the markers {', '.join(missing)} of the first mesh; its markers are "
                                  f"{', '.join(sorted(there)) or 'none'} (names come from its .mapbc file)")
        new = np.array([number.get(m.name, -1) for m in fine.markers], dtype=np.int32)[fine.face_markers[FaceType.TRI]]
        keep = new >= 0
        return UnstructuredMesh(fine.coords, {}, {FaceType.TRI: fine.faces[FaceType.TRI][keep]}, {FaceType.TRI: new[keep]}, mesh.markers)

    def distance(self, mesh: UnstructuredMesh) -> tuple[float, float]:
        """Largest distances of the walls of a mesh to the geometry.

        Parameters
        ----------
        mesh : UnstructuredMesh
            A mesh of the loop.

        Returns
        -------
        nodes, centers : float
            Largest distance of a node and of the center of a face to the triangles of its marker. The first says whether the
            nodes are on the geometry, the second how well the faces follow its curvature. 0 if all walls are flat.
        """
        tri, mark = mesh.faces[FaceType.TRI], mesh.face_markers[FaceType.TRI]
        out = [0.0, 0.0]
        for i in self.walls:
            faces = tri[mark == i]
            if not len(faces):
                continue
            for k, pts in enumerate((mesh.coords[np.unique(faces)], mesh.coords[faces].mean(axis=1))):
                pts = np.ascontiguousarray(pts)
                near = np.asarray(self.geometry.project_vertices(pts, np.tile(np.array([2, i + 1], dtype=np.int16), (len(pts), 1))))
                out[k] = max(out[k], float(np.linalg.norm(near - pts, axis=1).max()))
        return out[0], out[1]

    def _convert(self, mesh: UnstructuredMesh):
        idx, tets = self.tuc.Idx, mesh.cells[CellType.TET]
        return self.tuc.Mesh3d(
            np.ascontiguousarray(mesh.coords), tets.astype(idx), np.ones(len(tets), dtype=np.int16),
            mesh.faces[FaceType.TRI].astype(idx), (mesh.face_markers[FaceType.TRI] + 1).astype(np.int16))

    def _wall_metric(self, mesh: UnstructuredMesh, cells: int) -> np.ndarray | None:
        """Metric for ``surface_tol`` and ``wall_spacing``, graded into the domain; ``None`` if neither applies.

        On a wall with radius of curvature R, cells of height h get edges of about sqrt(2 R h) along the wall, since the metrics
        of two neighbouring nodes have different normals. Low cells thus cost many: ``wall_spacing`` is raised until these
        metrics need no more than ``LAYER_SHARE`` of ``cells``; :attr:`spacing` is the value used.
        """
        s, aniso, t = self.settings, self.tuc.Remesher3dAniso, self._convert(mesh)

        def graded(m):
            m = np.ascontiguousarray(aniso.apply_metric_gradation(t, np.ascontiguousarray(m), beta=s.gradation, t=0.125, n_iter=10))
            return m, self.CELLS_PER_TARGET * aniso.metric_info(t, m)[3]

        curved = m = None
        if s.surface_tol is not None and self.walls:
            curved = self._curvature_metric(mesh, s.surface_tol)
            m, needed = graded(curved)
            if needed > cells:
                raise AdaptationError(f"surface_tol = {s.surface_tol:g} alone needs about {needed:.2g} cells, more than the {cells} "
                                      "asked for; use more cells or a larger tolerance")
        self.spacing = s.wall_spacing
        while self.spacing is not None:
            low = self._spacing_metric(mesh, self.spacing)
            both, needed = graded(low if curved is None else _intersect(curved, low))
            if needed <= self.LAYER_SHARE * cells:
                return both
            self.spacing *= max(needed / (self.LAYER_SHARE * cells), 1.2)
            if self.spacing > self.h_max:
                self.spacing = None
        return m

    def _spacing_metric(self, mesh: UnstructuredMesh, spacing: float) -> np.ndarray:
        """Metric with the height ``spacing`` at the nodes of the walls with a boundary layer, ``h_max`` in all other directions.

        The height is at least that of the present cells over ``SPACING_STEP``. At an edge between two walls it applies to
        their mean direction, or to both if they differ by more than 60 degrees: at a sharp trailing edge, two opposite normals
        are one direction, and the cells along the chord stay long.
        """
        tri, mark = mesh.faces[FaceType.TRI], mesh.face_markers[FaceType.TRI]
        height = np.full(mesh.n_nodes, np.inf)
        across = np.zeros((mesh.n_nodes, 3, 3))
        for i in self.layers:
            faces = tri[mark == i]
            x = mesh.coords[faces]
            area = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
            n = np.zeros_like(mesh.coords)
            np.add.at(n, faces, area[:, None])
            n /= np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]
            across += n[:, :, None] * n[:, None, :]
            base, h = wall_cells(mesh, i)
            np.minimum.at(height, base, h[:, None])
        nodes = np.unique(tri[np.isin(mark, self.layers)])
        # a node without such a cell has all its cells at the corner of two walls: leave its height to its neighbours
        h = np.maximum(spacing, np.where(np.isfinite(height[nodes]), height[nodes] / self.SPACING_STEP, self.h_max))
        w, v = np.linalg.eigh(across[nodes])
        w = (w > 0.5).astype(float)  # two walls: 1 + c and 1 - c with the cosine c of the angle between their normals
        m = np.zeros((mesh.n_nodes, 6))
        m[:, :3] = 1.0 / self.h_max**2
        lam = w / h[:, None] ** 2 + 1.0 / self.h_max**2
        m[nodes] = np.einsum("nik,nk,njk->nij", v, lam, v)[:, PACKED[0], PACKED[1]]
        return m

    def _curvature_metric(self, mesh: UnstructuredMesh, tol: float) -> np.ndarray:
        """Metric at the walls that keeps their faces within ``tol`` of the geometry, ``h_max`` elsewhere.

        The center of an equilateral triangle with edges h on a sphere of radius R is h^2 / (6 R) from it, and on a cylinder half
        of that. The remesher makes edges up to sqrt(2) times longer than asked for, hence h = sqrt(3 R tol), in each principal
        direction of the curvature. The size normal to the wall is the smaller of the two.
        """
        s = self.settings
        on = np.isin(mesh.face_markers[FaceType.TRI], self.walls)
        t = self._convert(UnstructuredMesh(mesh.coords, mesh.cells, {FaceType.TRI: mesh.faces[FaceType.TRI][on]},
                                           {FaceType.TRI: mesh.face_markers[FaceType.TRI][on]}, mesh.markers))
        radii = np.asarray(self.tuc.curvature_metric_3d(t, self.geometry, 1.0, s.gradation, t=0.125))  # sizes: radii of curvature
        nodes = np.unique(mesh.faces[FaceType.TRI][on])
        w, v = np.linalg.eigh(radii[nodes][:, FULL])
        h = np.clip(np.sqrt(3.0 * tol / np.sqrt(np.maximum(w, 1e-300))), self.h_min, self.h_max)
        m = np.zeros_like(radii)
        m[:, :3] = 1.0 / self.h_max**2
        m[nodes] = np.einsum("nik,nk,njk->nij", v, h**-2.0, v)[:, PACKED[0], PACKED[1]]
        return m

    def __call__(self, mesh: UnstructuredMesh, state: np.ndarray, field: np.ndarray, cells: int
                 ) -> tuple[UnstructuredMesh, np.ndarray]:
        """Remesh.

        Parameters
        ----------
        mesh : UnstructuredMesh
            Current mesh.
        state : numpy.ndarray
            Nodal values to interpolate ``(n_nodes, n)``.
        field : numpy.ndarray
            Nodal field whose Hessian gives the metric ``(n_nodes,)``.
        cells : int
            Number of cells wanted; expect up to 20 % more or less.

        Returns
        -------
        mesh : UnstructuredMesh
            New mesh with the same markers.
        state : numpy.ndarray
            ``state`` on it, interpolated linearly.
        """
        s, aniso, t = self.settings, self.tuc.Remesher3dAniso, self._convert(mesh)
        hessian = t.hessian_l2proj(np.ascontiguousarray(np.asarray(field, dtype=np.float64)[:, None]))
        m = aniso.hessian_to_metric(t, hessian, s.norm)
        target = max(round(cells / self.CELLS_PER_TARGET), 1)
        self.geometry.set_topo_map(t)
        with _without_messages("tucanos.metric.field.gradation"):  # it jumps to h_max off the walls; the final metric does not
            walls = self._wall_metric(mesh, cells)
        for _ in range(2):  # the gradation changes the number of cells
            try:
                m = aniso.scale_metric(t, m, h_min=self.h_min, h_max=self.h_max, n_elems=target, fixed_m=walls)
            except RuntimeError as exc:
                raise AdaptationError(f"no metric with {cells} cells and edges from h_min = {self.h_min:g} to h_max = {self.h_max:g}: "
                                      f"{exc}") from exc
            m = aniso.apply_metric_gradation(t, m, beta=s.gradation, t=0.125, n_iter=10)
        m, parts = np.ascontiguousarray(m), min(s.remesh_parts, mesh.n_nodes // self.PART_NODES)
        if parts > 1:
            r = self.tuc.ParallelRemesher3dAniso(t, parts)
            new, _, _ = r.remesh(self.geometry, m, self.tuc.RemesherParams.default(),
                                 self.tuc.ParallelRemesherParams(self.PART_LAYERS, self.PART_LEVELS, self.PART_NODES))
        else:
            r = aniso(t, self.geometry, m)
            r.remesh(self.geometry, self.tuc.RemesherParams.default())
            new = r.to_mesh()
        tag = new.get_ftags().astype(np.int64)  # negative: faces between regions
        out = UnstructuredMesh(
            new.get_verts(), {CellType.TET: new.get_elems().astype(np.int32)},
            {FaceType.TRI: new.get_faces()[tag > 0].astype(np.int32)},
            {FaceType.TRI: (tag[tag > 0] - 1).astype(np.int32)}, self.markers)
        U = np.asarray(t.interpolate(np.ascontiguousarray(state), new.get_verts()))
        _check_result(out, U, self.volume, self.change)
        return out, U


class RefineRemesher:
    """refine, without a geometry file: it keeps the surface of the mesh it is given.

    ``h_min`` and ``h_max`` of the settings are not used; refine limits the sizes itself.

    Parameters
    ----------
    mesh : UnstructuredMesh
        First mesh, of tetrahedra.
    settings : AdaptationConfig
        Norm, gradation and the ``ref`` program.

    Raises
    ------
    AdaptationError
        If the mesh has other cells.
    """

    #: Cells per unit of complexity: refine documents two nodes, and a tetrahedral mesh has about six cells per node.
    CELLS_PER_COMPLEXITY = 12.0

    def __init__(self, mesh: UnstructuredMesh, settings: AdaptationConfig):
        _check_tetrahedra(mesh)
        self.settings = settings
        self.markers = mesh.markers
        self.volume = _volume(mesh)

    def _run(self, folder: Path, *args) -> None:
        cmd = [self.settings.refine_command, *map(str, args)]
        try:
            r = subprocess.run(cmd, cwd=folder, capture_output=True, text=True, check=False)
        except OSError as exc:
            raise AdaptationError(f"cannot run {cmd[0]!r} ([adaptation] refine_command): {exc}") from exc
        if r.returncode:
            raise AdaptationError(f"{' '.join(cmd[:2])} failed:\n{(r.stdout + r.stderr)[-2000:]}")

    def __call__(self, mesh: UnstructuredMesh, state: np.ndarray, field: np.ndarray, cells: int
                 ) -> tuple[UnstructuredMesh, np.ndarray]:
        """Remesh (arguments and results as :meth:`TucanosRemesher.__call__`)."""
        s = self.settings
        with tempfile.TemporaryDirectory(prefix="rans_warp_refine_") as tmp:
            d = Path(tmp)
            write_meshb(d / "old.meshb", mesh)
            write_solb(d / "field.solb", field)
            write_solb(d / "old.solb", state)
            self._run(d, "multiscale", "old.meshb", "field.solb", cells / self.CELLS_PER_COMPLEXITY, "metric.solb",
                      "--norm-power", s.norm, "--gradation", s.gradation)
            self._run(d, "adapt", "old.meshb", "--metric", "metric.solb", "-x", "new.meshb")
            self._run(d, "interpolate", "old.meshb", "old.solb", "new.meshb", "new.solb")
            new, U = read_mesh(d / "new.meshb"), read_solb(d / "new.solb")  # refine's boundary faces point inward
        tag = np.array([int(m.name) for m in new.markers], dtype=np.int32)[new.face_markers[FaceType.TRI]]
        out = UnstructuredMesh(new.coords, {CellType.TET: new.cells[CellType.TET]}, {FaceType.TRI: new.faces[FaceType.TRI]},
                               {FaceType.TRI: tag - 1}, self.markers)
        _check_result(out, U, self.volume)
        return out, U


def make_remesher(mesh: UnstructuredMesh, settings: AdaptationConfig, walls: Sequence[str] | None = None,
                  layers: Sequence[str] = ()):
    """The remesher that the settings name.

    Parameters
    ----------
    mesh : UnstructuredMesh
        First mesh.
    settings : AdaptationConfig
        The settings.
    walls : sequence of str, optional
        Markers of the walls, for ``surface_tol`` (default: all markers).
    layers : sequence of str, optional
        Markers of the no-slip walls, for ``wall_spacing`` (default: none).

    Returns
    -------
    TucanosRemesher or RefineRemesher
        The remesher.
    """
    if settings.remesher == "refine":
        return RefineRemesher(mesh, settings)
    return TucanosRemesher(mesh, settings, walls, layers)
