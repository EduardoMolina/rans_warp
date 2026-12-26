"""Remeshers behind one interface: metric from a nodal field, new mesh, interpolated state.

A remesher is made once, from the first mesh, whose surface is the geometry of the loop. Calling it with a mesh, the
conservative state, the nodal field that drives the adaptation and the number of cells wanted returns the new mesh, with the same
markers, and the state on it. In both programs the metric is the one that minimizes the :math:`L^p` norm of the interpolation
error of the field for a given size (:ref:`sec-adaptation-metric`).

* :class:`TucanosRemesher` calls the Python bindings of Tucanos (https://github.com/tucanos/tucanos, LGPL-2.1). It is not on PyPI:
  with Rust installed, ``pip install ./pytucanos`` in a clone of its repository.
* :class:`RefineRemesher` runs the ``ref`` program of NASA's refine (https://github.com/nasa/refine, Apache-2.0) on files.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np

from rans_warp.config.adaptation import AdaptationConfig
from rans_warp.io.mesh_io import read_mesh
from rans_warp.io.meshb import read_solb, write_meshb, write_solb
from rans_warp.mesh.elements import CellType, FaceType
from rans_warp.mesh.mesh import UnstructuredMesh
from rans_warp.physics.gas import GAMMA, conservative_to_primitive

__all__ = ["AdaptationError", "RefineRemesher", "TucanosRemesher", "mach_number", "make_remesher"]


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


def _check_tetrahedra(mesh: UnstructuredMesh) -> None:
    other = [ct.name.lower() for ct, c in mesh.cells.items() if ct != CellType.TET and len(c)]
    if other or not len(mesh.cells.get(CellType.TET, ())):
        raise AdaptationError(f"adaptation needs a mesh of tetrahedra only; this one has {', '.join(other) or 'none'}")


def _check_result(new: UnstructuredMesh, state: np.ndarray, volume: float) -> None:
    """Refuse meshes with inverted cells, another domain or a wrong boundary, and states that are none."""
    x = new.coords[new.cells[CellType.TET]]
    v = np.einsum("ij,ij->i", np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), x[:, 3] - x[:, 0]) / 6.0
    if not v.min() > 0.0:
        raise AdaptationError(f"the remesher returned {int((v <= 0).sum())} cells without a positive volume")
    if abs(v.sum() / volume - 1.0) > 0.01:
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


class TucanosRemesher:
    """Tucanos, with the surface of the first mesh as the geometry.

    Parameters
    ----------
    mesh : UnstructuredMesh
        First mesh, of tetrahedra.
    settings : AdaptationConfig
        Norm, size limits and gradation.

    Raises
    ------
    AdaptationError
        If the mesh has other cells or Tucanos is not installed.
    """

    #: Cells made per cell asked for: 1.5 to 1.8 on plates, wedges and boxes from 5,000 to 42,000 cells.
    CELLS_PER_TARGET = 1.7

    def __init__(self, mesh: UnstructuredMesh, settings: AdaptationConfig):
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
        self.h_min = 1e-6 * extent if settings.h_min is None else settings.h_min
        self.h_max = 0.25 * extent if settings.h_max is None else settings.h_max
        surface, _ = self._convert(mesh).boundary()
        surface.fix()
        self.geometry = pytucanos.LinearGeometry3d(surface)

    def _convert(self, mesh: UnstructuredMesh):
        idx, tets = self.tuc.Idx, mesh.cells[CellType.TET]
        return self.tuc.Mesh3d(
            np.ascontiguousarray(mesh.coords), tets.astype(idx), np.ones(len(tets), dtype=np.int16),
            mesh.faces[FaceType.TRI].astype(idx), (mesh.face_markers[FaceType.TRI] + 1).astype(np.int16))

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
        for _ in range(2):  # the gradation changes the number of cells
            m = aniso.scale_metric(t, m, h_min=self.h_min, h_max=self.h_max, n_elems=target)
            m = aniso.apply_metric_gradation(t, m, beta=s.gradation, t=0.125, n_iter=10)
        self.geometry.set_topo_map(t)
        r = aniso(t, self.geometry, np.ascontiguousarray(m))
        r.remesh(self.geometry, self.tuc.RemesherParams.default())
        new = r.to_mesh()
        tag = new.get_ftags().astype(np.int64)  # negative: faces between regions
        out = UnstructuredMesh(
            new.get_verts(), {CellType.TET: new.get_elems().astype(np.int32)},
            {FaceType.TRI: new.get_faces()[tag > 0].astype(np.int32)},
            {FaceType.TRI: (tag[tag > 0] - 1).astype(np.int32)}, self.markers)
        U = np.asarray(t.interpolate(np.ascontiguousarray(state), new.get_verts()))
        _check_result(out, U, self.volume)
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


def make_remesher(mesh: UnstructuredMesh, settings: AdaptationConfig):
    """The remesher that the settings name.

    Parameters
    ----------
    mesh : UnstructuredMesh
        First mesh.
    settings : AdaptationConfig
        The settings.

    Returns
    -------
    TucanosRemesher or RefineRemesher
        The remesher.
    """
    return {"tucanos": TucanosRemesher, "refine": RefineRemesher}[settings.remesher](mesh, settings)
