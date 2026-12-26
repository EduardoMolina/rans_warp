"""Format-independent mesh reading, writing and inspection.

:func:`read_mesh` chooses the reader from the file extension and signature:

* ``.su2`` -- SU2 native ASCII;
* ``.ugrid`` -- AFLR3/UGRID (ASCII or binary), with the marker names of a
  ``.mapbc`` file next to it;
* ``.meshb`` -- GMF binary (refine, Tucanos), names as for UGRID;
* ``.vtu``/``.vtk`` -- VTK unstructured grid (no boundary markers);
* anything else -- CGNS (HDF5, or ADF converted to HDF5).

After reading, cells with negative volume are reoriented and boundary faces
are oriented outward (both can be disabled).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pyvista as pv

from rans_warp.io.cgns import read_cgns, write_cgns_hdf5
from rans_warp.io.meshb import read_meshb, write_meshb
from rans_warp.io.pyvista_io import from_pyvista, write_volume
from rans_warp.io.su2 import read_su2, write_su2
from rans_warp.io.ugrid import read_ugrid, write_ugrid
from rans_warp.mesh.geometry import OrientationReport, cell_volumes, fix_orientation
from rans_warp.mesh.mesh import UnstructuredMesh
from rans_warp.mesh.topology import BoundaryReport, check_boundary, exterior_faces, orient_boundary_faces

__all__ = ["MeshReport", "inspect_mesh", "read_mesh", "write_mesh"]


def read_mesh(path: str | Path, fix: bool = True, device=None, **kwargs) -> UnstructuredMesh:
    """Read a mesh file in any supported format.

    Parameters
    ----------
    path : str or pathlib.Path
        Mesh file (CGNS, SU2, UGRID, ``.meshb`` or VTK unstructured grid).
    fix : bool, optional
        Reorient negative-volume cells and make boundary faces point outward
        (default ``True``).
    device : warp.context.Device or str, optional
        Device used for the orientation check.
    **kwargs
        Passed to the format reader (e.g. ``merge_zones`` for CGNS and SU2,
        ``base`` for CGNS, ``mapbc`` for UGRID and ``.meshb``).

    Returns
    -------
    UnstructuredMesh
        The mesh.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".su2":
        mesh = read_su2(path, **kwargs)
    elif suffix == ".ugrid":
        mesh = read_ugrid(path, **kwargs)
    elif suffix == ".meshb":
        mesh = read_meshb(path, **kwargs)
    elif suffix in (".vtu", ".vtk"):
        mesh = from_pyvista(pv.read(path))
    else:
        mesh = read_cgns(path, **kwargs)
    if fix:
        mesh, _ = fix_orientation(mesh, device)
        if mesh.n_boundary_faces:
            mesh, _ = orient_boundary_faces(mesh)
    return mesh


def write_mesh(path: str | Path, mesh: UnstructuredMesh, **kwargs) -> Path:
    """Write a mesh, choosing the format from the extension.

    Parameters
    ----------
    path : str or pathlib.Path
        ``.cgns`` (CGNS/HDF5), ``.su2``, ``.ugrid`` (e.g. ``grid.lb8.ugrid``;
        also writes ``grid.mapbc``), ``.meshb`` (also with ``.mapbc``) or ``.vtu``.
    mesh : UnstructuredMesh
        Mesh to write.
    **kwargs
        Passed to the writer (see
        :func:`~rans_warp.io.cgns.hdf5_writer.write_cgns_hdf5`).

    Returns
    -------
    pathlib.Path
        The written file.

    Raises
    ------
    ValueError
        For an unsupported extension.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".cgns", ".hdf", ".h5"):
        write_cgns_hdf5(path, mesh, **kwargs)
    elif suffix == ".su2":
        write_su2(path, mesh)
    elif suffix == ".ugrid":
        write_ugrid(path, mesh)
    elif suffix == ".meshb":
        write_meshb(path, mesh)
    elif suffix == ".vtu":
        write_volume(path, mesh)
    else:
        raise ValueError(f"Cannot write meshes with extension {suffix!r} (use .cgns, .su2, .ugrid, .meshb or .vtu).")
    return path


@dataclass
class MeshReport:
    """Quality and consistency summary of a mesh.

    Attributes
    ----------
    summary : str
        Output of :meth:`UnstructuredMesh.summary`.
    orientation : OrientationReport
        Cells that needed reorientation or are invalid.
    boundary : BoundaryReport
        Consistency of boundary faces with the volume mesh.
    volume : float
        Total volume.
    min_volume : float
        Smallest cell volume.
    n_nonmanifold : int
        Faces shared by more than two cells.
    """

    summary: str
    orientation: OrientationReport
    boundary: BoundaryReport
    volume: float
    min_volume: float
    n_nonmanifold: int

    def text(self) -> str:
        """Human-readable report.

        Returns
        -------
        str
            Multi-line report.
        """
        b = self.boundary
        lines = [
            self.summary,
            f"total volume: {self.volume:.6g}   smallest cell volume: {self.min_volume:.3e}",
            f"cells reoriented: {self.orientation.n_flipped}   invalid cells: {self.orientation.n_invalid}",
            f"exterior faces: {b.n_exterior}   boundary faces: {b.n_boundary}",
            f"  exterior faces without marker: {b.n_unmarked}",
            f"  boundary faces not on the exterior: {b.n_not_exterior}",
            f"  inward boundary faces: {b.n_inward}   duplicates: {b.n_duplicate}",
            f"non-manifold faces: {self.n_nonmanifold}",
        ]
        return "\n".join(lines)


def inspect_mesh(mesh: UnstructuredMesh, device=None) -> MeshReport:
    """Check orientation, validity and boundary consistency of a mesh.

    Parameters
    ----------
    mesh : UnstructuredMesh
        Mesh as read from file (before or after fixing).
    device : warp.context.Device or str, optional
        Device used for the geometric checks.

    Returns
    -------
    MeshReport
        The report.
    """
    fixed, orientation = fix_orientation(mesh, device)
    vols = [v.numpy() for v, _ in cell_volumes(fixed.to_device(device)).values()]
    ext = exterior_faces(fixed)
    boundary = check_boundary(mesh, ext)
    total = float(sum(v.sum() for v in vols))
    vmin = float(min(v.min() for v in vols)) if vols else 0.0
    return MeshReport(mesh.summary(), orientation, boundary, total, vmin, ext.n_nonmanifold)
