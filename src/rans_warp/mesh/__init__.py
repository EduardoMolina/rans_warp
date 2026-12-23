"""Mixed-element unstructured meshes: element definitions, reference elements,
geometry, topology, sparsity patterns and test-mesh generators.

Main entry points:

* :class:`~rans_warp.mesh.mesh.UnstructuredMesh` -- the host-side mesh.
* :func:`~rans_warp.mesh.generators.box_mesh` -- analytic test meshes.
* :func:`~rans_warp.mesh.geometry.cell_volumes`,
  :func:`~rans_warp.mesh.geometry.nodal_volumes` -- geometric kernels.
* :func:`~rans_warp.mesh.topology.check_boundary` -- boundary consistency.
* :func:`~rans_warp.mesh.connectivity.build_sparsity` -- Jacobian sparsity.
* :func:`~rans_warp.mesh.lines.build_lines` -- lines for line-implicit
  preconditioners.
* :func:`~rans_warp.mesh.partition.partition_mesh` -- overlapping partitions
  for multi-device runs.
"""

from rans_warp.mesh.elements import CELL_INFO, FACE_INFO, CellType, FaceType
from rans_warp.mesh.mesh import DeviceMesh, Marker, UnstructuredMesh

__all__ = ["CELL_INFO", "FACE_INFO", "CellType", "DeviceMesh", "FaceType", "Marker", "UnstructuredMesh"]
