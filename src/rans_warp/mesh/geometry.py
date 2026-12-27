"""Geometric quantities of a mixed-element mesh: Jacobians, volumes, gradients.

The element mapping is :math:`\\mathbf x(\\boldsymbol\\xi) = \\sum_a \\mathbf x_a N_a(\\boldsymbol\\xi)`,
with Jacobian :math:`J_{ij} = \\partial x_i / \\partial \\xi_j = \\sum_a x_{a,i}\\,\\partial N_a/\\partial\\xi_j`.
Physical gradients are :math:`\\nabla N_a = J^{-T} \\nabla_\\xi N_a`, and
integrals are :math:`\\int_e f\\,d\\Omega \\approx \\sum_q w_q \\det J(\\boldsymbol\\xi_q)\\, f(\\boldsymbol\\xi_q)`.

The Warp kernels here are *table driven*: one kernel serves every cell type,
reading the shape-function tables of a
:class:`~rans_warp.mesh.reference.ReferenceElement` (uploaded once per
device). NumPy reference implementations are provided for testing and for
small host-side tasks.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import warp as wp

from rans_warp.mesh.elements import CELL_INFO, FaceType, CellType
from rans_warp.mesh.mesh import DeviceMesh, UnstructuredMesh
from rans_warp.mesh.reference import (
    REFERENCE_CENTROID, reference_element, reference_face, shape_functions, shape_gradients,
)

__all__ = [
    "DeviceFaceReference",
    "DeviceReference",
    "OrientationReport",
    "boundary_face_area_vectors",
    "cell_jacobian",
    "cell_volume_to_surface",
    "cell_widths",
    "cell_volumes",
    "cell_volumes_numpy",
    "device_face_reference",
    "device_reference",
    "face_area_vector",
    "fix_orientation",
    "nodal_volumes",
    "quadrature_gradients",
    "quadrature_points",
]


# ----------------------------------------------------------------------------
# Reference tables on device
# ----------------------------------------------------------------------------
@dataclass
class DeviceReference:
    """Quadrature tables of one cell type on one device.

    Attributes
    ----------
    cell_type : CellType
        Element type.
    degree : int
        Quadrature exactness degree.
    weights : warp.array
        Quadrature weights, float64, ``(n_q,)``.
    N : warp.array
        Shape functions at quadrature points, float64, ``(n_q, n_nodes)``.
    dN : warp.array
        Reference gradients at quadrature points, float64, ``(n_q, n_nodes, 3)``.
    dN_center : warp.array
        Reference gradients at the reference-cell centroid, float64,
        ``(1, n_nodes, 3)`` (use with quadrature index 0).
    N_center : warp.array
        Shape functions at the reference-cell centroid, float64, ``(1, n_nodes)``.
    """

    cell_type: CellType
    degree: int
    weights: wp.array
    N: wp.array
    dN: wp.array
    dN_center: wp.array
    N_center: wp.array


_DEVICE_REF_CACHE: dict[tuple[str, CellType, int], DeviceReference] = {}


def device_reference(cell_type: CellType, degree: int = 2, device=None) -> DeviceReference:
    """Upload (once) and return the quadrature tables of a cell type.

    Parameters
    ----------
    cell_type : CellType
        Element type.
    degree : int, optional
        Quadrature exactness degree (default 2).
    device : warp.context.Device or str, optional
        Target device.

    Returns
    -------
    DeviceReference
        Cached device tables.
    """
    dev = wp.get_device(device)
    key = (dev.alias, CellType(cell_type), int(degree))
    if key not in _DEVICE_REF_CACHE:
        ref = reference_element(cell_type, degree)
        _DEVICE_REF_CACHE[key] = DeviceReference(
            CellType(cell_type),
            degree,
            wp.array(ref.weights, dtype=wp.float64, device=dev),
            wp.array(ref.N, dtype=wp.float64, device=dev),
            wp.array(ref.dN, dtype=wp.float64, device=dev),
            wp.array(shape_gradients(cell_type, REFERENCE_CENTROID[CellType(cell_type)]), dtype=wp.float64, device=dev),
            wp.array(shape_functions(cell_type, REFERENCE_CENTROID[CellType(cell_type)]), dtype=wp.float64, device=dev),
        )
    return _DEVICE_REF_CACHE[key]


@dataclass
class DeviceFaceReference:
    """Quadrature tables of one boundary-face type on one device.

    Attributes
    ----------
    face_type : FaceType
        Face type.
    degree : int
        Quadrature exactness degree.
    weights : warp.array
        Weights, float64, ``(n_q,)``.
    N : warp.array
        Face shape functions, float64, ``(n_q, n_nodes)``.
    dN : warp.array
        Derivatives with respect to :math:`(s, t)`, float64, ``(n_q, n_nodes, 2)``.
    """

    face_type: FaceType
    degree: int
    weights: wp.array
    N: wp.array
    dN: wp.array


_DEVICE_FACE_REF_CACHE: dict[tuple[str, FaceType, int], DeviceFaceReference] = {}


def device_face_reference(face_type: FaceType, degree: int = 2, device=None) -> DeviceFaceReference:
    """Upload (once) and return the quadrature tables of a face type.

    Parameters
    ----------
    face_type : FaceType
        Face type.
    degree : int, optional
        Quadrature exactness degree (default 2).
    device : warp.context.Device or str, optional
        Target device.

    Returns
    -------
    DeviceFaceReference
        Cached device tables.
    """
    dev = wp.get_device(device)
    key = (dev.alias, FaceType(face_type), int(degree))
    if key not in _DEVICE_FACE_REF_CACHE:
        ref = reference_face(face_type, degree)
        _DEVICE_FACE_REF_CACHE[key] = DeviceFaceReference(
            FaceType(face_type),
            degree,
            wp.array(ref.weights, dtype=wp.float64, device=dev),
            wp.array(ref.N, dtype=wp.float64, device=dev),
            wp.array(ref.dN, dtype=wp.float64, device=dev),
        )
    return _DEVICE_FACE_REF_CACHE[key]


# ----------------------------------------------------------------------------
# Warp functions and kernels
# ----------------------------------------------------------------------------
@wp.func
def _face_tangent(coords: wp.array(dtype=wp.vec3d), faces: wp.array2d(dtype=wp.int32), f: int,
                  dN: wp.array3d(dtype=wp.float64), q: int, d: int) -> wp.vec3d:
    """Derivative of the position on face ``f`` along reference direction ``d``."""
    t = wp.vec3d()
    for a in range(faces.shape[1]):
        t += coords[faces[f, a]] * dN[q, a, d]
    return t


@wp.func
def face_area_vector(
    coords: wp.array(dtype=wp.vec3d),
    faces: wp.array2d(dtype=wp.int32),
    f: int,
    dN: wp.array3d(dtype=wp.float64),
    q: int,
) -> wp.vec3d:
    """Area-weighted normal :math:`\\partial\\mathbf x/\\partial s \\times \\partial\\mathbf x/\\partial t` of face ``f`` at point ``q``.

    Multiplied by the quadrature weight it is the vector area element
    :math:`\\mathbf n\\, d\\Gamma`; it points out of the domain for boundary
    faces oriented by :func:`rans_warp.mesh.topology.orient_boundary_faces`.

    Parameters
    ----------
    coords : warp.array
        Node coordinates (``vec3d``).
    faces : warp.array2d
        Face connectivity of one face type (``int32``).
    f : int
        Face index.
    dN : warp.array3d
        Face shape-function derivatives ``(n_q, n_nodes, 2)``.
    q : int
        Quadrature point.

    Returns
    -------
    wp.vec3d
        The vector area element at the point.
    """
    # tangents from a function of their own: the cross product needs their values in reverse mode
    return wp.cross(_face_tangent(coords, faces, f, dN, q, 0), _face_tangent(coords, faces, f, dN, q, 1))


@wp.func
def cell_jacobian(
    coords: wp.array(dtype=wp.vec3d),
    conn: wp.array2d(dtype=wp.int32),
    e: int,
    dN: wp.array3d(dtype=wp.float64),
    q: int,
) -> wp.mat33d:
    """Jacobian matrix :math:`\\partial\\mathbf x/\\partial\\boldsymbol\\xi` of cell ``e`` at quadrature point ``q``.

    Parameters
    ----------
    coords : warp.array
        Node coordinates (``vec3d``).
    conn : warp.array2d
        Connectivity of the cells of one type (``int32``).
    e : int
        Cell index.
    dN : warp.array3d
        Reference shape-function gradients ``(n_q, n_nodes, 3)``.
    q : int
        Quadrature point index.

    Returns
    -------
    warp.mat33d
        :math:`J_{ij} = \\sum_a x_{a,i}\\, \\partial N_a/\\partial\\xi_j`.
    """
    J = wp.mat33d()
    for a in range(conn.shape[1]):
        x = coords[conn[e, a]]
        g = wp.vec3d(dN[q, a, 0], dN[q, a, 1], dN[q, a, 2])
        J = J + wp.outer(x, g)
    return J


@wp.kernel
def _cell_volume_kernel(
    coords: wp.array(dtype=wp.vec3d),
    conn: wp.array2d(dtype=wp.int32),
    weights: wp.array(dtype=wp.float64),
    dN: wp.array3d(dtype=wp.float64),
    volume: wp.array(dtype=wp.float64),
    min_det: wp.array(dtype=wp.float64),
):
    e = wp.tid()
    v = wp.float64(0.0)
    md = wp.float64(1.0e300)
    for q in range(weights.shape[0]):
        d = wp.determinant(cell_jacobian(coords, conn, e, dN, q))
        v += weights[q] * d
        md = wp.min(md, d)
    volume[e] = v
    min_det[e] = md


@wp.kernel
def _nodal_volume_kernel(
    coords: wp.array(dtype=wp.vec3d),
    conn: wp.array2d(dtype=wp.int32),
    weights: wp.array(dtype=wp.float64),
    N: wp.array2d(dtype=wp.float64),
    dN: wp.array3d(dtype=wp.float64),
    out: wp.array(dtype=wp.float64),
):
    e, q = wp.tid()
    wdet = weights[q] * wp.determinant(cell_jacobian(coords, conn, e, dN, q))
    for a in range(conn.shape[1]):
        wp.atomic_add(out, conn[e, a], wdet * N[q, a])


@wp.kernel
def _qp_position_kernel(
    coords: wp.array(dtype=wp.vec3d),
    conn: wp.array2d(dtype=wp.int32),
    N: wp.array2d(dtype=wp.float64),
    out: wp.array2d(dtype=wp.vec3d),
):
    e, q = wp.tid()
    x = wp.vec3d()
    for a in range(conn.shape[1]):
        x = x + N[q, a] * coords[conn[e, a]]
    out[e, q] = x


@wp.kernel
def _qp_gradient_kernel(
    coords: wp.array(dtype=wp.vec3d),
    conn: wp.array2d(dtype=wp.int32),
    dN: wp.array3d(dtype=wp.float64),
    f: wp.array(dtype=wp.float64),
    grad: wp.array2d(dtype=wp.vec3d),
):
    e, q = wp.tid()
    jinv_t = wp.transpose(wp.inverse(cell_jacobian(coords, conn, e, dN, q)))
    g = wp.vec3d()
    for a in range(conn.shape[1]):
        ga = jinv_t * wp.vec3d(dN[q, a, 0], dN[q, a, 1], dN[q, a, 2])
        g = g + f[conn[e, a]] * ga
    grad[e, q] = g


@wp.func
def _signed_volume(coords: wp.array(dtype=wp.vec3d), conn: wp.array2d(dtype=wp.int32), e: int,
                   weights: wp.array(dtype=wp.float64), dN: wp.array3d(dtype=wp.float64)) -> wp.float64:
    v = wp.float64(0.0)
    for q in range(weights.shape[0]):
        v += weights[q] * wp.determinant(cell_jacobian(coords, conn, e, dN, q))
    return v


@wp.func
def _surface_area(coords: wp.array(dtype=wp.vec3d), conn: wp.array2d(dtype=wp.int32), e: int,
                  faces: wp.array2d(dtype=wp.int32)) -> wp.float64:
    s = wp.float64(0.0)
    for f in range(faces.shape[0]):
        d1 = coords[conn[e, faces[f, 1]]] - coords[conn[e, faces[f, 0]]]
        d2 = coords[conn[e, faces[f, 3]]] - coords[conn[e, faces[f, 2]]]
        s += wp.float64(0.5) * wp.length(wp.cross(d1, d2))
    return s


@wp.kernel
def _cell_width_kernel(
    coords: wp.array(dtype=wp.vec3d),
    conn: wp.array2d(dtype=wp.int32),
    weights: wp.array(dtype=wp.float64),
    dN: wp.array3d(dtype=wp.float64),
    faces: wp.array2d(dtype=wp.int32),
    out: wp.array(dtype=wp.float64),
):
    # sums from functions: the quotient needs their values in reverse mode (developer guide)
    e = wp.tid()
    out[e] = wp.abs(_signed_volume(coords, conn, e, weights, dN)) / _surface_area(coords, conn, e, faces)


# ----------------------------------------------------------------------------
# Python API (device)
# ----------------------------------------------------------------------------
def cell_widths(dmesh: DeviceMesh, cell_type: CellType, degree: int = 2, requires_grad: bool = False) -> wp.array:
    """Ratio of cell volume to surface area, :func:`cell_volume_to_surface`, by a differentiable kernel.

    Parameters
    ----------
    dmesh : DeviceMesh
        Mesh on a device.
    cell_type : CellType
        Which cells to evaluate.
    degree : int, optional
        Quadrature exactness degree of the volume (default 2).
    requires_grad : bool, optional
        Allocate the gradient of the result (for a tape).

    Returns
    -------
    warp.array
        ``float64`` array, one value per cell.
    """
    ct = CellType(cell_type)
    conn = dmesh.cells[ct]
    ref = device_reference(ct, degree, dmesh.device)
    # ends of the two vectors whose cross product is twice the face area vector
    pairs = [(n[0], n[1], n[0], n[2]) if ft == FaceType.TRI else (n[0], n[2], n[1], n[3]) for ft, n in CELL_INFO[ct].faces]
    faces = wp.array(np.array(pairs, dtype=np.int32), dtype=wp.int32, device=dmesh.device)
    out = wp.empty(conn.shape[0], dtype=wp.float64, device=dmesh.device, requires_grad=requires_grad)
    wp.launch(_cell_width_kernel, dim=conn.shape[0], inputs=[dmesh.coords, conn, ref.weights, ref.dN, faces],
              outputs=[out], device=dmesh.device)
    return out


def cell_volumes(dmesh: DeviceMesh, degree: int = 2) -> dict[CellType, tuple[wp.array, wp.array]]:
    """Signed volume and minimum Jacobian determinant of every cell.

    Parameters
    ----------
    dmesh : DeviceMesh
        Mesh on a device.
    degree : int, optional
        Quadrature exactness degree (default 2; exact for affine tets and
        for trilinear hexahedra, prisms and pyramids' volumes).

    Returns
    -------
    dict of CellType to (warp.array, warp.array)
        For each cell type, ``(volume, min_det)``: the signed volume and the
        smallest :math:`\\det J` over the quadrature points. A positive
        ``min_det`` means the cell is valid and correctly oriented at the
        quadrature points.
    """
    out = {}
    for ct, conn in dmesh.cells.items():
        ref = device_reference(ct, degree, dmesh.device)
        n = conn.shape[0]
        vol = wp.empty(n, dtype=wp.float64, device=dmesh.device)
        mdet = wp.empty(n, dtype=wp.float64, device=dmesh.device)
        wp.launch(
            _cell_volume_kernel, dim=n, inputs=[dmesh.coords, conn, ref.weights, ref.dN],
            outputs=[vol, mdet], device=dmesh.device,
        )
        out[ct] = (vol, mdet)
    return out


def nodal_volumes(dmesh: DeviceMesh, degree: int = 2) -> wp.array:
    """Lumped (dual) volume of every node: :math:`V_i = \\sum_e \\int_e N_i\\, d\\Omega`.

    These are the row sums of the consistent P1 mass matrix, used for the
    lumped mass matrix and the pseudo-time step.

    Parameters
    ----------
    dmesh : DeviceMesh
        Mesh on a device.
    degree : int, optional
        Quadrature exactness degree (default 2).

    Returns
    -------
    warp.array
        float64 array of shape ``(n_nodes,)``; it sums to the mesh volume.
    """
    out = wp.zeros(dmesh.n_nodes, dtype=wp.float64, device=dmesh.device)
    for ct, conn in dmesh.cells.items():
        ref = device_reference(ct, degree, dmesh.device)
        wp.launch(
            _nodal_volume_kernel, dim=(conn.shape[0], ref.weights.shape[0]),
            inputs=[dmesh.coords, conn, ref.weights, ref.N, ref.dN], outputs=[out], device=dmesh.device,
        )
    return out


def quadrature_points(dmesh: DeviceMesh, cell_type: CellType, degree: int = 2) -> wp.array:
    """Physical coordinates of the quadrature points of one cell type.

    Used, for example, to evaluate analytic source terms exactly at the
    quadrature points.

    Parameters
    ----------
    dmesh : DeviceMesh
        Mesh on a device.
    cell_type : CellType
        Which cells to evaluate.
    degree : int, optional
        Quadrature exactness degree (default 2).

    Returns
    -------
    warp.array
        ``vec3d`` array of shape ``(n_cells, n_q)``.
    """
    conn = dmesh.cells[CellType(cell_type)]
    ref = device_reference(cell_type, degree, dmesh.device)
    nq = ref.weights.shape[0]
    out = wp.empty((conn.shape[0], nq), dtype=wp.vec3d, device=dmesh.device)
    wp.launch(_qp_position_kernel, dim=(conn.shape[0], nq), inputs=[dmesh.coords, conn, ref.N], outputs=[out],
              device=dmesh.device)
    return out


def quadrature_gradients(
    dmesh: DeviceMesh, cell_type: CellType, nodal_values: wp.array, degree: int = 2
) -> wp.array:
    """Gradient of a P1 nodal field at every quadrature point of one cell type.

    Parameters
    ----------
    dmesh : DeviceMesh
        Mesh on a device.
    cell_type : CellType
        Which cells to evaluate.
    nodal_values : warp.array
        float64 nodal field, shape ``(n_nodes,)``.
    degree : int, optional
        Quadrature exactness degree (default 2).

    Returns
    -------
    warp.array
        ``vec3d`` array of shape ``(n_cells, n_q)``.
    """
    conn = dmesh.cells[CellType(cell_type)]
    ref = device_reference(cell_type, degree, dmesh.device)
    nq = ref.weights.shape[0]
    grad = wp.empty((conn.shape[0], nq), dtype=wp.vec3d, device=dmesh.device)
    wp.launch(
        _qp_gradient_kernel, dim=(conn.shape[0], nq), inputs=[dmesh.coords, conn, ref.dN, nodal_values],
        outputs=[grad], device=dmesh.device,
    )
    return grad


# ----------------------------------------------------------------------------
# Host helpers
# ----------------------------------------------------------------------------
def cell_volumes_numpy(
    coords: np.ndarray, conn: np.ndarray, cell_type: CellType, degree: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """NumPy reference implementation of :func:`cell_volumes` for one cell type.

    Parameters
    ----------
    coords : numpy.ndarray
        Node coordinates ``(n_nodes, 3)``.
    conn : numpy.ndarray
        Connectivity ``(n_cells, n_nodes_per_cell)``.
    cell_type : CellType
        Element type.
    degree : int, optional
        Quadrature exactness degree (default 2).

    Returns
    -------
    volume, min_det : numpy.ndarray
        Signed volumes and minimum Jacobian determinants, ``(n_cells,)`` each.
    """
    ref = reference_element(cell_type, degree)
    X = coords[conn]  # (ne, nv, 3)
    J = np.einsum("eai,qaj->eqij", X, ref.dN)
    det = np.linalg.det(J)
    return det @ ref.weights, det.min(axis=1)


def cell_volume_to_surface(coords: np.ndarray, conn: np.ndarray, cell_type: CellType, degree: int = 2) -> np.ndarray:
    """Ratio of cell volume to cell surface area, a cell length scale.

    The surface area sums the magnitudes of the face area vectors
    (:math:`\\tfrac12 \\mathbf d_1 \\times \\mathbf d_2` with the diagonals of
    a quadrilateral, the exact vector area of a bilinear face). A cube of side
    :math:`h` gives :math:`h/6`, a regular tetrahedron of edge :math:`h` gives
    :math:`h/(6\\sqrt 6)`.

    Parameters
    ----------
    coords : numpy.ndarray
        Node coordinates ``(n_nodes, 3)``.
    conn : numpy.ndarray
        Connectivity ``(n_cells, n_nodes_per_cell)``.
    cell_type : CellType
        Element type.
    degree : int, optional
        Quadrature exactness degree of the volume (default 2).

    Returns
    -------
    numpy.ndarray
        :math:`V_e / S_e`, shape ``(n_cells,)``.
    """
    conn = np.asarray(conn)
    vol = np.abs(cell_volumes_numpy(coords, conn, cell_type, degree)[0])
    area = np.zeros(len(conn))
    for ft, nodes in CELL_INFO[cell_type].faces:
        x = coords[conn[:, list(nodes)]]
        if ft == FaceType.TRI:
            a = 0.5 * np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
        else:
            a = 0.5 * np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 1])
        area += np.linalg.norm(a, axis=1)
    return vol / area


@dataclass
class OrientationReport:
    """Result of :func:`fix_orientation`.

    Attributes
    ----------
    flipped : dict of CellType to int
        Number of cells per type whose node order was reversed.
    invalid : dict of CellType to int
        Number of cells per type that still have a non-positive Jacobian
        determinant at some quadrature point after the fix (tangled or
        degenerate cells, which cannot be repaired by reordering).
    """

    flipped: dict[CellType, int] = field(default_factory=dict)
    invalid: dict[CellType, int] = field(default_factory=dict)

    @property
    def n_flipped(self) -> int:
        """int: Total number of reoriented cells."""
        return sum(self.flipped.values())

    @property
    def n_invalid(self) -> int:
        """int: Total number of invalid cells."""
        return sum(self.invalid.values())


def fix_orientation(
    mesh: UnstructuredMesh, device=None, degree: int = 2
) -> tuple[UnstructuredMesh, OrientationReport]:
    """Reverse the node order of negative-volume cells.

    Some mesh generators write cells with the opposite orientation
    convention. A cell with negative signed volume is mirrored with
    :attr:`~rans_warp.mesh.elements.CellInfo.mirror`; afterwards cells whose
    Jacobian determinant is still non-positive somewhere are counted as
    invalid.

    Parameters
    ----------
    mesh : UnstructuredMesh
        Input mesh (not modified).
    device : warp.context.Device or str, optional
        Device used for the computation.
    degree : int, optional
        Quadrature exactness degree (default 2).

    Returns
    -------
    mesh : UnstructuredMesh
        Mesh with every cell positively oriented (shares the coordinate
        array and boundary data with the input).
    report : OrientationReport
        Counts of flipped and invalid cells.
    """
    report = OrientationReport()
    dmesh = mesh.to_device(device)
    vols = cell_volumes(dmesh, degree)
    new_cells = {}
    for ct, conn in mesh.cells.items():
        vol = vols[ct][0].numpy()
        neg = vol < 0.0
        c = conn.copy()
        if np.any(neg):
            c[neg] = c[neg][:, list(CELL_INFO[ct].mirror)]
        report.flipped[ct] = int(neg.sum())
        new_cells[ct] = c
    fixed = UnstructuredMesh(mesh.coords, new_cells, mesh.faces, mesh.face_markers, mesh.markers)
    for ct, (_, mdet) in cell_volumes(fixed.to_device(device), degree).items():
        report.invalid[ct] = int((mdet.numpy() <= 0.0).sum())
    return fixed, report


def boundary_face_area_vectors(mesh: UnstructuredMesh) -> dict[FaceType, np.ndarray]:
    """Area-weighted normal vector of every boundary face.

    For a triangle :math:`\\tfrac12 (\\mathbf x_1 - \\mathbf x_0) \\times (\\mathbf x_2 - \\mathbf x_0)`;
    for a (possibly non-planar) bilinear quadrilateral the exact vector area
    :math:`\\tfrac12 (\\mathbf x_2 - \\mathbf x_0) \\times (\\mathbf x_3 - \\mathbf x_1)`.
    The direction follows the right-hand rule on the face node order.

    Parameters
    ----------
    mesh : UnstructuredMesh
        Mesh with boundary faces.

    Returns
    -------
    dict of FaceType to numpy.ndarray
        Area vectors, shape ``(n_faces, 3)`` per face type.
    """
    x = mesh.coords
    out = {}
    f = mesh.faces[FaceType.TRI]
    out[FaceType.TRI] = 0.5 * np.cross(x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]])
    f = mesh.faces[FaceType.QUAD]
    out[FaceType.QUAD] = 0.5 * np.cross(x[f[:, 2]] - x[f[:, 0]], x[f[:, 3]] - x[f[:, 1]])
    return out
