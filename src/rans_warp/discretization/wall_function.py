"""Friction of the wall function in the residual and its Jacobian (``BCKind.WALL_FUNCTION``).

A grid whose first nodes lie above the viscous sublayer cannot represent the velocity gradient at the wall. The
no-slip condition is then replaced by the shear stress of the law of the wall
(:mod:`rans_warp.physics.wall_function`). The velocity at the wall nodes is free: the weak form takes the flux of a
wall without mass flow, :math:`(0, p\\,\\mathbf n, 0, 0)`, and the traction :math:`-\\boldsymbol\\tau_w` of the wall on the
fluid,

.. math::

   R_i \\mathrel{+}= \\int_{\\Gamma_w}\\phi_i\\,(0,\\ \\boldsymbol\\tau_w,\\ \\boldsymbol\\tau_w\\cdot\\mathbf u_w,\\ 0)\\,d\\Gamma ,
   \\qquad \\boldsymbol\\tau_w = \\frac{\\mu_w}{h}\\,g(Re_h)\\,\\mathbf u_t .

:math:`\\tilde\\nu = 0` remains a strong condition at the wall nodes, as :math:`\\tilde\\nu = \\kappa u_\\tau y` holds down to
the wall, and the wall is adiabatic.

**Exchange state.** On a wall face :math:`\\boldsymbol\\tau_w = \\sum_a\\phi_a\\boldsymbol\\tau_a` is interpolated from
values at its nodes. Node :math:`a` takes the unknowns of its neighbor off the face, the node of the adjacent cell that
shares an edge with it (the mean of two at the apex of a pyramid), at its height :math:`h_a` above the face. The terms are
:math:`\\sum_a\\int\\phi_i\\phi_a\\,d\\Gamma\\,\\boldsymbol\\tau_a`, with the same mass matrix as the viscous stress of a layer
of hexahedra or prisms. In the viscous sublayer, :math:`\\boldsymbol\\tau_a = \\mu\\mathbf u/h`, the two therefore balance at zero
slip velocity, and the solution is that of a no-slip wall. The mean state of all off-face nodes instead (one stress per
face) hides variations from node to node along the wall from the friction: these oscillated behind the leading edge of a
flat plate.

**Implicit treatment.** The Jacobian receives the exact blocks

.. math::

   \\frac{\\partial R_i}{\\partial X_b} \\mathrel{+}= \\sum_a\\int_{\\Gamma_w}\\phi_i\\phi_a\\,d\\Gamma\\;
   \\frac{\\partial(0, \\boldsymbol\\tau_a, \\boldsymbol\\tau_a\\cdot\\mathbf u_w, 0)}{\\partial X_b} ,

whose nodes share a cell, so the sparsity does not change. The law of the wall is solved to round-off within every
evaluation and differentiated with the implicit function theorem; nothing is lagged between Newton steps.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import warp as wp

from rans_warp.mesh.connectivity import find_block
from rans_warp.mesh.elements import CELL_INFO, FaceType
from rans_warp.mesh.geometry import device_face_reference, face_area_vector
from rans_warp.mesh.mesh import DeviceMesh, UnstructuredMesh
from rans_warp.physics.variables import prim_from_cons, prim_tangent
from rans_warp.physics.viscous import ViscousParams
from rans_warp.physics.wall_function import (
    sa_y_plus, wall_shear_factor, wall_shear_partials, wall_traction, wall_traction_tangent,
)
from rans_warp.types import mat66d, vec6d

__all__ = ["WallFunctionFaces"]

_MAX_OFF = 2  # nodes off a face of a cell that share an edge with one of its nodes


# ----------------------------------------------------------------------------
# Kernels: sums are functions, as reverse mode needs their values (developer guide)
# ----------------------------------------------------------------------------
@wp.func
def _exchange_state(U: wp.array(dtype=vec6d), off: wp.array3d(dtype=wp.int32), f: int, a: int) -> vec6d:
    """Unknowns off the wall for node ``a`` of face ``f``."""
    if off[f, a, 1] < 0:
        return U[off[f, a, 0]]
    return wp.float64(0.5) * (U[off[f, a, 0]] + U[off[f, a, 1]])


@wp.func
def _exchange_position(coords: wp.array(dtype=wp.vec3d), off: wp.array3d(dtype=wp.int32), f: int, a: int) -> wp.vec3d:
    if off[f, a, 1] < 0:
        return coords[off[f, a, 0]]
    return wp.float64(0.5) * (coords[off[f, a, 0]] + coords[off[f, a, 1]])


@wp.func
def _face_normal(coords: wp.array(dtype=wp.vec3d), faces: wp.array2d(dtype=wp.int32), f: int,
                 weights: wp.array(dtype=wp.float64), dN: wp.array3d(dtype=wp.float64)) -> wp.vec3d:
    """Mean outward area vector :math:`\\int\\mathbf n\\,d\\Gamma` of a face."""
    s = wp.vec3d()
    for q in range(weights.shape[0]):
        s += weights[q] * face_area_vector(coords, faces, f, dN, q)
    return s


@wp.func
def _mass(coords: wp.array(dtype=wp.vec3d), faces: wp.array2d(dtype=wp.int32), f: int, i: int, a: int,
          weights: wp.array(dtype=wp.float64), N: wp.array2d(dtype=wp.float64),
          dN: wp.array3d(dtype=wp.float64)) -> wp.float64:
    """:math:`\\int\\phi_i\\phi_a\\,d\\Gamma` on a face."""
    s = wp.float64(0.0)
    for q in range(weights.shape[0]):
        s += weights[q] * N[q, i] * N[q, a] * wp.length(face_area_vector(coords, faces, f, dN, q))
    return s


@wp.func
def _primitive(X: vec6d, vs: int) -> vec6d:
    if vs != 0:
        return X
    return prim_from_cons(X)


@wp.kernel
def _friction_residual_kernel(
    coords: wp.array(dtype=wp.vec3d),
    faces: wp.array2d(dtype=wp.int32),
    off: wp.array3d(dtype=wp.int32),
    uw: wp.array(dtype=wp.vec3d),
    weights: wp.array(dtype=wp.float64),
    N: wp.array2d(dtype=wp.float64),
    dN: wp.array3d(dtype=wp.float64),
    U: wp.array(dtype=vec6d),
    vs: int,
    vp: ViscousParams,
    R: wp.array(dtype=vec6d),
):
    """Friction that belongs to node ``a`` of face ``f``, added to all nodes of the face."""
    f, a = wp.tid()
    n = wp.normalize(_face_normal(coords, faces, f, weights, dN))
    h = wp.dot(n, coords[faces[f, a]] - _exchange_position(coords, off, f, a))
    t = wall_traction(_primitive(_exchange_state(U, off, f, a), vs), uw[f], n, h, vp)
    F = vec6d(wp.float64(0.0), t[0], t[1], t[2], wp.dot(t, uw[f]), wp.float64(0.0))
    for i in range(faces.shape[1]):
        wp.atomic_add(R, faces[f, i], _mass(coords, faces, f, i, a, weights, N, dN) * F)


@wp.kernel(enable_backward=False)
def _friction_jacobian_kernel(
    coords: wp.array(dtype=wp.vec3d),
    faces: wp.array2d(dtype=wp.int32),
    off: wp.array3d(dtype=wp.int32),
    uw: wp.array(dtype=wp.vec3d),
    weights: wp.array(dtype=wp.float64),
    N: wp.array2d(dtype=wp.float64),
    dN: wp.array3d(dtype=wp.float64),
    U: wp.array(dtype=vec6d),
    vs: int,
    vp: ViscousParams,
    offsets: wp.array(dtype=wp.int32),
    columns: wp.array(dtype=wp.int32),
    values: wp.array(dtype=mat66d),
):
    f, a = wp.tid()
    n = wp.normalize(_face_normal(coords, faces, f, weights, dN))
    h = wp.dot(n, coords[faces[f, a]] - _exchange_position(coords, off, f, a))
    X = _exchange_state(U, off, f, a)
    Q = _primitive(X, vs)
    v = wp.vec3d(Q[1], Q[2], Q[3]) - uw[f]
    ut = v - wp.dot(v, n) * n
    sh = wall_shear_partials(Q[0], wp.dot(ut, ut), Q[4], h, vp)
    share = wp.float64(1.0)  # of one node in the exchange state
    if off[f, a, 1] >= 0:
        share = wp.float64(0.5)
    B = mat66d()
    for c in range(5):  # nu_tilde does not enter
        dX = vec6d()
        dX[c] = share
        dQ = dX
        if vs == 0:
            dQ = prim_tangent(X, dX)
        dt = wall_traction_tangent(sh, ut, n, dQ)
        for k in range(3):
            B[1 + k, c] = dt[k]
        B[4, c] = wp.dot(dt, uw[f])
    for i in range(faces.shape[1]):
        Bi = _mass(coords, faces, f, i, a, weights, N, dN) * B
        for b in range(off.shape[2]):
            if off[f, a, b] >= 0:
                wp.atomic_add(values, find_block(offsets, columns, faces[f, i], off[f, a, b]), Bi)


@wp.kernel(enable_backward=False)
def _y_plus_kernel(
    coords: wp.array(dtype=wp.vec3d),
    faces: wp.array2d(dtype=wp.int32),
    off: wp.array3d(dtype=wp.int32),
    uw: wp.array(dtype=wp.vec3d),
    weights: wp.array(dtype=wp.float64),
    N: wp.array2d(dtype=wp.float64),
    dN: wp.array3d(dtype=wp.float64),
    U: wp.array(dtype=vec6d),
    vs: int,
    vp: ViscousParams,
    weighted: wp.array(dtype=wp.float64),
    area: wp.array(dtype=wp.float64),
):
    f, a = wp.tid()
    g = _face_normal(coords, faces, f, weights, dN)
    n = wp.normalize(g)
    h = wp.dot(n, coords[faces[f, a]] - _exchange_position(coords, off, f, a))
    Q = _primitive(_exchange_state(U, off, f, a), vs)
    v = wp.vec3d(Q[1], Q[2], Q[3]) - uw[f]
    ut = v - wp.dot(v, n) * n
    y = sa_y_plus(wall_shear_factor(Q[0], wp.dot(ut, ut), Q[4], h, vp)[1])
    wp.atomic_add(weighted, faces[f, a], wp.length(g) * y)
    wp.atomic_add(area, faces[f, a], wp.length(g))


# ----------------------------------------------------------------------------
# Face tables
# ----------------------------------------------------------------------------
def _off_face_nodes(faces: np.ndarray, own: np.ndarray) -> np.ndarray:
    """Neighbors of the face nodes in the owner cell that are not on the face, ``(nf, nodes per face, 2)``, ``-1`` padded.

    ``own (nf, 8)`` holds the nodes of the owner cells, ``-1`` padded; their number gives the cell type.
    """
    out = np.full((*faces.shape, _MAX_OFF), -1, dtype=np.int32)
    size = np.sum(own >= 0, axis=1)
    for info in CELL_INFO.values():
        sel = np.nonzero(size == info.n_nodes)[0]
        if len(sel) == 0:
            continue
        edge = np.zeros((info.n_nodes, info.n_nodes), dtype=bool)
        for _, nodes in info.faces:
            edge[nodes, np.roll(nodes, -1)] = edge[np.roll(nodes, -1), nodes] = True
        cells = own[sel, :info.n_nodes]
        on = cells[:, None, :] == faces[sel][:, :, None]  # (m, face node, cell node)
        keep = edge[np.argmax(on, axis=2)] & ~on.any(axis=1)[:, None, :]
        order = np.argsort(~keep, axis=2, kind="stable")[:, :, :_MAX_OFF]
        nodes = np.take_along_axis(np.broadcast_to(cells[:, None, :], keep.shape), order, axis=2)
        out[sel] = np.where(np.take_along_axis(keep, order, axis=2), nodes, -1)
    return out


class WallFunctionFaces:
    """Faces with a wall function, and their terms in the residual and the Jacobian.

    Parameters
    ----------
    mesh : UnstructuredMesh
        The mesh.
    owners : mapping of FaceType to numpy.ndarray
        Nodes of the owner cell of every boundary face, ``(n_faces, 8)``, ``-1`` padded.
    markers : sequence of str
        Markers with a wall function.
    wall_velocity : mapping of str to sequence of float
        Velocity of moving walls, in units of the free-stream speed of sound (default: at rest).
    degree : int
        Degree of the face quadrature.
    device : warp.context.Device or str, optional
        Device.

    Attributes
    ----------
    n_faces : int
        Number of faces.
    """

    def __init__(self, mesh: UnstructuredMesh, owners: Mapping[FaceType, np.ndarray], markers: Sequence[str],
                 wall_velocity: Mapping[str, Sequence[float]], degree: int, device=None):
        self._degree = degree
        self._device = wp.get_device(device)
        self._n_nodes = mesh.n_nodes
        self._tables: dict[FaceType, tuple[wp.array, wp.array, wp.array]] = {}
        ids = [mesh.marker_index(m) for m in markers]
        velocity = np.zeros((max(ids, default=-1) + 1, 3))
        for i, m in zip(ids, markers):
            velocity[i] = wall_velocity.get(m, (0.0, 0.0, 0.0))
        for ft, own in owners.items():
            sel = np.isin(mesh.face_markers[ft], ids)
            if not sel.any():
                continue
            faces = mesh.faces[ft][sel]
            self._tables[ft] = (
                wp.array(faces, dtype=wp.int32, device=self._device),
                wp.array(_off_face_nodes(faces, own[sel]), dtype=wp.int32, device=self._device),
                wp.array(velocity[mesh.face_markers[ft][sel]], dtype=wp.vec3d, device=self._device),
            )
        self.n_faces = sum(len(t[0]) for t in self._tables.values())

    def _launch(self, kernel, dmesh: DeviceMesh, U: wp.array, vs: int, vp: ViscousParams, inputs: list, outputs: list) -> None:
        for ft, (faces, off, uw) in self._tables.items():
            ref = device_face_reference(ft, self._degree, self._device)
            wp.launch(kernel, dim=faces.shape,
                      inputs=[dmesh.coords, faces, off, uw, ref.weights, ref.N, ref.dN, U, vs, vp, *inputs],
                      outputs=outputs, device=self._device)

    def add_residual(self, dmesh: DeviceMesh, U: wp.array, vs: int, vp: ViscousParams, R: wp.array) -> None:
        """Add the friction to the residual.

        Parameters
        ----------
        dmesh : DeviceMesh
            Mesh on the device (its node positions are read).
        U : warp.array
            Nodal unknowns (``vec6d``).
        vs : int
            0 for conservative, 1 for primitive unknowns.
        vp : ViscousParams
            Transport properties.
        R : warp.array
            ``vec6d`` residual per node, updated.
        """
        self._launch(_friction_residual_kernel, dmesh, U, vs, vp, [], [R])

    def add_jacobian(self, dmesh: DeviceMesh, U: wp.array, vs: int, vp: ViscousParams, offsets: wp.array,
                     columns: wp.array, values: wp.array) -> None:
        """Add the derivatives of :meth:`add_residual` to a block matrix.

        Parameters
        ----------
        dmesh, U, vs, vp
            As in :meth:`add_residual`.
        offsets, columns : warp.array
            Structure of the matrix, with sorted columns.
        values : warp.array
            ``mat66d`` blocks, updated.
        """
        self._launch(_friction_jacobian_kernel, dmesh, U, vs, vp, [offsets, columns], [values])

    def y_plus(self, dmesh: DeviceMesh, U: wp.array, vs: int, vp: ViscousParams) -> np.ndarray:
        """:math:`y^+ = u_\\tau h/\\nu_w` of the exchange states, averaged over the faces of each node.

        Parameters
        ----------
        dmesh, U, vs, vp
            As in :meth:`add_residual`.

        Returns
        -------
        numpy.ndarray
            ``(n_nodes,)``, zero away from the wall functions.
        """
        s, area = (wp.zeros(self._n_nodes, dtype=wp.float64, device=self._device) for _ in range(2))
        self._launch(_y_plus_kernel, dmesh, U, vs, vp, [], [s, area])
        A = area.numpy()
        return s.numpy() / np.where(A > 0.0, A, 1.0)
