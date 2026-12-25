"""Mesh motion: displacement of the volume nodes for given displacements of wall nodes (milestone M13).

Inverse-distance weighting after :cite:t:`luke2012`. Every node :math:`i` of the moving surface carries the affine
motion :math:`\\mathbf u_i + F_i(\\mathbf x-\\mathbf x_i)` of the surface around it, and a volume node takes their mean

.. math::

   \\delta\\mathbf x = \\frac{\\sum_i w_i\\,[\\mathbf u_i + F_i(\\mathbf x-\\mathbf x_i)]}{\\sum_i w_i + \\sum_j w_j},
   \\qquad w_i = \\frac{A_i}{d_i^3}\\Big(1 + \\frac{\\ell^2}{d_i^2}\\Big),\\quad d_i = |\\mathbf x-\\mathbf x_i| ,

with :math:`A_i` the lumped surface area. The second sum runs over the nodes of the fixed boundaries, whose displacement
is zero. Below the distance :math:`\\ell` the weights fall with :math:`d^{-5}`, so the cells of a boundary layer follow
the nearest part of the wall.

:math:`F` of a surface face maps its tangents as its nodes move, and its normal so that it stays normal:

.. math::

   F = G - (G^T\\mathbf n)\\,\\mathbf n^T, \\qquad G = \\sum_a \\mathbf u_a\\,(\\nabla_\\Gamma\\phi_a)^T ;

the nodal value is the area-weighted mean over the faces. Luke et al. use a rotation there. This form is its linearization
(:math:`F=\\boldsymbol\\omega\\times` for a small rotation) and carries in-plane stretching too.

The displacement is therefore a **linear function of the surface displacement with coefficients that depend on the original
mesh only**: :math:`\\delta\\mathbf x = W\\mathbf u`. :meth:`MeshMotion.transpose` applies :math:`W^T` exactly, which
turns a gradient in all node positions into one in the surface nodes, and the same :math:`W` gives the mode shapes
of a linearized unsteady solver. No linear system is solved. The price is that large rotations are not exact: the
height of the first cells grows by :math:`1/\\cos\\theta`, or 1.5 % at 10 degrees.

Nodes of a symmetry plane stay in it: the moving and fixed surfaces are mirrored at the plane.

The sums are evaluated directly, volume nodes times surface nodes. ONERA M6 with 46,417 nodes,
1,453 of them on the wall, takes about a second on a CPU core. A million nodes with 50,000 on the wall are 400 times as many terms, which
is meant for a GPU.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import warp as wp

from rans_warp.mesh.elements import FaceType
from rans_warp.mesh.geometry import cell_volumes
from rans_warp.mesh.mesh import UnstructuredMesh

__all__ = ["MeshMotion", "displace_mesh", "marker_planes"]


@wp.func
def _weight(r: wp.vec3d, area: wp.float64, l2: wp.float64) -> wp.float64:
    d2 = wp.dot(r, r)
    return area * (wp.float64(1.0) + l2 / d2) / (d2 * wp.sqrt(d2))


@wp.kernel(enable_backward=False)
def _weight_sum_kernel(X: wp.array(dtype=wp.vec3d), S: wp.array(dtype=wp.mat33d), t: wp.array(dtype=wp.vec3d),
                       Xs: wp.array(dtype=wp.vec3d), area: wp.array(dtype=wp.float64), l2: wp.float64,
                       out: wp.array(dtype=wp.float64)):
    v = wp.tid()
    s = wp.float64(0.0)
    for k in range(S.shape[0]):
        x = S[k] * X[v] + t[k]
        for i in range(Xs.shape[0]):
            s += _weight(x - Xs[i], area[i], l2)
    out[v] = s


@wp.kernel(enable_backward=False)
def _motion_kernel(X: wp.array(dtype=wp.vec3d), S: wp.array(dtype=wp.mat33d), t: wp.array(dtype=wp.vec3d),
                   Xs: wp.array(dtype=wp.vec3d), area: wp.array(dtype=wp.float64), l2: wp.float64,
                   total: wp.array(dtype=wp.float64), u: wp.array(dtype=wp.vec3d), F: wp.array(dtype=wp.mat33d),
                   out: wp.array(dtype=wp.vec3d)):
    v = wp.tid()
    acc = wp.vec3d()
    for k in range(S.shape[0]):
        x = S[k] * X[v] + t[k]
        s = wp.vec3d()
        for i in range(Xs.shape[0]):
            r = x - Xs[i]
            s += _weight(r, area[i], l2) * (u[i] + F[i] * r)
        acc += S[k] * s
    out[v] = acc / total[v]


@wp.kernel(enable_backward=False)
def _motion_transpose_kernel(X: wp.array(dtype=wp.vec3d), S: wp.array(dtype=wp.mat33d), t: wp.array(dtype=wp.vec3d),
                             Xs: wp.array(dtype=wp.vec3d), area: wp.array(dtype=wp.float64), l2: wp.float64,
                             total: wp.array(dtype=wp.float64), y: wp.array(dtype=wp.vec3d),
                             ubar: wp.array(dtype=wp.vec3d), Fbar: wp.array(dtype=wp.mat33d)):
    i = wp.tid()
    a = wp.vec3d()
    B = wp.mat33d()
    for v in range(X.shape[0]):
        for k in range(S.shape[0]):
            r = S[k] * X[v] + t[k] - Xs[i]
            z = (_weight(r, area[i], l2) / total[v]) * (S[k] * y[v])  # the reflections are symmetric matrices
            a += z
            B += wp.outer(z, r)
    ubar[i] = a
    Fbar[i] = B


def marker_planes(mesh: UnstructuredMesh, marker: str, tol: float = 1e-8, max_planes: int = 6
                  ) -> list[tuple[np.ndarray, float, np.ndarray]] | None:
    """The planes a marker consists of (both side planes of a quasi-2-D mesh are often one marker).

    Parameters
    ----------
    mesh : UnstructuredMesh
        The mesh.
    marker : str
        Marker name.
    tol : float, optional
        Largest distance of a node from its plane, relative to the size of the marker.
    max_planes : int, optional
        A marker with more planes counts as curved.

    Returns
    -------
    list of (numpy.ndarray, float, numpy.ndarray) or None
        Unit normal :math:`\\mathbf n`, offset :math:`c` of :math:`\\mathbf n\\cdot\\mathbf x=c` and the nodes of every
        plane; ``None`` for a curved or empty marker.
    """
    faces = [f for f in mesh.marker_faces(marker).values() if len(f)]
    if not faces:
        return None
    x = mesh.coords
    # diagonals of the faces: their cross product is the area vector of triangles and quadrilaterals
    vec = np.concatenate([np.cross(x[f[:, 2]] - x[f[:, 0]], x[f[:, -1]] - x[f[:, 1]]) for f in faces])
    padded = np.concatenate([f[:, [0, 1, 2, f.shape[1] - 1]] for f in faces])
    nodes = np.unique(padded)
    size = np.linalg.norm(np.ptp(x[nodes], axis=0))
    left = np.linalg.norm(vec, axis=1)
    out = []
    while np.any(left >= 0.0):
        if len(out) == max_planes:
            return None
        f = int(np.argmax(left))  # the largest face left has the most accurate normal
        if left[f] == 0.0:  # collapsed faces only
            break
        n = vec[f] / left[f]
        axis = np.argmax(np.abs(n))
        n = n * np.sign(n[axis])
        if abs(n[axis] - 1.0) < 1e-12:  # a coordinate plane, without round-off
            n = np.eye(3)[axis]
        c = float(x[padded[f]].mean(axis=0) @ n)
        on = np.all(np.abs(x[padded] @ n - c) <= tol * size, axis=1)
        if not on[f]:
            return None
        out.append((n, c, np.unique(padded[on])))
        left[on] = -1.0
    return out


def displace_mesh(mesh: UnstructuredMesh, dx: np.ndarray, device=None, check: bool = True) -> UnstructuredMesh:
    """The mesh with displaced nodes.

    Parameters
    ----------
    mesh : UnstructuredMesh
        The mesh (not modified).
    dx : numpy.ndarray
        Displacement ``(n_nodes, 3)``.
    device : warp.context.Device or str, optional
        Device of the check.
    check : bool, optional
        Require a positive Jacobian determinant at the quadrature points of every cell (default).

    Returns
    -------
    UnstructuredMesh
        New coordinates; connectivity and markers are shared with ``mesh``.

    Raises
    ------
    ValueError
        If cells are inverted.
    """
    out = replace(mesh, coords=mesh.coords + dx)
    if check:
        bad = sum(int(np.sum(~(det.numpy() > 0.0))) for _, det in cell_volumes(out.to_device(device)).values())
        if bad:
            raise ValueError(f"the displacement inverts {bad} of {mesh.n_cells} cells")
    return out


class MeshMotion:
    """Linear map from the displacement of moving walls to that of all nodes.

    Parameters
    ----------
    mesh : UnstructuredMesh
        The undeformed mesh.
    moving : sequence of str
        Markers whose nodes are displaced.
    symmetry : sequence of str, optional
        Markers of one or more planes, whose nodes stay in their plane and slide along it.
    fixed : sequence of str, optional
        Markers that stay in place (default: all others). Markers that are in none of the three groups move
        with the volume.
    transition : float, optional
        Distance :math:`\\ell` between local and global weighting (default: half the diagonal of the
        bounding box of the moving walls).
    device : warp.context.Device or str, optional
        Device of the sums.

    Attributes
    ----------
    nodes : numpy.ndarray
        Moving nodes, sorted: the rows of every surface array.
    areas : numpy.ndarray
        Lumped area of the moving nodes.
    normals : numpy.ndarray
        Area-weighted unit normals at the moving nodes, out of the fluid.

    Raises
    ------
    ValueError
        If the moving markers have no faces, a symmetry marker is curved or coplanar with a moving face, or a
        marker is in two groups.

    Notes
    -----
    A moving node on a symmetry plane is held in the plane: the normal component of its displacement is ignored,
    and its gradient is zero.
    """

    def __init__(self, mesh: UnstructuredMesh, moving: Sequence[str], symmetry: Sequence[str] = (),
                 fixed: Sequence[str] | None = None, transition: float | None = None, device=None):
        counts = mesh.marker_face_counts()
        moving, symmetry = list(moving), [m for m in symmetry if counts.get(m, 0)]
        if fixed is None:
            fixed = [m for m in counts if m not in moving and m not in symmetry]
        groups = moving + symmetry + list(fixed)
        if len(set(groups)) != len(groups):
            raise ValueError("a marker is in more than one of moving, symmetry and fixed")
        for m in groups:
            mesh.marker_index(m)  # raises for unknown names
        if not any(counts.get(m, 0) for m in moving):
            raise ValueError(f"no faces on the moving markers {moving}")
        self.mesh, self.device = mesh, wp.get_device(device)
        self.moving, self.symmetry, self.fixed = moving, symmetry, list(fixed)
        n = mesh.n_nodes
        self.nodes = mesh.boundary_nodes(moving)
        self._surface(moving)
        x = mesh.coords[self.nodes]

        size = np.linalg.norm(np.ptp(x, axis=0))
        planes, self._planes = [], []
        for m in symmetry:
            found = marker_planes(mesh, m)
            if found is None:
                raise ValueError(f"symmetry marker {m!r} is not planar")
            for normal, c, nodes in found:
                if any(np.any(np.all(np.abs(mesh.coords[f] @ normal - c) < 1e-8 * size, axis=1)) for f in self._faces):
                    raise ValueError(f"moving faces lie in the plane of symmetry marker {m!r}; make it a fixed marker")
                self._planes.append((nodes, normal))
                planes.append((normal, c))
        images = self._reflections(planes)

        is_moving = np.zeros(n, dtype=bool)
        is_moving[self.nodes] = True
        still = mesh.boundary_nodes(self.fixed) if self.fixed else np.zeros(0, dtype=np.int32)
        still = still[~is_moving[still]]
        area = np.zeros(n)
        for f, a, _, _ in self._face_geometry(self.fixed):
            np.add.at(area, f, np.repeat(a[:, None] / f.shape[1], f.shape[1], axis=1))
        free = ~is_moving
        free[still] = False
        self._free = np.nonzero(free)[0]
        if transition is None:
            transition = 0.5 * float(size)
        if not transition > 0.0:
            raise ValueError("transition must be positive")

        def vec(a):
            return wp.array(a, dtype=wp.vec3d, device=self.device)

        def scal(a):
            return wp.array(a, dtype=wp.float64, device=self.device)

        self._X = vec(mesh.coords[self._free])
        self._S = wp.array(np.array([s for s, _ in images]), dtype=wp.mat33d, device=self.device)
        self._t = vec(np.array([t for _, t in images]))
        self._l2 = wp.float64(transition**2)
        self._Xs, self._As = vec(x), scal(self.areas)
        total = np.zeros(len(self._free))
        for pos, a in ((self._Xs, self._As), (vec(mesh.coords[still]), scal(area[still]))):
            if pos.shape[0] and len(total):
                out = wp.empty(len(total), dtype=wp.float64, device=self.device)
                wp.launch(_weight_sum_kernel, dim=len(total), inputs=[self._X, self._S, self._t, pos, a, self._l2],
                          outputs=[out], device=self.device)
                total += out.numpy()
        self._total = scal(total)

    # -- set-up ----------------------------------------------------------------
    def _face_geometry(self, markers):
        """Faces, areas, unit normals and surface gradients ``(m, nn, 3)`` of the shape functions at the center."""
        mesh = self.mesh
        ids = [mesh.marker_index(m) for m in markers]
        for ft, faces in mesh.faces.items():
            f = faces[np.isin(mesh.face_markers[ft], ids)] if len(faces) else faces
            if len(f) == 0:
                continue
            if ft == FaceType.TRI:
                ds, dt, size = np.array([-1.0, 1.0, 0.0]), np.array([-1.0, 0.0, 1.0]), 0.5
            else:
                ds, dt, size = np.array([-0.5, 0.5, 0.5, -0.5]), np.array([-0.5, -0.5, 0.5, 0.5]), 1.0
            X = mesh.coords[f]
            t1, t2 = np.einsum("a,mai->mi", ds, X), np.einsum("a,mai->mi", dt, X)
            c = np.cross(t1, t2)
            j = np.linalg.norm(c, axis=1)
            keep = j > 0.0  # collapsed faces have no plane
            f, t1, t2, c, j = f[keep], t1[keep], t2[keep], c[keep], j[keep]
            normal = c / j[:, None]
            b1, b2 = np.cross(t2, normal) / j[:, None], np.cross(normal, t1) / j[:, None]
            yield f, size * j, normal, ds[None, :, None] * b1[:, None, :] + dt[None, :, None] * b2[:, None, :]

    def _surface(self, moving) -> None:
        position = np.full(self.mesh.n_nodes, -1)
        position[self.nodes] = np.arange(len(self.nodes))
        self.areas, self.normals = np.zeros(len(self.nodes)), np.zeros((len(self.nodes), 3))
        self._faces, self._gradients = [], []
        for f, a, normal, g in self._face_geometry(moving):
            loc, nn = position[f], f.shape[1]
            share = np.repeat(a[:, None] / nn, nn, axis=1)
            np.add.at(self.areas, loc, share)
            np.add.at(self.normals, loc, share[:, :, None] * normal[:, None, :])
            self._faces.append(f)
            self._gradients.append((loc, share, normal, g))
        self.normals /= np.maximum(np.linalg.norm(self.normals, axis=1), 1e-300)[:, None]
        if np.any(self.areas <= 0.0):
            raise ValueError("moving nodes without surface area")

    @staticmethod
    def _reflections(planes) -> list[tuple[np.ndarray, np.ndarray]]:
        """Identity, the reflection at every plane, and their products for perpendicular planes."""
        images, normals = [(np.eye(3), np.zeros(3))], [[]]
        for n, c in planes:
            S, t = np.eye(3) - 2.0 * np.outer(n, n), 2.0 * c * n
            for (S0, t0), used in list(zip(images, normals)):
                if all(abs(n @ m) < 1e-8 for m in used):
                    images.append((S @ S0, S @ t0 + t))
                    normals.append([*used, n])
        return images

    def _in_plane(self, v: np.ndarray) -> np.ndarray:
        """Remove the normal components at the nodes of the symmetry planes (a symmetric projection)."""
        for nodes, normal in self._planes:
            v[nodes] -= (v[nodes] @ normal)[:, None] * normal
        return v

    # -- the linear map --------------------------------------------------------
    def _deformation(self, u: np.ndarray) -> np.ndarray:
        """Nodal ``F`` of a surface displacement."""
        F = np.zeros((len(self.nodes), 3, 3))
        for loc, share, normal, g in self._gradients:
            G = np.einsum("mai,maj->mij", u[loc], g)
            G -= np.einsum("mki,mk,mj->mij", G, normal, normal)
            np.add.at(F, loc, share[:, :, None, None] * G[:, None])
        return F / self.areas[:, None, None]

    def _deformation_transpose(self, Fbar: np.ndarray) -> np.ndarray:
        out = np.zeros((len(self.nodes), 3))
        Fbar = Fbar / self.areas[:, None, None]
        for loc, share, normal, g in self._gradients:
            B = np.einsum("ma,maij->mij", share, Fbar[loc])
            B -= np.einsum("mk,mij,mj->mki", normal, B, normal)
            np.add.at(out, loc, np.einsum("mij,maj->mai", B, g))
        return out

    def _check(self, v, n: int) -> np.ndarray:
        v = np.array(v, dtype=np.float64)
        if v.shape != (n, 3):
            raise ValueError(f"expected shape {(n, 3)}, got {v.shape}")
        return v

    def displacement(self, u: np.ndarray) -> np.ndarray:
        """Displacement of all nodes, :math:`W\\mathbf u`.

        Parameters
        ----------
        u : numpy.ndarray
            Displacement of the moving nodes, ``(len(nodes), 3)``, in the order of :attr:`nodes`.

        Returns
        -------
        numpy.ndarray
            ``(n_nodes, 3)``; equal to ``u`` at the moving nodes and zero at the fixed ones.
        """
        out = np.zeros((self.mesh.n_nodes, 3))
        out[self.nodes] = self._check(u, len(self.nodes))
        u = self._in_plane(out)[self.nodes]
        if len(self._free):
            v = wp.empty(len(self._free), dtype=wp.vec3d, device=self.device)
            wp.launch(_motion_kernel, dim=len(self._free),
                      inputs=[self._X, self._S, self._t, self._Xs, self._As, self._l2, self._total,
                              wp.array(u, dtype=wp.vec3d, device=self.device),
                              wp.array(self._deformation(u), dtype=wp.mat33d, device=self.device)],
                      outputs=[v], device=self.device)
            out[self._free] = v.numpy()
        return self._in_plane(out)

    def transpose(self, xbar: np.ndarray) -> np.ndarray:
        """Gradient in the moving nodes from one in all nodes, :math:`W^T\\bar{\\mathbf x}`.

        Parameters
        ----------
        xbar : numpy.ndarray
            ``(n_nodes, 3)``.

        Returns
        -------
        numpy.ndarray
            ``(len(nodes), 3)``.
        """
        x = self._in_plane(self._check(xbar, self.mesh.n_nodes))
        out = np.zeros_like(x)
        ub = x[self.nodes]
        if len(self._free):
            a = wp.empty(len(self.nodes), dtype=wp.vec3d, device=self.device)
            B = wp.empty(len(self.nodes), dtype=wp.mat33d, device=self.device)
            wp.launch(_motion_transpose_kernel, dim=len(self.nodes),
                      inputs=[self._X, self._S, self._t, self._Xs, self._As, self._l2, self._total,
                              wp.array(x[self._free], dtype=wp.vec3d, device=self.device)],
                      outputs=[a, B], device=self.device)
            ub = ub + a.numpy() + self._deformation_transpose(B.numpy())
        out[self.nodes] = ub
        return self._in_plane(out)[self.nodes]
