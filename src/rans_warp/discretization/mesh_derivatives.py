"""Derivatives of the residual with respect to the node positions (milestone M13).

Shape gradients need :math:`(\\partial R/\\partial\\mathbf x)^T w`, and the linearized frequency-domain
solver :math:`(\\partial R/\\partial\\mathbf x)\\,\\hat{\\mathbf x}`, both at a fixed state. The residual depends on
the coordinates through the kernels, through tables computed once per mesh (cell widths of the shock capturing,
owner-cell gradients at open boundaries) and through the wall distance :math:`d(\\mathbf x)`:

.. math::

   \\frac{dR}{d\\mathbf x} = \\frac{\\partial R}{\\partial\\mathbf x}\\Big|_d
   + \\frac{\\partial R}{\\partial d}\\,\\frac{\\partial d}{\\partial\\mathbf x} .

* :func:`residual_mesh_transpose` is exact: reverse mode through the residual and the tables
  (:class:`~rans_warp.discretization.linearization.ResidualTape`), and the derivative of the distance to the
  closest wall point (:class:`~rans_warp.mesh.wall_distance.WallProjection`).
* :func:`residual_mesh_product` is a fourth-order central difference along one displacement field, as Warp has no
  forward mode. The step is relative to the cells: it follows from the largest strain of a mesh edge.

Both take serial and partitioned discretizations and use the global numbering. The wall distance of a partition
depends on walls outside it, so its derivative is always taken on the global mesh.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from rans_warp.discretization.linearization import ResidualTape
from rans_warp.mesh.mesh import UnstructuredMesh
from rans_warp.mesh.wall_distance import WallProjection, wall_projection
from rans_warp.types import vec6d

__all__ = ["edge_strain", "mesh_wall_projection", "residual_mesh_product", "residual_mesh_transpose"]


def _pieces(disc, U) -> list[tuple]:
    """``(discretization, state, global nodes, number of owned nodes)`` of every partition."""
    if hasattr(disc, "parts"):
        return [(d, x, p.global_nodes, p.n_owned) for p, d, x in zip(disc.pmesh.parts, disc.parts, U.parts)]
    n = disc.mesh.n_nodes
    return [(disc, U, np.arange(n), n)]


def mesh_wall_projection(disc) -> WallProjection | None:
    """Closest wall points of a RANS discretization on the global mesh.

    Parameters
    ----------
    disc : EulerDiscretization or DistributedDiscretization
        The discretization.

    Returns
    -------
    WallProjection or None
        ``None`` if the residual has no wall distance (no turbulence model or no walls).

    Raises
    ------
    ValueError
        If the discretization was given a wall distance that is not that of its mesh.
    """
    if not getattr(disc, "turbulent", False):
        return None
    counts = disc.mesh.marker_face_counts()
    walls = [m for m in disc.wall_markers if counts.get(m, 0)]
    if not walls:
        return None
    proj = wall_projection(disc.mesh, walls, disc.device)
    if not np.allclose(proj.distance, disc.wall_distance, rtol=1e-6, atol=0.0):
        raise ValueError("the wall distance of the discretization is not the distance to its no-slip walls, "
                         "so its derivative in the node positions is unknown")
    return proj


def residual_mesh_transpose(disc, U, weights: dict[str, np.ndarray], strong: bool = True) -> dict[str, np.ndarray]:
    """Transposed products :math:`(dR/d\\mathbf x)^T w` at a fixed state.

    Parameters
    ----------
    disc : EulerDiscretization or DistributedDiscretization
        The discretization.
    U : warp.array or DistributedVector
        Nodal state.
    weights : dict of str to numpy.ndarray
        Vectors ``w``, ``(n_nodes, 6)``, by name. The residual is recorded once and swept back once per vector.
    strong : bool, optional
        Use the residual with the rows of strong conditions (default), which do not depend on the node
        positions, or the weak-form rows (``False``).

    Returns
    -------
    dict of str to numpy.ndarray
        ``(n_nodes, 3)`` per vector.
    """
    n = disc.mesh.n_nodes
    out = {k: np.zeros((n, 3)) for k in weights}
    proj = mesh_wall_projection(disc)
    dbar = {k: np.zeros(n) for k in weights}
    for d, x, nodes, n_owned in _pieces(disc, U):
        tape = ResidualTape(d, x, strong=strong, geometry=True)
        for k, w in weights.items():
            local = np.zeros((len(nodes), 6))
            local[:n_owned] = w[nodes[:n_owned]]  # each partition differentiates its own rows
            gx, gd = tape.mesh_vjp(wp.array(local, dtype=vec6d, device=d.device))
            np.add.at(out[k], nodes, gx.numpy())
            if gd is not None:
                np.add.at(dbar[k], nodes, gd.numpy())
    if proj is not None:
        for k in weights:
            out[k] += proj.transpose(dbar[k])
    return out


def edge_strain(mesh: UnstructuredMesh, dx: np.ndarray) -> float:
    """Largest relative displacement :math:`|\\delta\\mathbf x_i-\\delta\\mathbf x_j|/|\\mathbf x_i-\\mathbf x_j|` within a cell.

    Parameters
    ----------
    mesh : UnstructuredMesh
        The mesh.
    dx : numpy.ndarray
        Displacement ``(n_nodes, 3)``.

    Returns
    -------
    float
        The maximum over all pairs of nodes of a cell.
    """
    best = 0.0
    for conn in mesh.cells.values():
        X, D = mesh.coords[conn], dx[conn]
        for a in range(conn.shape[1]):
            for b in range(a):
                r = np.linalg.norm(D[:, a] - D[:, b], axis=1) / np.linalg.norm(X[:, a] - X[:, b], axis=1)
                best = max(best, float(r.max()))
    return best


def residual_mesh_product(disc, U, dx: np.ndarray, strong: bool = True, strain: float = 2e-3) -> np.ndarray:
    """Product :math:`(dR/d\\mathbf x)\\,\\hat{\\mathbf x}` with one displacement field at a fixed state.

    Parameters
    ----------
    disc : EulerDiscretization or DistributedDiscretization
        The discretization.
    U : warp.array or DistributedVector
        Nodal state.
    dx : numpy.ndarray
        Displacement :math:`\\hat{\\mathbf x}`, ``(n_nodes, 3)``, of any magnitude.
    strong : bool, optional
        As in :func:`residual_mesh_transpose`.
    strain : float, optional
        Largest relative change of a mesh edge at the inner points of the difference formula.

    Returns
    -------
    numpy.ndarray
        ``(n_nodes, 6)``.

    Notes
    -----
    Four residual evaluations. The wall distance moves along its derivative instead of being searched again. The
    error is that of finite differences: about 1e-9 of the result where the residual is smooth, more in cells
    where a switch (shock sensor, limiter) changes sides within the step.
    """
    dx = np.asarray(dx, dtype=np.float64)
    n = disc.mesh.n_nodes
    if dx.shape != (n, 3):
        raise ValueError(f"dx needs shape {(n, 3)}, got {dx.shape}")
    size = np.abs(dx).max()
    out = np.zeros((n, 6))
    if size == 0.0:
        return out
    lo, hi = disc.mesh.bounding_box()
    # a rigid translation strains nothing: limit the displacement itself as well
    h = strain / max(edge_strain(disc.mesh, dx), size / np.linalg.norm(hi - lo))
    proj = mesh_wall_projection(disc)
    dd = None if proj is None else proj.derivative(dx)
    for d, x, nodes, n_owned in _pieces(disc, U):
        kw = {"strong": strong} if d.viscous else {}
        x0, acc = d.mesh.coords, 0.0
        for s, c in ((1.0, 8.0), (-1.0, -8.0), (2.0, -1.0), (-2.0, 1.0)):
            wd = None if dd is None else d.wall_distance + s * h * dd[nodes]
            with d.geometry(x0 + s * h * dx[nodes], wd):
                acc = acc + c * d.residual(x, **kw).numpy()
        out[nodes[:n_owned]] = acc[:n_owned] / (12.0 * h)
    return out
