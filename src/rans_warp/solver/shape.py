"""Shape gradients of force coefficients (milestone M13).

For a mesh with node positions :math:`\\mathbf x` the adjoint of a coefficient (:mod:`rans_warp.solver.adjoint`) gives

.. math::

   \\frac{dC}{d\\mathbf x} = \\frac{\\partial C}{\\partial\\mathbf x} - \\lambda^T\\frac{dR}{d\\mathbf x},

one reverse sweep through the residual per coefficient (:func:`shape_gradients`), whatever the number of shape
parameters. With the linear mesh motion :math:`\\delta\\mathbf x = W\\mathbf u` of
:class:`~rans_warp.mesh.motion.MeshMotion`, the gradient in the displacements of the wall nodes is
:math:`W^T dC/d\\mathbf x`: that is what a shape parametrization or a designer looking at a sensitivity map needs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from rans_warp.discretization.euler import BCKind
from rans_warp.discretization.mesh_derivatives import residual_mesh_transpose
from rans_warp.mesh.motion import MeshMotion, marker_planes
from rans_warp.post.forces import ReferenceValues, force_markers, force_mesh_derivatives, integral_mesh_derivatives
from rans_warp.solver.adjoint import AdjointSolution, weak_multipliers

__all__ = ["build_motion", "shape_gradients", "surface_sensitivity"]


def shape_gradients(disc, U, adjoints: Mapping[str, AdjointSolution], reference: ReferenceValues | None = None
                    ) -> dict[str, np.ndarray]:
    """Total derivatives of force coefficients with respect to all node positions.

    Parameters
    ----------
    disc : EulerDiscretization or DistributedDiscretization
        The discretization.
    U : warp.array or DistributedVector
        Converged state.
    adjoints : mapping of str to AdjointSolution
        Result of :func:`~rans_warp.solver.adjoint.solve_adjoint` at ``U``.
    reference : ReferenceValues, optional
        Reference values the adjoints were computed with; the reference area and length are constants.

    Returns
    -------
    dict of str to numpy.ndarray
        :math:`dC/d\\mathbf x`, ``(n_nodes, 3)`` per coefficient.
    """
    if len(getattr(disc, "wall_function_nodes", [])):
        # the friction is in the rows of the solver, whose multiplier is the adjoint, but not in the weak form of the forces
        out = force_mesh_derivatives(disc, U, reference, coefficients=list(adjoints))
        for k, g in residual_mesh_transpose(disc, U, {k: a.field for k, a in adjoints.items()}).items():
            out[k] -= g
        return out
    out = integral_mesh_derivatives(disc, U, reference, coefficients=list(adjoints))
    # the multipliers of the weak form hold those of the wall reactions in the force as well
    rows = {k: weak_multipliers(disc, a, reference) for k, a in adjoints.items()}
    for k, g in residual_mesh_transpose(disc, U, rows, strong=not disc.viscous).items():
        out[k] -= g
    return out


def build_motion(disc, moving: Sequence[str] | None = None, reference: ReferenceValues | None = None,
                 **kwargs) -> MeshMotion:
    """Mesh motion with the marker groups that follow from the boundary conditions of a case.

    Parameters
    ----------
    disc : EulerDiscretization or DistributedDiscretization
        The discretization.
    moving : sequence of str, optional
        Moving walls (default: the markers of the forces).
    reference : ReferenceValues, optional
        Its markers define those of the forces.
    **kwargs
        Passed to :class:`~rans_warp.mesh.motion.MeshMotion`; ``symmetry`` and ``fixed`` override the choice below.

    Returns
    -------
    MeshMotion
        Planar slip walls that are not coplanar with a moving face are symmetry planes. Every other marker is fixed.
    """
    mesh = disc.mesh
    counts = mesh.marker_face_counts()
    moving = [m for m in (force_markers(disc, reference) if moving is None else moving) if counts.get(m, 0)]
    if "symmetry" not in kwargs:
        ids = [mesh.marker_index(m) for m in moving]
        faces = [f[np.isin(mesh.face_markers[ft], ids)] for ft, f in mesh.faces.items() if len(f)]
        size = np.linalg.norm(np.ptp(mesh.coords[mesh.boundary_nodes(moving)], axis=0))
        planes = []
        for m, kind in disc.bc_kinds.items():
            if kind != BCKind.SLIP_WALL or m in moving:
                continue
            found = marker_planes(mesh, m)
            if found and not any(np.any(np.all(np.abs(mesh.coords[f] @ n - c) < 1e-8 * size, axis=1))
                                 for f in faces for n, c, _ in found):
                planes.append(m)
        kwargs["symmetry"] = planes
    return MeshMotion(mesh, moving, device=kwargs.pop("device", disc.device), **kwargs)


def surface_sensitivity(motion: MeshMotion, gradient: np.ndarray) -> np.ndarray:
    """Change of a coefficient per unit of wall area moved outward by a unit distance.

    Parameters
    ----------
    motion : MeshMotion
        The mesh motion.
    gradient : numpy.ndarray
        Gradient in the wall nodes, from :meth:`~rans_warp.mesh.motion.MeshMotion.transpose`.

    Returns
    -------
    numpy.ndarray
        One value per wall node, :math:`\\bar{\\mathbf u}_i\\cdot(-\\mathbf n_i)/A_i` with the normal
        :math:`\\mathbf n` out of the fluid: positive where moving the wall into the flow raises the coefficient. Unlike
        the nodal gradient it does not depend on the node spacing, which suits it for plots.
    """
    return -np.sum(gradient * motion.normals, axis=1) / motion.areas
