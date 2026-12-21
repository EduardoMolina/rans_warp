"""Aerodynamic forces and moments on wall boundaries.

The pressure force on a wall is :math:`\\int_\\Gamma (p_h - p_\\infty)\\,\\mathbf n\\, d\\Gamma`
with the outward normal of the fluid domain (the free-stream pressure is
subtracted because the walls of a half model are not closed). It is
assembled per node, :math:`\\mathbf P_i = \\int \\phi_i (p_h - p_\\infty)\\mathbf n\\,d\\Gamma`,
so that moments use nodal forces. The viscous force of no-slip walls is the
discrete reaction of
:meth:`~rans_warp.discretization.navier_stokes.NavierStokesDiscretization.wall_forces`.

Coefficients use the free-stream dynamic pressure :math:`q_\\infty = \\tfrac12 M_\\infty^2`
(nondimensional), the reference area :math:`S` and length :math:`c` in grid
units, the drag direction :math:`\\mathbf u_\\infty/|\\mathbf u_\\infty|`, the
lift direction :math:`(-\\sin\\alpha, 0, \\cos\\alpha)`, and the side-force
direction completing a right-handed set. The pitching moment is the
:math:`y` component of :math:`\\sum_i (\\mathbf x_i - \\mathbf x_{ref})\\times\\mathbf F_i`
(positive nose up for :math:`x` downstream and :math:`z` up).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from rans_warp.discretization.euler import BCKind
from rans_warp.mesh.reference import reference_face
from rans_warp.physics.gas import GAMMA

__all__ = ["ForceCoefficients", "ReferenceValues", "force_coefficients", "pressure_nodal_forces"]

_NO_SLIP = (BCKind.NO_SLIP_ADIABATIC, BCKind.NO_SLIP_ISOTHERMAL)


@dataclass(frozen=True)
class ReferenceValues:
    """Reference quantities of the force coefficients (grid units).

    Attributes
    ----------
    area : float
        Reference area :math:`S`.
    length : float
        Reference length :math:`c` of the moments.
    moment_center : tuple of float
        Moment reference point.
    markers : tuple of str, optional
        Wall markers the forces are integrated over (default: see
        :func:`force_coefficients`).
    """

    area: float = 1.0
    length: float = 1.0
    moment_center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    markers: tuple[str, ...] | None = None

    def __post_init__(self):
        if not self.area > 0.0 or not self.length > 0.0:
            raise ValueError("reference area and length must be positive")
        if len(self.moment_center) != 3:
            raise ValueError("moment_center needs three coordinates")
        object.__setattr__(self, "moment_center", tuple(float(v) for v in self.moment_center))
        if self.markers is not None:
            if isinstance(self.markers, str) or not all(isinstance(m, str) for m in self.markers):
                raise ValueError("markers must be a list of marker names")
            object.__setattr__(self, "markers", tuple(self.markers))


@dataclass
class ForceCoefficients:
    """Force and moment coefficients.

    Attributes
    ----------
    CL, CD, CY : float
        Lift, drag and side-force coefficients (pressure plus viscous).
    CM : float
        Pitching-moment coefficient.
    CD_pressure, CD_viscous, CL_pressure, CL_viscous : float
        Pressure and viscous parts of drag and lift.
    force : numpy.ndarray
        Total force vector (nondimensional, :math:`\\rho_\\infty a_\\infty^2 L^2`).
    moment : numpy.ndarray
        Total moment about the reference point.
    """

    CL: float
    CD: float
    CY: float
    CM: float
    CD_pressure: float
    CD_viscous: float
    CL_pressure: float
    CL_viscous: float
    force: np.ndarray
    moment: np.ndarray

    def as_dict(self) -> dict[str, float]:
        """dict: The scalar coefficients."""
        return {k: float(getattr(self, k)) for k in ("CL", "CD", "CY", "CM", "CL_pressure", "CL_viscous",
                                                     "CD_pressure", "CD_viscous")}


def pressure_nodal_forces(mesh, p: np.ndarray, p_ref: float, markers: Sequence[str], degree: int = 2) -> np.ndarray:
    """Nodal pressure forces :math:`\\int \\phi_i (p_h - p_{ref})\\,\\mathbf n\\, d\\Gamma` on marker faces.

    Parameters
    ----------
    mesh : UnstructuredMesh
        Mesh with outward boundary faces.
    p : numpy.ndarray
        Nodal pressure.
    p_ref : float
        Reference pressure subtracted from ``p``.
    markers : sequence of str
        Markers to integrate over.
    degree : int, optional
        Quadrature degree.

    Returns
    -------
    numpy.ndarray
        ``(n_nodes, 3)`` nodal forces (zero away from the markers).
    """
    P = np.zeros((mesh.n_nodes, 3))
    ids = [mesh.marker_index(m) for m in markers]
    for ft, faces in mesh.faces.items():
        if len(faces) == 0:
            continue
        f = faces[np.isin(mesh.face_markers[ft], ids)]
        if len(f) == 0:
            continue
        ref = reference_face(ft, degree)
        X = mesh.coords[f]
        ds = np.einsum("mai,qa->mqi", X, ref.dN[:, :, 0])
        dt = np.einsum("mai,qa->mqi", X, ref.dN[:, :, 1])
        nvec = np.cross(ds, dt) * ref.weights[None, :, None]
        ph = np.einsum("qa,ma->mq", ref.N, p[f] - p_ref)
        np.add.at(P, f, np.einsum("qa,mq,mqi->mai", ref.N, ph, nvec))
    return P


def force_coefficients(disc, U, reference: ReferenceValues | None = None,
                       markers: Sequence[str] | None = None) -> ForceCoefficients:
    """Force and moment coefficients of a solution.

    Parameters
    ----------
    disc : EulerDiscretization
        The discretization (its free stream, boundary conditions and, for
        viscous runs, wall reactions are used).
    U : warp.array
        Nodal state.
    reference : ReferenceValues, optional
        Reference area, length and moment center (default: unit values at the origin).
    markers : sequence of str, optional
        Wall markers to integrate over (default: ``reference.markers``, else
        the no-slip walls with faces, or the slip walls when there is no
        no-slip wall). In viscous runs slip walls are symmetry planes or
        inviscid boundaries, whose pressure would otherwise enter the forces
        (the side force of a half model with a symmetry plane, for example).
        The viscous force is taken at the nodes of these markers.

    Returns
    -------
    ForceCoefficients
        The coefficients.
    """
    ref = reference or ReferenceValues()
    mesh = disc.mesh
    fs = disc.freestream
    counts = mesh.marker_face_counts()
    if markers is None:
        markers = ref.markers
    if markers is None:
        no_slip = [n for n, k in disc.bc_kinds.items() if k in _NO_SLIP and counts.get(n, 0)]
        markers = no_slip or [n for n, k in disc.bc_kinds.items() if k == BCKind.SLIP_WALL and counts.get(n, 0)]
    else:
        unknown = set(markers) - set(counts)
        if unknown:
            raise ValueError(f"force markers not in the mesh: {sorted(unknown)}")
    markers = list(markers)
    Un = disc.conservative(U) if hasattr(disc, "conservative") else U.numpy()
    p = (GAMMA - 1.0) * (Un[:, 4] - 0.5 * np.sum(Un[:, 1:4] ** 2, axis=1) / Un[:, 0])
    Fp = pressure_nodal_forces(mesh, p, fs.pressure, markers, disc.settings.degree)
    Fv = np.zeros_like(Fp)
    if getattr(disc, "viscous", False) and len(getattr(disc, "wall_nodes", [])):
        _, visc, _ = disc.wall_forces(U)
        Fv[disc.wall_nodes] = visc
        keep = np.zeros(mesh.n_nodes, dtype=bool)
        keep[mesh.boundary_nodes(markers)] = True
        Fv[~keep] = 0.0
    a, b = np.radians(fs.alpha), np.radians(fs.beta)
    e_d = np.array([np.cos(a) * np.cos(b), -np.sin(b), np.sin(a) * np.cos(b)])
    e_l = np.array([-np.sin(a), 0.0, np.cos(a)])
    e_y = np.cross(e_l, e_d)
    q = fs.dynamic_pressure if fs.dynamic_pressure > 0 else 1.0
    qs = q * ref.area
    fp, fv = Fp.sum(axis=0), Fv.sum(axis=0)
    F = fp + fv
    r = mesh.coords - np.asarray(ref.moment_center)
    M = np.cross(r, Fp + Fv).sum(axis=0)
    return ForceCoefficients(
        CL=float(F @ e_l / qs), CD=float(F @ e_d / qs), CY=float(F @ e_y / qs), CM=float(M[1] / (qs * ref.length)),
        CD_pressure=float(fp @ e_d / qs), CD_viscous=float(fv @ e_d / qs), CL_pressure=float(fp @ e_l / qs),
        CL_viscous=float(fv @ e_l / qs), force=F, moment=M,
    )
