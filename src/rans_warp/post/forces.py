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

Every coefficient is a weighted sum of the nodal forces,
:math:`C = \\sum_i \\boldsymbol\\ell_i\\cdot(\\mathbf P_i - \\mathbf R_i)`, with
:math:`\\mathbf R_i` the weak-form momentum residual at the no-slip nodes.
:func:`force_derivatives` gives :math:`\\partial C/\\partial U`, the right-hand
side of an adjoint: the pressure part is a surface integral, the viscous part
one transposed product with the Jacobian of the weak-form residual.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import warp as wp

from rans_warp.discretization.euler import BCKind
from rans_warp.discretization.linearization import ResidualTape
from rans_warp.mesh.reference import reference_face
from rans_warp.physics.gas import GAMMA
from rans_warp.types import vec6d

__all__ = ["COEFFICIENTS", "ForceCoefficients", "ReferenceValues", "force_coefficients", "force_derivatives",
           "force_markers", "pressure_nodal_forces", "reaction_weights"]

#: Names of the scalar coefficients.
COEFFICIENTS = ("CL", "CD", "CY", "CM", "CL_pressure", "CL_viscous", "CD_pressure", "CD_viscous")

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
        return {k: float(getattr(self, k)) for k in COEFFICIENTS}


def _marker_quadrature(mesh, markers: Sequence[str], degree: int):
    """Faces, shape functions and :math:`\\mathbf n\\,d\\Gamma` at the quadrature points, per face type."""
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
        yield f, ref.N, np.cross(ds, dt) * ref.weights[None, :, None]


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
    for f, N, nvec in _marker_quadrature(mesh, markers, degree):
        ph = np.einsum("qa,ma->mq", N, p[f] - p_ref)
        np.add.at(P, f, np.einsum("qa,mq,mqi->mai", N, ph, nvec))
    return P


def force_markers(disc, reference: ReferenceValues | None = None, markers: Sequence[str] | None = None) -> list[str]:
    """Markers the forces are integrated over.

    Parameters
    ----------
    disc : EulerDiscretization or DistributedDiscretization
        The discretization.
    reference : ReferenceValues, optional
        Reference values; their markers are the default.
    markers : sequence of str, optional
        Explicit choice.

    Returns
    -------
    list of str
        See :func:`force_coefficients`.
    """
    ref = reference or ReferenceValues()
    counts = disc.mesh.marker_face_counts()
    if markers is None:
        markers = ref.markers
    if markers is None:
        no_slip = [n for n, k in disc.bc_kinds.items() if k in _NO_SLIP and counts.get(n, 0)]
        markers = no_slip or [n for n, k in disc.bc_kinds.items() if k == BCKind.SLIP_WALL and counts.get(n, 0)]
    else:
        unknown = set(markers) - set(counts)
        if unknown:
            raise ValueError(f"force markers not in the mesh: {sorted(unknown)}")
    return list(markers)


def _axes(fs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit vectors of lift, drag and side force."""
    a, b = np.radians(fs.alpha), np.radians(fs.beta)
    e_d = np.array([np.cos(a) * np.cos(b), -np.sin(b), np.sin(a) * np.cos(b)])
    e_l = np.array([-np.sin(a), 0.0, np.cos(a)])
    return e_l, e_d, np.cross(e_l, e_d)


def _force_scale(fs, ref: ReferenceValues) -> float:
    """Dynamic pressure times reference area."""
    return (fs.dynamic_pressure if fs.dynamic_pressure > 0 else 1.0) * ref.area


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
    markers = force_markers(disc, ref, markers)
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
    e_l, e_d, e_y = _axes(fs)
    qs = _force_scale(fs, ref)
    fp, fv = Fp.sum(axis=0), Fv.sum(axis=0)
    F = fp + fv
    r = mesh.coords - np.asarray(ref.moment_center)
    M = np.cross(r, Fp + Fv).sum(axis=0)
    return ForceCoefficients(
        CL=float(F @ e_l / qs), CD=float(F @ e_d / qs), CY=float(F @ e_y / qs), CM=float(M[1] / (qs * ref.length)),
        CD_pressure=float(fp @ e_d / qs), CD_viscous=float(fv @ e_d / qs), CL_pressure=float(fp @ e_l / qs),
        CL_viscous=float(fv @ e_l / qs), force=F, moment=M,
    )


def _nodal_weights(disc, ref: ReferenceValues, coefficients: Sequence[str]) -> dict[str, np.ndarray]:
    """Weights :math:`\\boldsymbol\\ell_i` ``(n_nodes, 3)`` of the nodal forces in each coefficient."""
    e_l, e_d, e_y = _axes(disc.freestream)
    n = disc.mesh.n_nodes
    r = disc.mesh.coords - np.asarray(ref.moment_center)
    nodal = {"CL": np.tile(e_l, (n, 1)), "CD": np.tile(e_d, (n, 1)), "CY": np.tile(e_y, (n, 1)),
             "CM": np.stack([r[:, 2], np.zeros(n), -r[:, 0]], axis=1) / ref.length}
    return {k: nodal[k.split("_")[0]] / _force_scale(disc.freestream, ref) for k in coefficients}


def reaction_weights(disc, coefficient: str, reference: ReferenceValues | None = None,
                     markers: Sequence[str] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Weights of the wall reactions :math:`-\\mathbf R_i` in a coefficient.

    Parameters
    ----------
    disc : EulerDiscretization or DistributedDiscretization
        The discretization.
    coefficient : str
        Name from :data:`COEFFICIENTS`.
    reference, markers : optional
        As in :func:`force_coefficients`.

    Returns
    -------
    nodes : numpy.ndarray
        No-slip nodes of the markers, sorted (empty for inviscid walls and
        the pressure part of a coefficient).
    weights : numpy.ndarray
        :math:`\\boldsymbol\\ell_i`, ``(len(nodes), 3)``.
    """
    ref = reference or ReferenceValues()
    if coefficient.endswith("_pressure") or not disc.viscous or not len(disc.wall_nodes):
        return np.zeros(0, dtype=np.int64), np.zeros((0, 3))
    nodes = np.intersect1d(disc.wall_nodes, disc.mesh.boundary_nodes(force_markers(disc, ref, markers)))
    return nodes, _nodal_weights(disc, ref, [coefficient])[coefficient][nodes]


def force_derivatives(disc, U, reference: ReferenceValues | None = None, markers: Sequence[str] | None = None,
                      coefficients: Sequence[str] = ("CL", "CD", "CM")) -> dict[str, np.ndarray]:
    """Derivatives :math:`\\partial C/\\partial U` of force coefficients with respect to the nodal unknowns.

    They are taken at a fixed free stream (force directions, dynamic pressure)
    and are exact for the coefficients of :func:`force_coefficients`, viscous
    forces included, at any state.

    Parameters
    ----------
    disc : EulerDiscretization or DistributedDiscretization
        The discretization.
    U : warp.array or DistributedVector
        Nodal state.
    reference : ReferenceValues, optional
        Reference values, as in :func:`force_coefficients`.
    markers : sequence of str, optional
        Wall markers, as in :func:`force_coefficients`.
    coefficients : sequence of str, optional
        Names from :data:`COEFFICIENTS`.

    Returns
    -------
    dict of str to numpy.ndarray
        ``(n_nodes, 6)`` per coefficient, in the variables of ``disc`` and the
        global numbering.

    Notes
    -----
    The viscous force is :math:`-\\mathbf R_i` at the wall nodes, so its derivative is
    :math:`-J_w^T\\boldsymbol\\ell` with :math:`J_w` the exact Jacobian of the
    residual without strong rows. It comes from reverse mode
    (:class:`~rans_warp.discretization.linearization.ResidualTape`): one recording
    per call and one reverse sweep per coefficient, for every discretization option.
    On partitioned meshes each partition differentiates the reactions of its
    owned wall nodes, and the contributions are summed.
    """
    ref = reference or ReferenceValues()
    unknown = [n for n in coefficients if n not in COEFFICIENTS]
    if unknown:
        raise ValueError(f"unknown coefficients {unknown}; choose from {list(COEFFICIENTS)}")
    mesh, n = disc.mesh, disc.mesh.n_nodes
    markers = force_markers(disc, ref, markers)
    weights = _nodal_weights(disc, ref, coefficients)

    # pressure part: derivative with respect to the nodal pressures, then to the unknowns
    X = U.numpy()
    dp = np.zeros((n, 6))
    if disc.variables == "primitive":  # (p, u, T, nu_tilde)
        dp[:, 0] = 1.0
    else:
        u = X[:, 1:4] / X[:, :1]
        dp[:, 0] = 0.5 * np.sum(u * u, axis=1)
        dp[:, 1:4] = -u
        dp[:, 4] = 1.0
        dp *= GAMMA - 1.0
    out = {k: np.zeros((n, 6)) for k in coefficients}
    pressure = [k for k in coefficients if not k.endswith("_viscous")]
    for f, N, nvec in _marker_quadrature(mesh, markers, disc.settings.degree) if pressure else ():
        for k in pressure:
            ln = np.einsum("qa,mai,mqi->mq", N, weights[k][f], nvec)
            np.add.at(out[k], f, np.einsum("qa,mq->ma", N, ln)[:, :, None] * dp[f])

    viscous = [k for k in coefficients if not k.endswith("_pressure")]
    if not viscous or not disc.viscous or not len(disc.wall_nodes):
        return out
    on_wall = np.zeros(n, dtype=bool)
    on_wall[np.intersect1d(disc.wall_nodes, mesh.boundary_nodes(markers))] = True
    if hasattr(disc, "parts"):
        pieces = [(d, x, part.global_nodes, part.n_owned) for part, d, x in zip(disc.pmesh.parts, disc.parts, U.parts)]
    else:
        pieces = [(disc, U, np.arange(n), n)]
    for d, x, nodes, n_owned in pieces:
        own = nodes[:n_owned][on_wall[nodes[:n_owned]]]
        if len(own) == 0:
            continue
        tape = ResidualTape(d, x, strong=False)
        local = np.nonzero(on_wall[nodes[:n_owned]])[0]
        for k in viscous:
            w = np.zeros((len(nodes), 6))
            w[local, 1:4] = -weights[k][own]
            np.add.at(out[k], nodes, tape.vjp(wp.array(w, dtype=vec6d, device=d.device)).numpy())
    return out
