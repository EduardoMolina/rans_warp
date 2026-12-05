"""Reference elements: P1 shape functions, their gradients and quadrature rules.

Reference cells (coordinates :math:`\\boldsymbol\\xi = (\\xi, \\eta, \\zeta)`)
-----------------------------------------------------------------------------

* **Tetrahedron**: :math:`\\xi, \\eta, \\zeta \\ge 0,\\ \\xi + \\eta + \\zeta \\le 1`
  (volume 1/6); :math:`N = (1-\\xi-\\eta-\\zeta,\\ \\xi,\\ \\eta,\\ \\zeta)`.
* **Pyramid**: base :math:`[-1, 1]^2` at :math:`\\zeta = 0`, apex :math:`(0, 0, 1)`
  (volume 4/3). Rational P1 basis (Bedrosian)

  .. math::

     N_i = \\tfrac14\\left[(1 + \\xi_i\\xi)(1 + \\eta_i\\eta) - \\zeta
           + \\xi_i\\eta_i\\,\\frac{\\xi\\eta\\zeta}{1 - \\zeta}\\right],\\ i = 0..3,
     \\qquad N_4 = \\zeta.

  In collapsed coordinates :math:`\\xi = (1-\\zeta)a,\\ \\eta = (1-\\zeta)b` it is
  the trilinear function :math:`\\tfrac14(1-\\zeta)(1+\\xi_i a)(1+\\eta_i b)`, and
  it reproduces linear functions exactly.
* **Prism**: triangle :math:`\\xi, \\eta \\ge 0,\\ \\xi + \\eta \\le 1` times
  :math:`\\zeta \\in [-1, 1]` (volume 1); :math:`N = L_k(\\xi, \\eta)\\,(1 \\mp \\zeta)/2`.
* **Hexahedron**: :math:`[-1, 1]^3` (volume 8); trilinear basis.

Node ordering follows :mod:`rans_warp.mesh.elements`.

Quadrature
----------

Rules are Gauss conical products: Gauss-Legendre in tensor directions and
Gauss-Jacobi in collapsed directions, which absorbs the Jacobian of the
collapse. With ``n`` points per direction a rule integrates exactly all
polynomials of degree :math:`\\le 2n - 1` in each (collapsed) coordinate, so
it is exact for total degree :math:`\\le 2n - 1` on every element type. A
degree-``d`` rule uses ``n = ceil((d + 1) / 2)``; for the tetrahedron the
symmetric 1-point (degree 1) and 4-point (degree 2) rules are used instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np
from scipy.special import roots_jacobi

from rans_warp.mesh.elements import CellType, FaceType

__all__ = [
    "REFERENCE_CENTROID",
    "REFERENCE_FACE_AREA",
    "REFERENCE_FACE_NODES",
    "REFERENCE_NODES",
    "REFERENCE_VOLUME",
    "ReferenceElement",
    "ReferenceFace",
    "face_quadrature",
    "face_shape_functions",
    "face_shape_gradients",
    "quadrature",
    "reference_element",
    "reference_face",
    "shape_functions",
    "shape_gradients",
]

REFERENCE_NODES: dict[CellType, np.ndarray] = {
    CellType.TET: np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64),
    CellType.PYR: np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0], [0, 0, 1]], dtype=np.float64),
    CellType.PRISM: np.array(
        [[0, 0, -1], [1, 0, -1], [0, 1, -1], [0, 0, 1], [1, 0, 1], [0, 1, 1]], dtype=np.float64
    ),
    CellType.HEX: np.array(
        [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]],
        dtype=np.float64,
    ),
}
"""Reference coordinates of the nodes of each cell type, shape ``(n_nodes, 3)``."""

REFERENCE_VOLUME: dict[CellType, float] = {
    CellType.TET: 1.0 / 6.0,
    CellType.PYR: 4.0 / 3.0,
    CellType.PRISM: 1.0,
    CellType.HEX: 8.0,
}
"""Volume of each reference cell."""

REFERENCE_CENTROID: dict[CellType, np.ndarray] = {
    CellType.TET: np.array([0.25, 0.25, 0.25]),
    CellType.PYR: np.array([0.0, 0.0, 0.25]),
    CellType.PRISM: np.array([1.0 / 3.0, 1.0 / 3.0, 0.0]),
    CellType.HEX: np.array([0.0, 0.0, 0.0]),
}
"""Volume centroid of each reference cell (where per-cell quantities such as
the SUPG parameter are evaluated)."""


# ----------------------------------------------------------------------------
# Shape functions
# ----------------------------------------------------------------------------
def _as_points(xi) -> np.ndarray:
    p = np.asarray(xi, dtype=np.float64)
    if p.ndim == 1:
        p = p[None, :]
    if p.shape[-1] != 3:
        raise ValueError(f"Reference points must have 3 coordinates, got shape {p.shape}")
    return p


def shape_functions(cell_type: CellType, xi) -> np.ndarray:
    """Evaluate the P1 shape functions at reference points.

    Parameters
    ----------
    cell_type : CellType
        Element type.
    xi : array_like
        Reference coordinates, shape ``(3,)`` or ``(n_points, 3)``.

    Returns
    -------
    numpy.ndarray
        Shape-function values, shape ``(n_points, n_nodes)``.

    Notes
    -----
    For the pyramid, the apex :math:`\\zeta = 1` is handled as the limit
    (``N = (0, 0, 0, 0, 1)``).
    """
    p = _as_points(xi)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    if cell_type == CellType.TET:
        return np.stack([1.0 - x - y - z, x, y, z], axis=1)
    if cell_type == CellType.HEX:
        nodes = REFERENCE_NODES[CellType.HEX]
        return 0.125 * np.prod(1.0 + p[:, None, :] * nodes[None, :, :], axis=2)
    if cell_type == CellType.PRISM:
        tri = np.stack([1.0 - x - y, x, y], axis=1)
        lo, hi = 0.5 * (1.0 - z), 0.5 * (1.0 + z)
        return np.concatenate([tri * lo[:, None], tri * hi[:, None]], axis=1)
    if cell_type == CellType.PYR:
        nodes = REFERENCE_NODES[CellType.PYR][:4]
        one_m = 1.0 - z
        safe = np.where(one_m > 1e-14, one_m, 1.0)
        rational = np.where(one_m > 1e-14, x * y * z / safe, 0.0)
        xi_i, eta_i = nodes[:, 0], nodes[:, 1]
        base = 0.25 * (
            (1.0 + xi_i[None, :] * x[:, None]) * (1.0 + eta_i[None, :] * y[:, None])
            - z[:, None]
            + (xi_i * eta_i)[None, :] * rational[:, None]
        )
        return np.concatenate([base, z[:, None]], axis=1)
    raise ValueError(f"Unknown cell type {cell_type!r}")


def shape_gradients(cell_type: CellType, xi) -> np.ndarray:
    """Evaluate the gradients of the P1 shape functions in reference coordinates.

    Parameters
    ----------
    cell_type : CellType
        Element type.
    xi : array_like
        Reference coordinates, shape ``(3,)`` or ``(n_points, 3)``.

    Returns
    -------
    numpy.ndarray
        :math:`\\partial N_a / \\partial \\xi_j`, shape ``(n_points, n_nodes, 3)``.

    Raises
    ------
    ValueError
        For a pyramid evaluated at its apex, where the gradient of the
        rational basis is not defined.
    """
    p = _as_points(xi)
    n = p.shape[0]
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    if cell_type == CellType.TET:
        g = np.array([[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
        return np.broadcast_to(g, (n, 4, 3)).copy()
    if cell_type == CellType.HEX:
        nodes = REFERENCE_NODES[CellType.HEX]
        f = 1.0 + p[:, None, :] * nodes[None, :, :]  # (n, 8, 3)
        g = np.empty((n, 8, 3))
        g[..., 0] = 0.125 * nodes[None, :, 0] * f[..., 1] * f[..., 2]
        g[..., 1] = 0.125 * nodes[None, :, 1] * f[..., 0] * f[..., 2]
        g[..., 2] = 0.125 * nodes[None, :, 2] * f[..., 0] * f[..., 1]
        return g
    if cell_type == CellType.PRISM:
        tri = np.stack([1.0 - x - y, x, y], axis=1)
        dtri = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
        g = np.empty((n, 6, 3))
        for k, (s, off) in enumerate(((-1.0, 0), (1.0, 3))):
            lz = 0.5 * (1.0 + s * z)
            g[:, off : off + 3, 0] = dtri[None, :, 0] * lz[:, None]
            g[:, off : off + 3, 1] = dtri[None, :, 1] * lz[:, None]
            g[:, off : off + 3, 2] = 0.5 * s * tri
        return g
    if cell_type == CellType.PYR:
        one_m = 1.0 - z
        if np.any(one_m <= 1e-14):
            raise ValueError("Pyramid shape-function gradients are undefined at the apex (zeta = 1).")
        nodes = REFERENCE_NODES[CellType.PYR][:4]
        xi_i, eta_i = nodes[None, :, 0], nodes[None, :, 1]
        xy_i = xi_i * eta_i
        xc, yc, zc, om = x[:, None], y[:, None], z[:, None], one_m[:, None]
        g = np.zeros((n, 5, 3))
        g[:, :4, 0] = 0.25 * (xi_i * (1.0 + eta_i * yc) + xy_i * yc * zc / om)
        g[:, :4, 1] = 0.25 * (eta_i * (1.0 + xi_i * xc) + xy_i * xc * zc / om)
        g[:, :4, 2] = 0.25 * (-1.0 + xy_i * xc * yc / om**2)
        g[:, 4, 2] = 1.0
        return g
    raise ValueError(f"Unknown cell type {cell_type!r}")


# ----------------------------------------------------------------------------
# Quadrature
# ----------------------------------------------------------------------------
def _gauss_legendre(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre points/weights on [-1, 1]."""
    return np.polynomial.legendre.leggauss(n)


def _gauss_jacobi01(n: int, alpha: int) -> tuple[np.ndarray, np.ndarray]:
    """Points/weights on [0, 1] for the weight (1 - x)^alpha."""
    y, w = roots_jacobi(n, alpha, 0)
    return 0.5 * (1.0 + y), w / 2.0 ** (alpha + 1)


_TET4_A = 0.5854101966249685
_TET4_B = 0.1381966011250105


@lru_cache(maxsize=None)
def quadrature(cell_type: CellType, degree: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Quadrature rule on a reference cell.

    Parameters
    ----------
    cell_type : CellType
        Element type.
    degree : int, optional
        Polynomial degree integrated exactly (default 2, enough for P1 mass
        matrices and for the products of P1 gradients on affine cells).

    Returns
    -------
    points : numpy.ndarray
        Reference coordinates of the quadrature points, shape ``(n_q, 3)``.
    weights : numpy.ndarray
        Weights, shape ``(n_q,)``, summing to the reference volume.

    Raises
    ------
    ValueError
        If ``degree < 0`` or the cell type is unknown.
    """
    if degree < 0:
        raise ValueError(f"degree must be >= 0, got {degree}")
    n = max(1, (degree + 2) // 2)  # ceil((degree + 1) / 2)

    if cell_type == CellType.TET:
        if degree <= 1:
            return np.array([[0.25, 0.25, 0.25]]), np.array([1.0 / 6.0])
        if degree == 2:
            a, b = _TET4_A, _TET4_B
            pts = np.array([[b, b, b], [a, b, b], [b, a, b], [b, b, a]])
            return pts, np.full(4, 1.0 / 24.0)
        u, wu = _gauss_legendre(n)
        u, wu = 0.5 * (u + 1.0), 0.5 * wu
        v, wv = _gauss_jacobi01(n, 1)
        w, ww = _gauss_jacobi01(n, 2)
        pts, wts = [], []
        for (ui, wui), (vi, wvi), (wi, wwi) in product(zip(u, wu), zip(v, wv), zip(w, ww)):
            z = wi
            y = vi * (1.0 - wi)
            x = ui * (1.0 - vi) * (1.0 - wi)
            pts.append((x, y, z))
            wts.append(wui * wvi * wwi)
        return np.array(pts), np.array(wts)

    if cell_type == CellType.HEX:
        g, wg = _gauss_legendre(n)
        pts = np.array(list(product(g, g, g)))[:, ::-1]  # x fastest
        wts = np.array([a * b * c for a, b, c in product(wg, wg, wg)])
        return pts.copy(), wts

    if cell_type == CellType.PRISM:
        u, wu = _gauss_legendre(n)
        u, wu = 0.5 * (u + 1.0), 0.5 * wu
        v, wv = _gauss_jacobi01(n, 1)
        g, wg = _gauss_legendre(n)
        pts, wts = [], []
        for (gi, wgi), (vi, wvi), (ui, wui) in product(zip(g, wg), zip(v, wv), zip(u, wu)):
            pts.append((ui * (1.0 - vi), vi, gi))
            wts.append(wui * wvi * wgi)
        return np.array(pts), np.array(wts)

    if cell_type == CellType.PYR:
        g, wg = _gauss_legendre(n)
        w, ww = _gauss_jacobi01(n, 2)
        pts, wts = [], []
        for (wi, wwi), (bi, wbi), (ai, wai) in product(zip(w, ww), zip(g, wg), zip(g, wg)):
            pts.append(((1.0 - wi) * ai, (1.0 - wi) * bi, wi))
            wts.append(wai * wbi * wwi)
        return np.array(pts), np.array(wts)

    raise ValueError(f"Unknown cell type {cell_type!r}")


@dataclass(frozen=True)
class ReferenceElement:
    """Shape-function tables of one cell type at the points of a quadrature rule.

    These tables drive the element kernels: they depend only on the cell type
    and the rule, so they are computed once on the host and uploaded to each
    device.

    Attributes
    ----------
    cell_type : CellType
        Element type.
    degree : int
        Exactness degree of the quadrature rule.
    points : numpy.ndarray
        Quadrature points in reference coordinates, ``(n_q, 3)``.
    weights : numpy.ndarray
        Quadrature weights, ``(n_q,)``.
    N : numpy.ndarray
        Shape functions at the quadrature points, ``(n_q, n_nodes)``.
    dN : numpy.ndarray
        Reference gradients at the quadrature points, ``(n_q, n_nodes, 3)``.
    """

    cell_type: CellType
    degree: int
    points: np.ndarray
    weights: np.ndarray
    N: np.ndarray
    dN: np.ndarray

    @property
    def n_nodes(self) -> int:
        """int: Number of nodes of the cell."""
        return self.N.shape[1]

    @property
    def n_points(self) -> int:
        """int: Number of quadrature points."""
        return self.N.shape[0]


@lru_cache(maxsize=None)
def reference_element(cell_type: CellType, degree: int = 2) -> ReferenceElement:
    """Build (and cache) the shape-function tables of a cell type.

    Parameters
    ----------
    cell_type : CellType
        Element type.
    degree : int, optional
        Exactness degree of the quadrature rule (default 2).

    Returns
    -------
    ReferenceElement
        Read-only tables at the quadrature points.
    """
    pts, wts = quadrature(CellType(cell_type), degree)
    N = shape_functions(cell_type, pts)
    dN = shape_gradients(cell_type, pts)
    for a in (pts, wts, N, dN):
        a.setflags(write=False)
    return ReferenceElement(CellType(cell_type), degree, pts, wts, N, dN)


# ----------------------------------------------------------------------------
# Boundary faces
# ----------------------------------------------------------------------------
REFERENCE_FACE_NODES: dict[FaceType, np.ndarray] = {
    FaceType.TRI: np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
    FaceType.QUAD: np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]),
}
"""Nodes of the reference faces in coordinates :math:`(s, t)`: the unit
triangle and the square :math:`[-1, 1]^2`. With the face nodes in the mesh
order, :math:`\\partial\\mathbf x/\\partial s \\times \\partial\\mathbf x/\\partial t`
follows the right-hand rule, i.e. points out of the domain for boundary faces."""

REFERENCE_FACE_AREA: dict[FaceType, float] = {FaceType.TRI: 0.5, FaceType.QUAD: 4.0}
"""Area of each reference face."""


def _as_face_points(st) -> np.ndarray:
    st = np.asarray(st, dtype=np.float64)
    if st.ndim == 1:
        st = st[None, :]
    if st.ndim != 2 or st.shape[1] != 2:
        raise ValueError(f"face points must have shape (n, 2), got {st.shape}")
    return st


def face_shape_functions(face_type: FaceType, st) -> np.ndarray:
    """P1 shape functions of a face: linear on triangles, bilinear on quadrilaterals.

    They are the traces of the cell shape functions of every cell type
    (including the rational pyramid basis), so boundary integrals only need
    the face nodes.

    Parameters
    ----------
    face_type : FaceType
        Face type.
    st : array_like
        Points ``(n, 2)`` (or one point ``(2,)``) in reference face coordinates.

    Returns
    -------
    numpy.ndarray
        Values, shape ``(n, n_nodes)``.
    """
    st = _as_face_points(st)
    s, t = st[:, 0], st[:, 1]
    if face_type == FaceType.TRI:
        return np.stack([1.0 - s - t, s, t], axis=1)
    if face_type == FaceType.QUAD:
        nd = REFERENCE_FACE_NODES[FaceType.QUAD]
        return 0.25 * (1.0 + s[:, None] * nd[:, 0]) * (1.0 + t[:, None] * nd[:, 1])
    raise ValueError(f"Unknown face type {face_type!r}")


def face_shape_gradients(face_type: FaceType, st) -> np.ndarray:
    """Derivatives of the face shape functions with respect to :math:`(s, t)`.

    Parameters
    ----------
    face_type : FaceType
        Face type.
    st : array_like
        Points ``(n, 2)`` in reference face coordinates.

    Returns
    -------
    numpy.ndarray
        Derivatives, shape ``(n, n_nodes, 2)``.
    """
    st = _as_face_points(st)
    n = len(st)
    if face_type == FaceType.TRI:
        g = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
        return np.broadcast_to(g, (n, 3, 2)).copy()
    if face_type == FaceType.QUAD:
        nd = REFERENCE_FACE_NODES[FaceType.QUAD]
        s, t = st[:, 0:1], st[:, 1:2]
        g = np.empty((n, 4, 2))
        g[:, :, 0] = 0.25 * nd[:, 0] * (1.0 + t * nd[:, 1])
        g[:, :, 1] = 0.25 * nd[:, 1] * (1.0 + s * nd[:, 0])
        return g
    raise ValueError(f"Unknown face type {face_type!r}")


@lru_cache(maxsize=None)
def face_quadrature(face_type: FaceType, degree: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Quadrature rule on a reference face.

    Triangles use the centroid rule (degree 1), the symmetric 3-point rule
    (degree 2) or a collapsed Gauss rule; quadrilaterals use tensor Gauss rules.

    Parameters
    ----------
    face_type : FaceType
        Face type.
    degree : int, optional
        Polynomial degree integrated exactly.

    Returns
    -------
    points : numpy.ndarray
        Points ``(n_q, 2)``.
    weights : numpy.ndarray
        Weights ``(n_q,)`` summing to the reference area.

    Raises
    ------
    ValueError
        If ``degree < 0`` or the face type is unknown.
    """
    if degree < 0:
        raise ValueError(f"degree must be >= 0, got {degree}")
    n = max(1, (degree + 2) // 2)
    if face_type == FaceType.TRI:
        if degree <= 1:
            return np.array([[1.0 / 3.0, 1.0 / 3.0]]), np.array([0.5])
        if degree == 2:
            a, b = 1.0 / 6.0, 2.0 / 3.0
            return np.array([[a, a], [b, a], [a, b]]), np.full(3, 1.0 / 6.0)
        u, wu = _gauss_legendre(n)
        u, wu = 0.5 * (u + 1.0), 0.5 * wu
        v, wv = _gauss_jacobi01(n, 1)
        pts = [(ui * (1.0 - vi), vi) for vi in v for ui in u]
        wts = [wui * wvi for wvi in wv for wui in wu]
        return np.array(pts), np.array(wts)
    if face_type == FaceType.QUAD:
        g, wg = _gauss_legendre(n)
        pts = np.array([(a, b) for b in g for a in g])
        wts = np.array([wa * wb for wb in wg for wa in wg])
        return pts, wts
    raise ValueError(f"Unknown face type {face_type!r}")


@dataclass(frozen=True)
class ReferenceFace:
    """Shape-function tables of one face type at the points of a quadrature rule.

    Attributes
    ----------
    face_type : FaceType
        Face type.
    degree : int
        Exactness degree of the rule.
    points : numpy.ndarray
        Quadrature points ``(n_q, 2)``.
    weights : numpy.ndarray
        Weights ``(n_q,)``.
    N : numpy.ndarray
        Shape functions ``(n_q, n_nodes)``.
    dN : numpy.ndarray
        Derivatives ``(n_q, n_nodes, 2)``.
    """

    face_type: FaceType
    degree: int
    points: np.ndarray
    weights: np.ndarray
    N: np.ndarray
    dN: np.ndarray


@lru_cache(maxsize=None)
def reference_face(face_type: FaceType, degree: int = 2) -> ReferenceFace:
    """Build (and cache) the shape-function tables of a face type.

    Parameters
    ----------
    face_type : FaceType
        Face type.
    degree : int, optional
        Exactness degree of the quadrature rule (default 2).

    Returns
    -------
    ReferenceFace
        Read-only tables.
    """
    pts, wts = face_quadrature(FaceType(face_type), degree)
    N = face_shape_functions(face_type, pts)
    dN = face_shape_gradients(face_type, pts)
    for a in (pts, wts, N, dN):
        a.setflags(write=False)
    return ReferenceFace(FaceType(face_type), degree, pts, wts, N, dN)
