"""Structured grids around swept, tapered wings with a sharp trailing edge, for inviscid flow.

O-grids around the airfoil sections are stacked along the span and connected to hexahedra. Beyond the tip, the interior of the last
section is continued to the far field, so that the flat tip and the flow around its edges are resolved without collapsed cells.

A section grid is made in the plane :math:`\\zeta` of the Joukowski map

.. math:: x + iz = x_f + \\tfrac14(1-x_f)\\,(\\zeta + 2 + \\zeta^{-1}) ,

which takes the unit circle to the slit between the trailing edge and the focus :math:`x_f` of the nose, half a nose radius behind the
leading edge. A thin airfoil is nearly a circle there. Grid lines that are straight in :math:`\\ln\\zeta` are therefore nearly
orthogonal, and the cells near both edges are small in both directions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rans_warp.mesh.elements import CellType, FaceType
from rans_warp.mesh.generators import _orient
from rans_warp.mesh.mesh import Marker, UnstructuredMesh
from rans_warp.mesh.topology import orient_boundary_faces

__all__ = ["WingPlanform", "section_grid", "wing_mesh"]


@dataclass(frozen=True)
class WingPlanform:
    """A trapezoidal half wing with its root at :math:`y=0`.

    Attributes
    ----------
    root_chord, tip_chord, semispan : float
        Lengths.
    sweep : float
        Displacement of the leading edge along :math:`x` between root and tip.
    """

    root_chord: float
    tip_chord: float
    semispan: float
    sweep: float

    @property
    def area(self) -> float:
        """Area of the half wing."""
        return 0.5 * (self.root_chord + self.tip_chord) * self.semispan


def section_grid(x: np.ndarray, z: np.ndarray, nose_radius: float, around: int, layers: int, radius: float) -> np.ndarray:
    """O-grid around a symmetric airfoil of unit chord with a sharp trailing edge.

    Parameters
    ----------
    x, z : numpy.ndarray
        Ordinates of the upper side, from the leading edge ``(0, 0)`` to the trailing edge; the last ``z`` is closed to zero by a
        linear change of the thickness.
    nose_radius : float
        Radius of the leading edge.
    around, layers : int
        Cells around the section (even) and away from it.
    radius : float
        Radius of the outer boundary.

    Returns
    -------
    numpy.ndarray
        Points ``(layers + 1, around, 2)``: from the trailing edge over the upper side; the first layer is the airfoil.
    """
    if around < 8 or around % 2 or layers < 2:
        raise ValueError("a section needs an even number of at least 8 cells around it, and 2 layers")
    x, z = np.asarray(x, dtype=np.float64), np.asarray(z, dtype=np.float64)
    focus = 0.5 * nose_radius
    scale = 0.25 * (1.0 - focus)
    z = z - z[-1] * x

    def to_circle(w):
        t = (w - focus) / scale - 2.0
        root = np.sqrt(t - 2.0 + 0j) * np.sqrt(t + 2.0 + 0j)
        s = 0.5 * (t + root)
        return np.where(np.abs(s) >= 1.0, s, 1.0 / s)

    # the surface in the plane of the circle, as a smooth radius over the angle; ordinates as a spline in the square root of x
    upper = to_circle(x + 1j * z)
    angle, height = np.angle(upper), np.log(np.abs(upper))
    angle[0], angle[-1] = np.pi, 0.0
    theta = np.linspace(0.0, np.pi, around // 2 + 1)
    log_r = _monotone(angle[::-1], height[::-1], theta)
    log_r = np.concatenate([log_r, log_r[-2:0:-1]])
    theta = 2.0 * np.pi * np.arange(around) / around
    outer = np.log(radius / scale)
    # even steps in ln r are cells of constant shape; the surface radius is blended out
    s = np.linspace(0.0, 1.0, layers + 1)[:, None]
    zeta = np.exp(log_r + s * (outer - log_r) + 1j * theta)
    w = focus + scale * (zeta + 2.0 + 1.0 / zeta)
    out = np.stack([w.real, w.imag], axis=-1)
    out[0, 0] = 1.0, 0.0
    return out


def _monotone(t: np.ndarray, f: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Piecewise cubic interpolation without overshoot (Fritsch and Butland)."""
    h, d = np.diff(t), np.diff(f) / np.diff(t)
    m = np.zeros_like(f)
    same = d[1:] * d[:-1] > 0.0
    w1, w2 = 2.0 * h[1:] + h[:-1], h[1:] + 2.0 * h[:-1]
    m[1:-1][same] = ((w1 + w2)[same]) / (w1[same] / d[:-1][same] + w2[same] / d[1:][same])
    m[0], m[-1] = d[0], d[-1]
    i = np.clip(np.searchsorted(t, x) - 1, 0, len(h) - 1)
    u = (x - t[i]) / h[i]
    return ((1 + 2 * u) * (1 - u) ** 2 * f[i] + u * (1 - u) ** 2 * h[i] * m[i]
            + u * u * (3 - 2 * u) * f[i + 1] + u * u * (u - 1) * h[i] * m[i + 1])


def _stations(semispan: float, cells: int, tip_step: float, beyond: int, far: float) -> tuple[np.ndarray, np.ndarray]:
    """Span stations on the wing, refined towards the tip, and beyond it, in geometric progressions."""
    def progression(length, first, n):
        if first * n >= length:
            return np.linspace(0.0, length, n + 1)
        lo, hi = 1.0 + 1e-9, 10.0
        for _ in range(200):
            r = 0.5 * (lo + hi)
            lo, hi = (r, hi) if first * (r**n - 1.0) / (r - 1.0) < length else (lo, r)
        g = np.concatenate([[0.0], np.cumsum(first * lo ** np.arange(n))])
        return g * length / g[-1]

    return semispan - progression(semispan, tip_step, cells)[::-1], semispan + progression(far - semispan, tip_step, beyond)[1:]


def wing_mesh(planform: WingPlanform, x: np.ndarray, z: np.ndarray, nose_radius: float, around: int = 80, layers: int = 24,
              span: int = 16, beyond: int = 10, interior: int = 2, tip_step: float = 0.02, far: float = 15.0) -> UnstructuredMesh:
    """Grid of hexahedra, with prisms along the edges of the tip interior, around a half wing.

    Parameters
    ----------
    planform : WingPlanform
        The wing.
    x, z, nose_radius
        Its section, as in :func:`section_grid`.
    around, layers : int, optional
        Cells around the section and away from it.
    span, beyond : int, optional
        Cells along the span on the wing and between the tip and the far field.
    interior : int, optional
        Cells across the thickness beyond the tip.
    tip_step : float, optional
        Span of the cells next to the tip, in root chords.
    far : float, optional
        Distance of the far field, in root chords.

    Returns
    -------
    UnstructuredMesh
        Markers ``wing`` (with the tip), ``symmetry`` (:math:`y=0`) and ``farfield``.

    Raises
    ------
    ValueError
        For grid sizes that are too small.
    """
    if span < 1 or beyond < 1 or interior < 1:
        raise ValueError("the grid needs cells along the span, beyond the tip and across the tip")
    c0 = planform.root_chord
    unit = section_grid(x, z, nose_radius, around, layers, far)
    on, off = _stations(planform.semispan, span, tip_step * c0, beyond, planform.semispan + far * c0)
    # sections move with the wing near it; the far field is a cylinder around the root chord. The blending is slow in the distance
    # behind the trailing edge, where the cells are smallest
    s = (unit[:, :1, 0] - 1.0) / (unit[-1, 0, 0] - 1.0)
    blend = 1.0 - s * s * (3.0 - 2.0 * s)
    # interior of the section: straight lines between upper and lower side
    half = around // 2
    up, low = np.arange(1, half), around - np.arange(1, half)
    frac = np.arange(1, interior)[:, None, None] / interior
    inner = ((1.0 - frac) * unit[0, low] + frac * unit[0, up]).reshape(-1, 2)

    def place(p, y, b):
        eta = min(y / planform.semispan, 1.0)
        chord = c0 + (planform.tip_chord - c0) * eta
        X = b * (planform.sweep * eta + chord * p[..., 0]) + (1.0 - b) * c0 * p[..., 0]
        Z = (b * chord + (1.0 - b) * c0) * p[..., 1]
        return np.stack([X, np.full_like(X, y), Z], axis=-1).reshape(-1, 3)

    ring, n_ring, n_inner = unit.reshape(layers + 1, around, 2), (layers + 1) * around, len(inner)
    points = [place(ring, y, blend) for y in on]
    points[-1] = np.concatenate([points[-1], place(inner, on[-1], 1.0)])
    points += [np.concatenate([place(ring, y, blend), place(inner, y, 1.0)]) for y in off]
    start = np.concatenate([[0], np.cumsum([len(p) for p in points])])

    j, i = np.meshgrid(np.arange(layers), np.arange(around), indexing="ij")
    j, i, nx = j.ravel(), i.ravel(), (i.ravel() + 1) % around
    quads = np.stack([j * around + i, j * around + nx, (j + 1) * around + nx, (j + 1) * around + i], axis=1)

    # interior faces: rows across the thickness from the lower (0) to the upper side (interior), between trailing and leading edge
    col = np.empty((interior + 1, half - 1), dtype=np.int64)
    col[0], col[-1] = low, up
    col[1:-1] = n_ring + np.arange(n_inner).reshape(interior - 1, half - 1)
    cap = np.stack([col[:-1, :-1], col[:-1, 1:], col[1:, 1:], col[1:, :-1]], axis=-1).reshape(-1, 4)
    caps = np.concatenate([np.stack([np.zeros(interior, dtype=np.int64), col[:-1, 0], col[1:, 0]], axis=1),
                           np.stack([np.full(interior, half), col[1:, -1], col[:-1, -1]], axis=1)])

    n_st, last = len(start) - 1, len(on) - 1

    def layer(faces, k):
        return np.concatenate([faces + start[k], faces + start[k + 1]], axis=1)

    hexes = [layer(quads, k) for k in range(n_st - 1)] + [layer(cap, k) for k in range(last, n_st - 1)]
    prisms = [layer(caps, k) for k in range(last, n_st - 1)]
    a = np.arange(around)
    strip = np.stack([a, (a + 1) % around], axis=1)

    def side(edge, k):
        return np.stack([edge[:, 0] + start[k], edge[:, 1] + start[k], edge[:, 1] + start[k + 1], edge[:, 0] + start[k + 1]], axis=1)

    quad_faces = {"wing": [side(strip, k) for k in range(last)] + [cap + start[last]],
                  "symmetry": [quads + start[0]],
                  "farfield": [side(strip + layers * around, k) for k in range(n_st - 1)] + [quads + start[-2], cap + start[-2]]}
    tri_faces = {"wing": [caps + start[last]], "symmetry": [], "farfield": [caps + start[-2]]}
    markers = [Marker(m) for m in quad_faces]
    faces, ids = {}, {}
    for ft, groups, nn in ((FaceType.QUAD, quad_faces, 4), (FaceType.TRI, tri_faces, 3)):
        parts = [np.concatenate(g) if g else np.zeros((0, nn), dtype=np.int64) for g in groups.values()]
        faces[ft] = np.concatenate(parts)
        ids[ft] = np.repeat(np.arange(len(parts)), [len(p) for p in parts])
    coords = np.concatenate(points)
    cells = {ct: _orient(coords, np.concatenate(c), ct) for ct, c in ((CellType.HEX, hexes), (CellType.PRISM, prisms))}
    mesh, _ = orient_boundary_faces(UnstructuredMesh(coords, cells, faces, ids, markers))
    mesh.validate()
    return mesh
