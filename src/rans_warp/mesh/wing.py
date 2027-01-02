"""Structured grids around swept, tapered wings with a sharp trailing edge.

**Inviscid flow** (:func:`wing_mesh`). O-grids around the airfoil sections are stacked along the span and connected to hexahedra. Beyond the tip, the interior of the last
section is continued to the far field, so that the flat tip and the flow around its edges are resolved without collapsed cells.

A section grid is made in the plane :math:`\\zeta` of the Joukowski map

.. math:: x + iz = x_f + \\tfrac14(1-x_f)\\,(\\zeta + 2 + \\zeta^{-1}) ,

which takes the unit circle to the slit between the trailing edge and the focus :math:`x_f` of the nose, half a nose radius behind the
leading edge. A thin airfoil is nearly a circle there. Grid lines that are straight in :math:`\\ln\\zeta` are therefore nearly
orthogonal, and the cells near both edges are small in both directions.

**Viscous flow** (:func:`viscous_wing_mesh`). C-grids with a cut along the wake, stacked in the same way. Thin cells of an O-grid would
have an angle of almost 180 degrees at the sharp trailing edge. The grid lines leave the section along its normal, turned upright behind
the thickest point so that they do not cross those of the wake, and fan out with the distance. Their angles never decrease from the
wake to the nose, so neighbouring lines never meet. The wall spacing is the same along the section, at the flat tip and across it.

The tip can also be rounded: half of the grid of the last section is turned about its chord line, from the lower to the upper side. The
tip is then half a body of revolution, as on the ONERA M6 wing, the wall spacing goes around it unchanged, and no grid lines beyond the
tip are needed. The cells along the chord line are prisms, with pyramids at the trailing edge. At incidence, the flow around the edges
of a flat tip expands so strongly that a turbulent transonic case may not converge.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rans_warp.mesh.elements import CellType, FaceType
from rans_warp.mesh.generators import _orient
from rans_warp.mesh.mesh import Marker, UnstructuredMesh
from rans_warp.mesh.topology import orient_boundary_faces

__all__ = ["WingPlanform", "section_grid", "viscous_section_grid", "viscous_wing_mesh", "wing_mesh"]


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
    focus, scale, angle, height = _circle_plane(x, z, nose_radius)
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


def _circle_plane(x: np.ndarray, z: np.ndarray, nose_radius: float) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Focus and scale of the Joukowski map, and the ordinates in its plane: angles from pi (nose) to 0, logarithms of the radii."""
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
    return focus, scale, angle, height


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


def _progression(length: float, first: float, n: int) -> np.ndarray:
    """``n`` cells from 0 to ``length`` in a geometric progression, the first one of size ``first``."""
    if first * n >= length:
        return np.linspace(0.0, length, n + 1)
    lo, hi = 1.0 + 1e-9, 10.0
    for _ in range(200):
        r = 0.5 * (lo + hi)
        lo, hi = (r, hi) if first * (r**n - 1.0) / (r - 1.0) < length else (lo, r)
    g = np.concatenate([[0.0], np.cumsum(first * lo ** np.arange(n))])
    return g * length / g[-1]

def _two_sided(n: int, first: float, last: float) -> np.ndarray:
    """``n`` cells from 0 to 1 with given sizes at both ends (Vinokur's hyperbolic tangent); even cells if these are not small."""
    b = 1.0 / (n * np.sqrt(first * last))
    if b <= 1.0 + 1e-9:
        return np.linspace(0.0, 1.0, n + 1)
    lo, hi = 1e-9, 100.0  # sinh(d) / d = b
    for _ in range(200):
        d = 0.5 * (lo + hi)
        lo, hi = (d, hi) if np.sinh(d) < b * d else (lo, d)
    u = 0.5 * (1.0 + np.tanh(d * (np.linspace(0.0, 1.0, n + 1) - 0.5)) / np.tanh(0.5 * d))
    a = np.sqrt(last / first)
    t = u / (a + (1.0 - a) * u)
    t[0], t[-1] = 0.0, 1.0
    return t


def _stations(semispan: float, cells: int, tip_step: float, beyond: int, far: float,
              off_step: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Span stations on the wing, refined towards the tip, and beyond it, in geometric progressions.

    ``off_step`` is the size of the first cell beyond the tip (default: ``tip_step``)."""
    return (semispan - _progression(semispan, tip_step, cells)[::-1],
            semispan + _progression(far - semispan, off_step or tip_step, beyond)[1:])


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

    ring, n_ring = unit.reshape(layers + 1, around, 2), (layers + 1) * around
    points = [place(ring, y, blend) for y in on]
    points[-1] = np.concatenate([points[-1], place(inner, on[-1], 1.0)])
    points += [np.concatenate([place(ring, y, blend), place(inner, y, 1.0)]) for y in off]

    j, i = np.meshgrid(np.arange(layers), np.arange(around), indexing="ij")
    j, i, nx = j.ravel(), i.ravel(), (i.ravel() + 1) % around
    quads = np.stack([j * around + i, j * around + nx, (j + 1) * around + nx, (j + 1) * around + i], axis=1)

    a = np.arange(around)
    strip = np.stack([a, (a + 1) % around], axis=1)
    return _stack(points, len(on) - 1, quads, strip, strip + layers * around, _interior_rows(low, up, n_ring, interior), 0, half)


def viscous_section_grid(x: np.ndarray, z: np.ndarray, nose_radius: float, around: int, wake: int, layers: int, radius: float,
                         wall_spacing: float, nose_step: float = 2e-4, trailing_step: float = 2e-3,
                         wake_spread: float = 0.0) -> np.ndarray:
    """C-grid around a symmetric airfoil of unit chord with a sharp trailing edge.

    Parameters
    ----------
    x, z, nose_radius
        The airfoil, as in :func:`section_grid`.
    around, wake, layers : int
        Cells around the section (even), along the wake and away from the section.
    radius : float
        Distance of the outer boundary from the section and length of the wake.
    wall_spacing : float
        Size of the cells at the wall in the direction away from it.
    nose_step, trailing_step : float, optional
        Length of the cells along the wall at the nose and at the trailing edge.
    wake_spread : float, optional
        About the smallest thickness of the cells in the wake per distance behind the trailing edge (the columns keep their length, which
        takes up to a tenth away). 0 keeps the thickness of the cells at the wall down to the outer boundary, where they are extremely
        flat for small ``wall_spacing``.

    Returns
    -------
    numpy.ndarray
        Points ``(layers + 1, 2 * wake + around + 1, 2)``: from the end of the wake to the trailing edge, over the lower side, the nose
        and the upper side back to the trailing edge, and along the wake again. The first layer is the wake and the airfoil.
    """
    if around < 8 or around % 2 or layers < 2 or wake < 1:
        raise ValueError("a section needs an even number of at least 8 cells around it, 2 layers and a cell along the wake")
    if not 0.0 < wall_spacing < radius / layers:
        raise ValueError("the wall spacing must be positive and smaller than that of even layers")
    if not 0.0 <= wake_spread < 1.0 / layers:
        raise ValueError("wake_spread must not be negative and must be smaller than 1 / layers")
    focus, scale, angle, height = _circle_plane(x, z, nose_radius)
    t = np.pi * (1.0 - np.linspace(0.0, 1.0, 8001) ** 2)  # fine points of the upper side, dense at the nose
    zeta = np.exp(_monotone(angle[::-1], height[::-1], t) + 1j * t)
    w = focus + scale * (zeta + 2.0 + 1.0 / zeta)
    w[0], w[-1] = w[0].real, 1.0
    length = np.concatenate([[0.0], np.cumsum(np.abs(np.diff(w)))])
    slope = np.gradient(w.imag, length) * -1.0 + 1j * np.gradient(w.real, length)  # the normal
    slope[0] = -1.0
    # its angle, from pi at the nose to a right angle at the thickest point and behind it
    normal = np.maximum(np.minimum.accumulate(np.angle(slope)), 0.5 * np.pi)
    half = around // 2
    s = length[-1] * _two_sided(half, nose_step / length[-1], trailing_step / length[-1])
    wall = np.interp(s, length, w.real) + 1j * np.interp(s, length, w.imag)
    near = np.interp(s, length, normal)
    far = 0.5 * np.pi * (2.0 - np.arange(half + 1) / half)
    # upper side and wake: integrate the direction, which turns from the normal to evenly spread angles
    foot = np.concatenate([wall, 1.0 + _progression(radius, trailing_step, wake)[1:]])
    near, far = (np.concatenate([a, np.full(wake, 0.5 * np.pi)]) for a in (near, far))
    d, sub = _progression(radius, wall_spacing, layers), 16
    fine = np.concatenate([d[:-1, None] + np.diff(d)[:, None] * (np.arange(sub) + 0.5) / sub], axis=0)
    turn = (fine / (fine + 0.5))[..., None]
    steps = (np.exp(1j * ((1.0 - turn) * near + turn * far)) * (np.diff(d) / sub)[:, None, None]).sum(axis=1)
    upper = np.concatenate([foot[None], foot + np.cumsum(steps, axis=0)])
    if wake_spread > 0.0:  # the columns of the wake are straight; thicken their thin cells and keep their length
        behind = foot[half + 1:].real - 1.0
        size = np.hypot(np.diff(d)[:, None], wake_spread * behind)
        upper[1:, half + 1:] = foot[half + 1:] + 1j * np.cumsum(size, axis=0) * (radius / size.sum(axis=0))
    upper[:, 0] = upper[:, 0].real
    both = np.concatenate([upper[:, :0:-1].conj(), upper], axis=1)
    return np.stack([both.real, both.imag + 0.0], axis=-1)


def viscous_wing_mesh(planform: WingPlanform, x: np.ndarray, z: np.ndarray, nose_radius: float, wall_spacing: float = 2.5e-5,
                      around: int = 112, wake: int = 24, layers: int = 64, span: int = 24, beyond: int = 36, interior: int = 12,
                      tip_step: float = 5e-4, far: float = 15.0, nose_step: float = 2e-4,
                      trailing_step: float = 2e-3, tip: str = "flat", wake_spread: float = 0.0) -> UnstructuredMesh:
    """Grid of hexahedra for viscous flow around a half wing, with a few prisms at the tip.

    Parameters
    ----------
    planform : WingPlanform
        The wing.
    x, z, nose_radius
        Its section, as in :func:`section_grid`.
    wall_spacing : float, optional
        Size of the first cell away from the wall, in local chords along the span and in root chords at the flat tip.
    around, wake, layers : int, optional
        Cells of the sections, as in :func:`viscous_section_grid`.
    span, beyond : int, optional
        Cells along the span on the wing and between a flat tip and the far field.
    interior : int, optional
        Cells across the thickness beyond a flat tip, refined towards both sides, or around a round tip from the lower to the upper side.
    tip_step : float, optional
        Span of the last cells on the wing, in root chords.
    far : float, optional
        Distance of the far field, in local chords in the planes of the sections and in root chords along the span.
    nose_step, trailing_step : float, optional
        Length of the cells along the wall at both edges in chords, as in :func:`viscous_section_grid`.
    tip : {"flat", "round"}, optional
        Shape of the tip. A round one is the last section turned about its chord line; it extends beyond the semispan by half the
        thickness, and ``beyond`` is not used.
    wake_spread : float, optional
        Smallest thickness of the cells in the wake per distance behind the trailing edge, as in :func:`viscous_section_grid`.

    Returns
    -------
    UnstructuredMesh
        Markers as in :func:`wing_mesh`.

    Raises
    ------
    ValueError
        For grid sizes that are too small and unknown shapes of the tip.
    """
    if tip not in ("flat", "round"):
        raise ValueError(f"the tip must be 'flat' or 'round', not {tip!r}")
    if span < 1 or interior < 1:
        raise ValueError("the grid needs cells along the span and across the tip")
    if tip == "flat" and beyond < 1:
        raise ValueError("a flat tip needs cells beyond it")
    if tip == "round" and interior < 2:
        raise ValueError("a round tip needs at least 2 cells around it")
    c0, half = planform.root_chord, around // 2
    unit = viscous_section_grid(x, z, nose_radius, around, wake, layers, far, wall_spacing, nose_step, trailing_step,
                                wake_spread)
    on, off = _stations(planform.semispan, span, tip_step * c0, max(beyond, 1), planform.semispan + far * c0, wall_spacing * c0)
    # numbers: both sides of the wake and the trailing edge are the same nodes
    n = 2 * wake + around + 1
    number = np.arange((layers + 1) * n).reshape(layers + 1, n) - (wake + 1)
    number[0] += wake + 1
    number[0, wake + around:] = np.arange(wake, -1, -1)
    section = np.concatenate([unit[0, :wake + around], unit[1:].reshape(-1, 2)])
    low, up = number[0, wake + 1:wake + half], number[0, wake + around - 1:wake + half:-1]
    a, b = section[low], section[up]
    thickness = b[:, 1] - a[:, 1]
    first = np.minimum(wall_spacing / thickness, 1.0 / interior)
    frac = np.stack([_two_sided(interior, f, f) for f in first], axis=1)[1:-1, :, None]
    section_and_tip = np.concatenate([section, ((1.0 - frac) * a + frac * b).reshape(-1, 2)])

    def place(p, y):
        eta = min(y / planform.semispan, 1.0)
        chord = c0 + (planform.tip_chord - c0) * eta
        return np.stack([planform.sweep * eta + chord * p[:, 0], np.full(len(p), y), chord * p[:, 1]], axis=-1)

    if tip == "round":
        return _round_tip([place(section, y) for y in on], number, wake, half, interior)
    points = [place(section, y) for y in on[:-1]] + [place(section_and_tip, y) for y in np.concatenate([on[-1:], off])]
    quads = np.stack([number[:-1, :-1], number[:-1, 1:], number[1:, 1:], number[1:, :-1]], axis=-1).reshape(-1, 4)
    line = lambda e: np.stack([e[:-1], e[1:]], axis=1)  # noqa: E731
    outer = np.concatenate([line(number[-1]), line(number[:, 0]), line(number[:, -1])])
    return _stack(points, len(on) - 1, quads, line(number[0, wake:wake + around + 1]), outer,
                  _interior_rows(low, up, len(section), interior), wake, wake + half)


def _interior_rows(low: np.ndarray, up: np.ndarray, start: int, interior: int) -> np.ndarray:
    """Nodes of the interior of a section, ``(interior + 1, columns)``, from the lower to the upper side."""
    rows = np.empty((interior + 1, len(low)), dtype=np.int64)
    rows[0], rows[-1] = low, up
    rows[1:-1] = start + np.arange((interior - 1) * len(low)).reshape(interior - 1, len(low))
    return rows


def _stack(points: list, last: int, quads: np.ndarray, wall: np.ndarray, outer: np.ndarray, rows: np.ndarray, trailing: int,
           leading: int) -> UnstructuredMesh:
    """Connect section grids along the span.

    Parameters
    ----------
    points : list of numpy.ndarray
        Points of every station; those of the interior follow the others from station ``last`` (the tip) on.
    last : int
        Station of the tip.
    quads, wall, outer : numpy.ndarray
        Faces of a section around the wing, and its edges on the wall and at the far field.
    rows : numpy.ndarray
        Nodes of the interior, as from :func:`_interior_rows`, ordered from the trailing to the leading edge.
    trailing, leading : int
        Nodes of the two edges.
    """
    start = np.concatenate([[0], np.cumsum([len(p) for p in points])])
    interior = len(rows) - 1
    cap = np.stack([rows[:-1, :-1], rows[:-1, 1:], rows[1:, 1:], rows[1:, :-1]], axis=-1).reshape(-1, 4)
    caps = np.concatenate([np.stack([np.full(interior, trailing), rows[:-1, 0], rows[1:, 0]], axis=1),
                           np.stack([np.full(interior, leading), rows[1:, -1], rows[:-1, -1]], axis=1)])

    n_st = len(points)

    def layer(faces, k):
        return np.concatenate([faces + start[k], faces + start[k + 1]], axis=1)

    hexes = [layer(quads, k) for k in range(n_st - 1)] + [layer(cap, k) for k in range(last, n_st - 1)]
    prisms = [layer(caps, k) for k in range(last, n_st - 1)]

    def side(edge, k):
        return np.stack([edge[:, 0] + start[k], edge[:, 1] + start[k], edge[:, 1] + start[k + 1], edge[:, 0] + start[k + 1]], axis=1)

    quad_faces = {"wing": [side(wall, k) for k in range(last)] + [cap + start[last]],
                  "symmetry": [quads + start[0]],
                  "farfield": [side(outer, k) for k in range(n_st - 1)] + [quads + start[-2], cap + start[-2]]}
    tri_faces = {"wing": [caps + start[last]], "symmetry": [], "farfield": [caps + start[-2]]}
    return _assemble(np.concatenate(points), {CellType.HEX: hexes, CellType.PRISM: prisms}, quad_faces, tri_faces)


def _assemble(coords: np.ndarray, cells: dict, quad_faces: dict, tri_faces: dict) -> UnstructuredMesh:
    """Mesh from lists of cells by type and lists of boundary faces by marker, with all orientations put right."""
    markers = [Marker(m) for m in quad_faces]
    faces, ids = {}, {}
    for ft, groups, nn in ((FaceType.QUAD, quad_faces, 4), (FaceType.TRI, tri_faces, 3)):
        parts = [np.concatenate(g) if g else np.zeros((0, nn), dtype=np.int64) for g in groups.values()]
        faces[ft] = np.concatenate(parts)
        ids[ft] = np.repeat(np.arange(len(parts)), [len(p) for p in parts])
    cells = {ct: _orient(coords, np.concatenate(c), ct) for ct, c in cells.items()}
    mesh, _ = orient_boundary_faces(UnstructuredMesh(coords, cells, faces, ids, markers))
    mesh.validate()
    return mesh


def _round_tip(points: list, number: np.ndarray, wake: int, half: int, interior: int) -> UnstructuredMesh:
    """Connect section grids along the span and turn the last one about its chord line around the tip.

    Parameters
    ----------
    points : list of numpy.ndarray
        Points of every station, the last one at the tip.
    number : numpy.ndarray
        Nodes of a section ``(layers + 1, 2 * wake + 2 * half + 1)``, as from :func:`viscous_section_grid`, both sides of the wake being
        the same nodes.
    wake, half : int
        Cells along the wake and along one side of the section.
    interior : int
        Cells around the tip.

    Notes
    -----
    The cell at the wall next to the trailing edge would become a hexahedron with one collapsed edge. It is therefore cut in two along
    the whole span: the part at the edge becomes a pyramid at the tip, the other one a prism.
    """
    n_sec, n_st, centre, te = len(points[0]), len(points), wake + half, half
    base = (n_st - 1) * n_sec
    # rings (layer, column from the nose to the end of the wake) of nodes around the chord line, from the lower to the upper side
    rings = [number[:, centre::-1] + base, number[:, centre:] + base]
    axis = np.zeros(rings[1].shape, dtype=bool)
    axis[:, 0] = axis[0, te:] = True
    upper = points[-1][rings[1] - base]
    middle, extra = [], []
    for m in range(1, interior):
        phi = np.pi * (m / interior - 0.5)
        ring = rings[1].copy()
        ring[~axis] = n_st * n_sec + sum(len(e) for e in extra) + np.arange(np.count_nonzero(~axis))
        x, y, z = upper[~axis].T
        extra.append(np.stack([x, y + z * np.cos(phi), z * np.sin(phi)], axis=1))
        middle.append(ring)
    rings = [rings[0], *middle, rings[1]]

    corners = lambda r: np.stack([r[:-1, :-1], r[:-1, 1:], r[1:, 1:], r[1:, :-1]], axis=-1)  # noqa: E731
    # the wing: every quadrilateral of a section but the two that are cut
    quads = corners(number)
    cut = np.zeros(quads.shape[:2], dtype=bool)
    cut[0, [wake, wake + 2 * half - 1]] = True
    (t0, a0, b0, c0), (a1, t1, c1, b1) = quads[0, wake], quads[0, wake + 2 * half - 1]
    tris = np.array([[t0, a0, c0], [a0, b0, c0], [a1, t1, c1], [a1, c1, b1]])
    quads = quads[~cut]
    layer = lambda f, k: np.concatenate([f + k * n_sec, f + (k + 1) * n_sec], axis=1)  # noqa: E731
    hexes, prisms = ([layer(f, k) for k in range(n_st - 1)] for f in (quads, tris))
    pyramids = []
    line = lambda e: np.stack([e[:-1], e[1:]], axis=1)  # noqa: E731
    side = lambda e, f: np.stack([e[:, 0], e[:, 1], f[:, 1], f[:, 0]], axis=1)  # noqa: E731
    wall = line(number[0, wake:wake + 2 * half + 1])
    outer = np.concatenate([line(number[-1]), line(number[:, 0]), line(number[:, -1])])
    quad_faces = {"wing": [side(wall + k * n_sec, wall + (k + 1) * n_sec) for k in range(n_st - 1)], "symmetry": [quads],
                  "farfield": [side(outer + k * n_sec, outer + (k + 1) * n_sec) for k in range(n_st - 1)]}
    tri_faces = {"wing": [], "symmetry": [tris], "farfield": []}
    # the tip
    regular = np.ones((axis.shape[0] - 1, axis.shape[1] - 1), dtype=bool)
    regular[:, 0] = regular[0, te - 1:] = False
    wedge = lambda e, f: np.concatenate([np.stack([e[:, k], e[:, k + 1], f[:, k + 1]], axis=1) for k in (0, 2)], axis=1)  # noqa: E731
    for r, q in zip(rings[:-1], rings[1:], strict=True):
        e, f = corners(r), corners(q)
        hexes.append(np.concatenate([e[regular], f[regular]], axis=1))
        nose_e, nose_f = (g[:, 0][:, [0, 1, 3, 2]] for g in (e, f))  # an edge of the chord line ahead of the nose, 0 to 3
        prisms.append(wedge(nose_e, nose_f))
        wake_e, wake_f = (g[0, te:][:, [0, 3, 1, 2]] for g in (e, f))  # and in the wake, 0 to 1
        prisms.append(wedge(wake_e, wake_f))
        (a, t, c, b), (a_, _, c_, b_) = e[0, te - 1], f[0, te - 1]
        prisms.append(np.array([[a, c, b, a_, c_, b_]]))
        pyramids.append(np.array([[a, c, c_, a_, t]]))
        for name, edge_e, edge_f in (("wing", r[0, :te + 1], q[0, :te + 1]), ("farfield", r[-1], q[-1]), ("farfield", r[:, -1], q[:, -1])):
            u, v = line(edge_e), line(edge_f)
            first, second = u[:, 0] == v[:, 0], u[:, 1] == v[:, 1]  # nodes on the chord line
            quad_faces[name].append(side(u, v)[~first & ~second])
            tri_faces[name] += [np.stack([u[first, 0], u[first, 1], v[first, 1]], axis=1),
                                np.stack([u[second, 0], u[second, 1], v[second, 0]], axis=1)]
    cells = {CellType.HEX: hexes, CellType.PRISM: prisms, CellType.PYR: pyramids}
    return _assemble(np.concatenate([*points, *extra]), cells, quad_faces, tri_faces)
