"""Sectional cuts of surface solutions (e.g. :math:`C_p` at span stations).

Works on the surfaces written by :func:`rans_warp.io.pyvista_io.write_boundary`
(``<name>_walls.vtp`` of :func:`rans_warp.solver.driver.run_case`), which carry
``marker`` cell data and ``marker_names`` field data.

:func:`surface_section` returns the longest curve of a cut. :func:`element_sections` returns all of them and tells
the elements of a high-lift wing apart. Marker names alone do not settle that: on the CRM-HLS the marker ``FLAP_COVE`` is
the rear end of the main wing, and ``SLAT_BRACKETS`` belongs to neither element. So the names only vote:

1. Brackets, fairings, the fuselage and the like are taken out of the cut by name.
2. What is left falls into connected curves, one per element. The names on a curve vote with their length.
3. Curves without a known name are placed by position: the longest one is the main wing, those that start ahead of it
   are slats, and those behind its middle that end aft of it are flaps.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pyvista as pv

__all__ = ["ELEMENTS", "ElementCurve", "Section", "element_of_marker", "element_sections", "select_markers",
           "surface_section"]

#: Elements a curve of a cut can belong to; ``"other"`` holds brackets, fairings, bodies.
ELEMENTS = ("slat", "main", "flap", "other")

_OTHER = re.compile(r"BRACKET|TRACK|FAIRING|SUPPORT|STRUT|PYLON|NAC(ELLE)?(?![A-Z])|FUSE|BODY|CHINE|WINDSHIELD")
_MAIN = re.compile(r"WING|MAIN|COVE")
_SLAT = re.compile(r"SLAT|KRUE?GER")
_FLAP = re.compile(r"FLAP")


@dataclass(frozen=True)
class Section:
    """An ordered cut through a surface.

    Attributes
    ----------
    points : numpy.ndarray
        ``(n, 3)`` points along the cut, in order around the closed curve.
    x_c : numpy.ndarray
        Chordwise coordinate scaled to ``[0, 1]`` (leading to trailing edge).
    values : numpy.ndarray
        The sampled field at the points.
    """

    points: np.ndarray
    x_c: np.ndarray
    values: np.ndarray


def select_markers(surface: pv.PolyData, markers) -> pv.PolyData:
    """Keep the faces of the given boundary markers.

    Parameters
    ----------
    surface : pyvista.PolyData
        Surface with ``marker`` cell data and ``marker_names`` field data.
    markers : iterable of str
        Marker names to keep.

    Returns
    -------
    pyvista.PolyData
        The selected faces.

    Raises
    ------
    KeyError
        If a marker is not on the surface.
    """
    names = [str(n) for n in surface.field_data["marker_names"]]
    try:
        ids = [names.index(m) for m in markers]
    except ValueError:
        raise KeyError(f"Markers {list(markers)} not all in {names}") from None
    keep = np.isin(surface.cell_data["marker"], ids)
    return surface.extract_cells(keep).extract_surface(algorithm=None)


def surface_section(surface: pv.PolyData, origin, normal=(0.0, 1.0, 0.0), field: str = "cp",
                    chord_axis: int = 0) -> Section:
    """Cut a surface with a plane and return the ordered section.

    Parameters
    ----------
    surface : pyvista.PolyData
        Surface carrying the point field ``field``.
    origin, normal : array_like
        Point on the cutting plane and its normal.
    field : str, optional
        Point-data array to sample.
    chord_axis : int, optional
        Coordinate axis along the chord (``x_c`` is this coordinate scaled to
        ``[0, 1]`` over the section).

    Returns
    -------
    Section
        Points, chordwise coordinate and field values of the longest
        connected curve of the cut.

    Raises
    ------
    ValueError
        If the plane does not cut the surface.
    """
    cut = surface.slice(normal=normal, origin=origin)
    if cut.n_points == 0:
        raise ValueError(f"The plane through {tuple(origin)} does not cut the surface")
    strips = cut.strip(join=True, max_length=10**9)
    lines = strips.lines
    best, k = None, 0
    while k < len(lines):  # VTK cell array: n, i0, ..., i(n-1)
        n = lines[k]
        ids = lines[k + 1:k + 1 + n]
        if best is None or len(ids) > len(best):
            best = ids
        k += n + 1
    pts = strips.points[best]
    vals = np.asarray(strips.point_data[field])[best]
    c = pts[:, chord_axis]
    x_c = (c - c.min()) / (c.max() - c.min())
    return Section(np.asarray(pts), x_c, vals)


@dataclass(frozen=True)
class ElementCurve:
    """One curve of a cut through a wing, with the element it belongs to.

    Attributes
    ----------
    element : str
        One of :data:`ELEMENTS`.
    points : numpy.ndarray
        ``(n, 3)`` points in order around the element: lower side towards the leading edge, upper side towards the
        trailing edge. A closed curve starts at the trailing edge and repeats its first point at the end; an open one
        starts at the gap.
    values : dict of str to numpy.ndarray
        The sampled fields at the points.
    upper : numpy.ndarray
        ``True`` at the points after the leading edge (the upper side).
    closed : bool
        Whether the curve is closed; it is open where a bracket was taken out.
    markers : tuple of str
        Markers on the curve, the longest first.
    by : str
        What decided the element: ``"name"`` or ``"position"``.
    """

    element: str
    points: np.ndarray
    values: dict[str, np.ndarray]
    upper: np.ndarray
    closed: bool
    markers: tuple[str, ...]
    by: str


def element_of_marker(name: str) -> str | None:
    """Element a marker name suggests.

    Parameters
    ----------
    name : str
        Marker name.

    Returns
    -------
    str or None
        One of :data:`ELEMENTS`; ``None`` if the name says nothing. A flap cove is part of the main wing, a slat
        cove part of the slat.
    """
    s = name.upper()
    if _OTHER.search(s):
        return "other"
    if _SLAT.search(s):
        return "main" if re.search(r"UNDER_?SLAT", s) else "slat"
    if _FLAP.search(s):
        return "main" if "COVE" in s else "flap"
    return "main" if _MAIN.search(s) else None


def _chains(lines: np.ndarray) -> list[list[int]]:
    """Node sequences of line segments ``(n, 2)``: open chains between ends and branch nodes, then closed loops."""
    neighbors: dict[int, list[int]] = {}
    for k, (a, b) in enumerate(lines.tolist()):
        neighbors.setdefault(a, []).append(k)
        neighbors.setdefault(b, []).append(k)
    used = np.zeros(len(lines), dtype=bool)
    out = []

    def walk(start: int, k: int) -> list[int]:
        chain, node = [start], start
        while True:
            used[k] = True
            node = int(lines[k, 0] + lines[k, 1] - node)
            chain.append(node)
            free = [j for j in neighbors[node] if not used[j]]
            if len(neighbors[node]) != 2 or not free:
                return chain
            k = free[0]

    for node, ks in neighbors.items():
        if len(ks) != 2:
            out += [walk(node, k) for k in ks if not used[k]]
    for k in range(len(lines)):
        if not used[k]:
            out.append(walk(int(lines[k, 0]), k))
    return out


def _from_trailing_edge(chain: np.ndarray, x: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """A chain turned to run from the trailing edge along the lower side first; the upper-side mask; whether it is closed."""
    closed = len(chain) > 3 and chain[0] == chain[-1]
    if closed:
        c = chain[:-1]
        c = np.roll(c, -int(np.argmax(x[c])))
        area = 0.5 * np.sum(x[c] * np.roll(z[c], -1) - np.roll(x[c], -1) * z[c])
        if area > 0.0:  # counterclockwise: the upper side came first
            c = np.roll(c[::-1], 1)
        chain = np.append(c, c[0])
        upper = np.arange(len(chain)) > int(np.argmin(x[chain[:-1]]))
        return chain, upper, True
    # open: closed by a straight line, the same rule gives the direction
    area = 0.5 * np.sum(x[chain] * np.roll(z[chain], -1) - np.roll(x[chain], -1) * z[chain])
    if area > 0.0:
        chain = chain[::-1]
    te, le = int(np.argmax(x[chain])), int(np.argmin(x[chain]))
    k = np.arange(len(chain))
    upper = (k > le) & (k <= te) if le < te else (k > le) | (k <= te)
    return chain, upper, False


def element_sections(surface: pv.PolyData, y: float, fields: Sequence[str] = ("cp",),
                     elements: Mapping[str, str] | None = None) -> list[ElementCurve]:
    """Cut a wing at a span station and return the ordered curve of every element.

    Parameters
    ----------
    surface : pyvista.PolyData
        Wall surface with ``marker`` cell data and ``marker_names`` field data, :math:`x` downstream, :math:`z` up.
    y : float
        Span station.
    fields : sequence of str, optional
        Point-data arrays to sample.
    elements : mapping of str to str, optional
        Element (:data:`ELEMENTS`) per marker name, for names that :func:`element_of_marker` does not get right.

    Returns
    -------
    list of ElementCurve
        In the order of :data:`ELEMENTS`, from the nose to the tail within an element. An element has several curves
        where brackets interrupt it or where there are several flaps.

    Raises
    ------
    ValueError
        If the station is outside the surface, or an element is unknown.
    """
    elements = dict(elements or {})
    if set(elements.values()) - set(ELEMENTS):
        raise ValueError(f"unknown elements {sorted(set(elements.values()) - set(ELEMENTS))}; choose from {list(ELEMENTS)}")
    lo, hi = surface.bounds[2:4]
    if not lo <= y <= hi:
        raise ValueError(f"y = {y:g} is outside the surface (y = {lo:g} to {hi:g})")
    cut = surface.slice(normal=(0.0, 1.0, 0.0), origin=(0.0, _clear_station(surface, y), 0.0))
    if cut.n_cells == 0 or len(cut.lines) != 3 * cut.n_cells:
        raise ValueError(f"the cut at y = {y:g} gives no curves")
    names = [str(n) for n in surface.field_data["marker_names"]]
    lines, marker = cut.lines.reshape(-1, 3)[:, 1:], np.asarray(cut.cell_data["marker"])
    # a plane through nodes gives segments without length, and edges in the plane twice
    _, first = np.unique(np.sort(lines, axis=1), axis=0, return_index=True)
    keep = first[lines[first, 0] != lines[first, 1]]
    lines, marker = lines[keep], marker[keep]
    pts = np.asarray(cut.points, dtype=np.float64)
    length = np.linalg.norm(pts[lines[:, 1]] - pts[lines[:, 0]], axis=1)
    votes = {i: elements.get(names[i], element_of_marker(names[i])) for i in np.unique(marker).tolist()}
    aside = np.array([votes[i] == "other" for i in marker.tolist()], dtype=bool)

    found = []  # (element or None, markers by length, chain)
    for part, fixed in ((~aside, None), (aside, "other")):
        ln, mk, size = lines[part], marker[part], length[part]
        for chain in _connected(ln):
            on = np.isin(ln[:, 0], chain)
            total = {i: float(size[on & (mk == i)].sum()) for i in np.unique(mk[on]).tolist()}
            order = sorted(total, key=lambda i: -total[i])
            tally: dict[str, float] = {}
            for i in order:
                if votes[i] is not None:
                    tally[votes[i]] = tally.get(votes[i], 0.0) + total[i]
            element = fixed or (max(tally, key=lambda e: tally[e]) if tally else None)
            found.append([element, tuple(names[i] for i in order), ln[on], "name" if element else "position"])
    _place_by_position(found, pts[:, 0])

    out = []
    for element, on_curve, ln, by in found:
        for chain in _chains(ln):
            ids, upper, closed = _from_trailing_edge(np.asarray(chain), pts[:, 0], pts[:, 2])
            out.append(ElementCurve(element, pts[ids], {f: np.asarray(cut.point_data[f])[ids] for f in fields}, upper,
                                    closed, on_curve, by))
    return sorted(out, key=lambda c: (ELEMENTS.index(c.element), c.points[:, 0].min()))


def _clear_station(surface: pv.PolyData, y: float) -> float:
    """The station, moved by at most 1e-4 of the span where the plane would touch an end of the wing or lie in a flat face."""
    lo, hi = surface.bounds[2:4]
    tol = 1e-5 * (hi - lo)
    step = tol if y < 0.5 * (lo + hi) else -tol  # towards the middle: a flat slat end stays in the cut
    at = min(max(y, lo + 0.1 * tol), hi - 0.1 * tol)
    for _ in range(10):
        near = np.abs(surface.points[:, 1] - at) < tol
        if near.sum() < 3 or surface.extract_points(near, adjacent_cells=False, include_cells=True).n_cells == 0:
            break
        at += step
    return at


def _connected(lines: np.ndarray) -> list[np.ndarray]:
    """Node numbers of the connected pieces of line segments."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if len(lines) == 0:
        return []
    nodes, local = np.unique(lines, return_inverse=True)
    local = local.reshape(-1, 2)
    n, label = connected_components(coo_matrix((np.ones(len(lines)), (local[:, 0], local[:, 1])), (len(nodes),) * 2), directed=False)
    return [nodes[label == k] for k in range(n)]


def _place_by_position(found: list[list], x: np.ndarray) -> None:
    """Fill in the element of the curves whose markers have no known name (in place)."""
    unknown = [f for f in found if f[0] is None]
    if not unknown:
        return
    span = {id(f): (x[f[2]].min(), x[f[2]].max()) for f in found}
    named = [f for f in found if f[0] == "main"]
    main = max(named or unknown, key=lambda f: span[id(f)][1] - span[id(f)][0])
    main[0] = "main"
    nose, tail = span[id(main)]
    for f in unknown:
        a, b = span[id(f)]
        if f[0] is None:
            f[0] = "slat" if a < nose and b < 0.5 * (nose + tail) else "flap" if a > 0.5 * (nose + tail) and b > tail else "other"
