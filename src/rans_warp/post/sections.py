"""Sectional cuts of surface solutions (e.g. :math:`C_p` at span stations).

Works on the surfaces written by :func:`rans_warp.io.pyvista_io.write_boundary`
(``<name>_walls.vtp`` of :func:`rans_warp.solver.driver.run_case`), which carry
``marker`` cell data and ``marker_names`` field data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyvista as pv

__all__ = ["Section", "select_markers", "surface_section"]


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
