"""Views of a surface from above and below as pictures of field values.

An orthographic projection along :math:`z` with a depth buffer, in NumPy. It needs neither a display nor OpenGL, and
gives numbers per pixel instead of colors, so that a report can show the value under the pointer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["PlanView", "plan_view", "triangles"]


@dataclass(frozen=True)
class PlanView:
    """What is seen of a surface along the :math:`z` axis.

    Attributes
    ----------
    extent : tuple of float
        ``(x0, x1, y0, y1)`` of the picture.
    triangle : numpy.ndarray
        Index of the visible triangle per pixel, ``(ny, nx)``, -1 where there is none. Row 0 is at ``y1``.
    weights : numpy.ndarray
        Weights of its three nodes, ``(ny, nx, 3)``.
    tris : numpy.ndarray
        Node numbers of the triangles.
    """

    extent: tuple[float, float, float, float]
    triangle: np.ndarray
    weights: np.ndarray
    tris: np.ndarray

    def sample(self, values: np.ndarray) -> np.ndarray:
        """Interpolate a nodal field to the pixels.

        Parameters
        ----------
        values : numpy.ndarray
            One value per node.

        Returns
        -------
        numpy.ndarray
            ``(ny, nx)``, NaN where nothing is seen.
        """
        out = np.full(self.triangle.shape, np.nan)
        seen = self.triangle >= 0
        out[seen] = np.sum(np.asarray(values, dtype=np.float64)[self.tris[self.triangle[seen]]] * self.weights[seen], axis=1)
        return out


def triangles(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Triangles of a VTK face array of triangles and quadrilaterals.

    Parameters
    ----------
    faces : numpy.ndarray
        ``[n, i0, ..., n, i0, ...]`` as in ``pyvista.PolyData.faces``.

    Returns
    -------
    tris : numpy.ndarray
        Node numbers ``(n, 3)``; a quadrilateral gives two.
    face : numpy.ndarray
        Face each triangle comes from.

    Raises
    ------
    ValueError
        If a face has more than four nodes.
    """
    faces = np.asarray(faces, dtype=np.int64)
    starts, k = [], 0
    sizes = []
    while k < len(faces):  # runs of equal size are handled at once
        n = faces[k]
        run = faces[k::n + 1]
        stop = np.nonzero(run != n)[0]
        m = int(stop[0]) if len(stop) else len(run)
        starts.append(k + (n + 1) * np.arange(m))
        sizes.append(np.full(m, n))
        k += int(m * (n + 1))
    if not starts:
        return np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.int64)
    start, size = np.concatenate(starts), np.concatenate(sizes)
    if not np.isin(size, (3, 4)).all():
        raise ValueError("only triangles and quadrilaterals are supported")
    q = np.nonzero(size == 4)[0]
    tris = np.concatenate([faces[start[:, None] + np.array([1, 2, 3])], faces[start[q][:, None] + np.array([1, 3, 4])]])
    return tris, np.concatenate([np.arange(len(start)), q])


def plan_view(points: np.ndarray, tris: np.ndarray, side: str = "upper", size: int = 1100, least: int = 48,
              chunk: int = 4_000_000) -> PlanView:
    """Project a surface along :math:`z` and find what is visible.

    Parameters
    ----------
    points : numpy.ndarray
        Nodes ``(n, 3)``.
    tris : numpy.ndarray
        Triangles ``(m, 3)``.
    side : {"upper", "lower"}, optional
        Look from above or from below. Both pictures have the same :math:`x` and :math:`y` axes.
    size : int, optional
        Pixels along the longer direction.
    least : int, optional
        Smallest number of pixels along the other one (narrow strips are stretched).
    chunk : int, optional
        Pixel tests at a time.

    Returns
    -------
    PlanView
        The visible triangle of every pixel and the interpolation weights.
    """
    if side not in ("upper", "lower"):
        raise ValueError("side must be 'upper' or 'lower'")
    used = points[np.unique(tris)]
    (x0, y0), (x1, y1) = used[:, :2].min(axis=0), used[:, :2].max(axis=0)
    dx, dy = max(x1 - x0, 1e-300), max(y1 - y0, 1e-300)
    longer = max(dx, dy)
    nx, ny = (max(int(round(size * d / longer)), min(least, size)) for d in (dx, dy))
    u = (points[:, 0] - x0) / dx * nx
    v = (y1 - points[:, 1]) / dy * ny
    depth = points[:, 2] if side == "upper" else -points[:, 2]

    U, V, Z = u[tris], v[tris], depth[tris]
    area = (U[:, 1] - U[:, 0]) * (V[:, 2] - V[:, 0]) - (U[:, 2] - U[:, 0]) * (V[:, 1] - V[:, 0])
    # pixel centers at half numbers
    i0, i1 = np.ceil(U.min(axis=1) - 0.5).astype(int).clip(0), np.floor(U.max(axis=1) - 0.5).astype(int).clip(max=nx - 1)
    j0, j1 = np.ceil(V.min(axis=1) - 0.5).astype(int).clip(0), np.floor(V.max(axis=1) - 0.5).astype(int).clip(max=ny - 1)
    w, h = i1 - i0 + 1, j1 - j0 + 1
    cand = np.nonzero((w > 0) & (h > 0) & (np.abs(area) > 1e-12))[0]
    count = w[cand] * h[cand]

    zbuf = np.full(nx * ny, -np.inf)
    tri = np.full(nx * ny, -1, dtype=np.int64)
    weights = np.zeros((nx * ny, 3))
    group = np.cumsum(count) // max(chunk, 1)
    for g in np.unique(group):
        t, n = cand[group == g], count[group == g]
        rep = np.repeat(np.arange(len(t)), n)
        k = np.arange(len(rep)) - np.repeat(np.cumsum(n) - n, n)
        t = t[rep]
        i, j = i0[t] + k % w[t], j0[t] + k // w[t]
        px, py = i + 0.5, j + 0.5
        b1 = ((px - U[t, 0]) * (V[t, 2] - V[t, 0]) - (U[t, 2] - U[t, 0]) * (py - V[t, 0])) / area[t]
        b2 = ((U[t, 1] - U[t, 0]) * (py - V[t, 0]) - (px - U[t, 0]) * (V[t, 1] - V[t, 0])) / area[t]
        b = np.stack([1.0 - b1 - b2, b1, b2], axis=1)
        inside = (b >= -1e-9).all(axis=1)
        t, b, pix = t[inside], b[inside], (j * nx + i)[inside]
        z = np.sum(b * Z[t], axis=1)
        order = np.lexsort((z, pix))
        top = order[np.append(pix[order][1:] != pix[order][:-1], True)] if len(order) else order  # the highest per pixel
        top = top[z[top] > zbuf[pix[top]]]
        zbuf[pix[top]], tri[pix[top]], weights[pix[top]] = z[top], t[top], b[top]
    return PlanView((float(x0), float(x1), float(y0), float(y1)), tri.reshape(ny, nx), weights.reshape(ny, nx, 3), tris)
