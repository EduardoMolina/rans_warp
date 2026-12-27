"""Thickness and volume of a body as linear functions of shape variables that move the wall along z.

With x and y of every wall point fixed:

* the thickness at a chord and span station is the distance along z between two points of the wall. They are found once on
  the undeformed wall and then move with the FFD;
* the volume is :math:`V=\\oint z\\,n_z\\,dS` (the divergence of :math:`(0,0,z)`). Side planes of constant y add nothing,
  so a wing that is open at a symmetry plane needs no cap, and with x and y fixed the integral is linear in the
  nodal z: :math:`V=\\sum_i w_i z_i`.

Both are therefore exact linear constraints: an optimizer that meets them once can keep them without iterations.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from rans_warp.mesh.elements import FaceType
from rans_warp.mesh.mesh import UnstructuredMesh

__all__ = ["thickness_points", "volume_weights"]


def _wall_faces(mesh: UnstructuredMesh, markers: Sequence[str]) -> dict[FaceType, np.ndarray]:
    ids = [mesh.marker_index(m) for m in markers]
    return {ft: f[np.isin(mesh.face_markers[ft], ids)] for ft, f in mesh.faces.items() if len(f)}


def volume_weights(mesh: UnstructuredMesh, markers: Sequence[str]) -> np.ndarray:
    """Weights :math:`w_i` of the volume :math:`V=\\sum_i w_i z_i` enclosed by walls.

    Parameters
    ----------
    mesh : UnstructuredMesh
        The mesh, with boundary faces oriented out of the fluid.
    markers : sequence of str
        Markers of the body. They must close it up to planes parallel to z.

    Returns
    -------
    numpy.ndarray
        One weight per mesh node, zero off the body.
    """
    w = np.zeros(mesh.n_nodes)
    g = 1.0 / np.sqrt(3.0)
    for ft, f in _wall_faces(mesh, markers).items():
        if len(f) == 0:
            continue
        X = mesh.coords[f][:, :, :2]
        if ft == FaceType.TRI:
            a, b = X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]
            area = 0.5 * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
            np.subtract.at(w, f, np.repeat(area[:, None] / 3.0, 3, axis=1))
            continue
        s0, t0 = np.array([-1.0, 1.0, 1.0, -1.0]), np.array([-1.0, -1.0, 1.0, 1.0])
        for s in (-g, g):
            for t in (-g, g):
                N = 0.25 * (1.0 + s * s0) * (1.0 + t * t0)
                a = np.einsum("a,mai->mi", 0.25 * s0 * (1.0 + t * t0), X)
                b = np.einsum("a,mai->mi", 0.25 * t0 * (1.0 + s * s0), X)
                np.subtract.at(w, f, (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])[:, None] * N)
    return w


def thickness_points(mesh: UnstructuredMesh, markers: Sequence[str], chord: Sequence[float], span: Sequence[float]
                     ) -> tuple[np.ndarray, np.ndarray]:
    """Pairs of wall points above each other.

    Parameters
    ----------
    mesh : UnstructuredMesh
        The mesh.
    markers : sequence of str
        Markers of the body.
    chord : sequence of float
        Stations between the leading edge (0) and the trailing edge (1) of the local section, exclusive.
    span : sequence of float
        Stations between the smallest (0) and the largest (1) y of the body, exclusive.

    Returns
    -------
    upper, lower : numpy.ndarray
        ``(len(span) * len(chord), 3)`` points, the chord stations of the first span station first.

    Raises
    ------
    ValueError
        If a station is not between 0 and 1 or has no thickness.
    """
    chord, span = np.asarray(chord, dtype=float), np.asarray(span, dtype=float)
    if np.any((chord <= 0.0) | (chord >= 1.0)) or np.any((span <= 0.0) | (span >= 1.0)):
        raise ValueError("thickness stations must lie between 0 and 1, ends excluded")
    tri = []
    for f in _wall_faces(mesh, markers).values():
        tri += [f[:, [0, 1, 2]]] + ([f[:, [0, 2, 3]]] if f.shape[1] == 4 else [])
    X = mesh.coords[np.concatenate(tri)]
    lo, hi = X[:, :, 1].min(), X[:, :, 1].max()
    upper, lower = [], []
    for eta in span:
        y = lo + eta * (hi - lo)
        d = X[:, :, 1] - y
        d = np.where(d == 0.0, 1e-300, d)  # a node on the plane counts as one side of it
        cut = np.nonzero((d.min(axis=1) < 0.0) & (d.max(axis=1) > 0.0))[0]
        ends = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            da, db = d[cut, a], d[cut, b]
            hit = da * db < 0.0
            t = np.where(hit, da / np.where(hit, da - db, 1.0), np.nan)
            ends.append(X[cut, a] + t[:, None] * (X[cut, b] - X[cut, a]))
        e = np.stack(ends, axis=1)  # two of the three edges are cut
        order = np.argsort(np.isnan(e[:, :, 0]), axis=1, kind="stable")[:, :2]
        p, q = (e[np.arange(len(e)), order[:, i]] for i in range(2))
        x0, x1 = min(p[:, 0].min(), q[:, 0].min()), max(p[:, 0].max(), q[:, 0].max())
        for xi in chord:
            x = x0 + xi * (x1 - x0)
            on = np.nonzero((np.minimum(p[:, 0], q[:, 0]) <= x) & (np.maximum(p[:, 0], q[:, 0]) >= x) & (p[:, 0] != q[:, 0]))[0]
            t = (x - p[on, 0]) / (q[on, 0] - p[on, 0])
            z = p[on, 2] + t * (q[on, 2] - p[on, 2])
            if len(z) < 2 or not z.max() > z.min():
                raise ValueError(f"the body has no thickness at chord station {xi:g}, span station {eta:g}")
            upper.append((x, y, z.max()))
            lower.append((x, y, z.min()))
    return np.array(upper), np.array(lower)
