"""Free-form deformation (FFD) of the walls: design variables and their linear map to the wall nodes.

A box around the wing holds a lattice of control points :math:`\\mathbf P_{ijk}`, and every wall node moves with

.. math::

   \\delta\\mathbf x = \\sum_{ijk} B_i(\\xi)\\,B_j(\\eta)\\,B_k(\\zeta)\\;\\delta\\mathbf P_{ijk},

the Bernstein polynomials of its box coordinates :cite:p:`sederberg1986`. The box coordinates belong to the
undeformed wall, so the map is linear.

The box is a frustum: chord along x, span along y, thickness along z, with straight edges between a root and a tip
section. Control points move along z only. The planform and the box coordinates in x and y are thus fixed, and thickness and
volume are linear in the variables as well (:mod:`rans_warp.design.geometry`).

Two kinds of variables move the control points:

* ``shape``: one control point, in local chords. The first and last chordwise stations are held, because
  moving them rotates the section, which the angle of attack and the twist already do;
* ``twist``: one span station, in degrees, nose up about the quarter chord of the box. It is a shear in z, i.e.
  the rotation without the shortening of the chord by :math:`1-\\cos\\theta` (0.4 % at 5 degrees).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import comb

import numpy as np

__all__ = ["BoxSection", "FFDBox", "ShapeVariables", "bernstein"]


def bernstein(n: int, t: np.ndarray) -> np.ndarray:
    """The ``n`` Bernstein polynomials of degree ``n - 1``.

    Parameters
    ----------
    n : int
        Number of control points (1: a constant).
    t : numpy.ndarray
        ``(m,)`` coordinates; values a little outside [0, 1] are allowed.

    Returns
    -------
    numpy.ndarray
        ``(m, n)``; every row sums to one.
    """
    t = np.asarray(t, dtype=np.float64)
    return np.stack([comb(n - 1, i) * t**i * (1.0 - t) ** (n - 1 - i) for i in range(n)], axis=1)


@dataclass(frozen=True)
class BoxSection:
    """Root or tip section of an FFD box.

    Attributes
    ----------
    y : float
        Span position.
    x, z : tuple of float
        Lower and upper limit along the chord and the thickness.
    """

    y: float
    x: tuple[float, float]
    z: tuple[float, float]

    def __post_init__(self):
        for name in ("x", "z"):
            v = tuple(float(a) for a in getattr(self, name))
            if len(v) != 2 or not v[0] < v[1]:
                raise ValueError(f"{name} of a box section must be two increasing numbers")
            object.__setattr__(self, name, v)


def _envelope(eta: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Values at eta = 0 and 1 of the lowest straight line above all points."""
    from scipy.optimize import linprog  # noqa: PLC0415

    A = np.stack([1.0 - eta, eta], axis=1)
    shift, size = v.min(), max(np.ptp(v), 1e-300)
    r = linprog(A.sum(axis=0) / len(eta), A_ub=-A, b_ub=-(v - shift) / size, bounds=(None, None), method="highs")
    if r.status != 0:
        raise ValueError(f"no FFD box found around the wall: {r.message}")
    # the solver meets the constraints to its tolerance only
    a = r.x + max(np.max((v - shift) / size - A @ r.x), 0.0)
    return shift + size * a


class FFDBox:
    """A lattice of control points between a root and a tip section.

    Parameters
    ----------
    root, tip : BoxSection
        End sections, ``root.y < tip.y``.
    shape : tuple of int
        Control points along x, y and z. One span station gives a two-dimensional deformation.

    Attributes
    ----------
    points : numpy.ndarray
        Undeformed control points, ``(nx, ny, nz, 3)``.
    chords : numpy.ndarray
        Chord of the box at every span station.
    """

    def __init__(self, root: BoxSection, tip: BoxSection, shape: Sequence[int]):
        shape = tuple(int(n) for n in shape)
        if len(shape) != 3 or shape[0] < 2 or shape[1] < 1 or shape[2] < 2:
            raise ValueError("points needs three numbers: at least 2 along the chord, 1 along the span, 2 across the thickness")
        if not root.y < tip.y:
            raise ValueError("the root section must have the smaller y")
        self.root, self.tip, self.shape = root, tip, shape
        nx, ny, nz = shape
        eta = np.linspace(0.0, 1.0, ny) if ny > 1 else np.array([0.5])
        x0, x1, z0, z1 = self._limits(eta)
        self.chords = x1 - x0
        xi, zeta = np.linspace(0.0, 1.0, nx), np.linspace(0.0, 1.0, nz)
        self.points = np.empty((nx, ny, nz, 3))
        self.points[..., 0] = (x0 + xi[:, None] * (x1 - x0))[:, :, None]
        self.points[..., 1] = (root.y + eta * (tip.y - root.y))[None, :, None]
        self.points[..., 2] = (z0[:, None] + (z1 - z0)[:, None] * zeta)[None]

    @classmethod
    def around(cls, x: np.ndarray, shape: Sequence[int], margin: float = 0.1) -> FFDBox:
        """The box around a set of nodes: tight along the chord and the span.

        Parameters
        ----------
        x : numpy.ndarray
            ``(m, 3)`` wall nodes.
        shape : tuple of int
            Control points along x, y and z.
        margin : float, optional
            Extra height above and below, relative to the thickness.

        Returns
        -------
        FFDBox
            Its edges are straight between root and tip; with a cranked planform the box is wider than the wing.
        """
        lo, hi = x.min(axis=0), x.max(axis=0)
        if not hi[1] > lo[1]:
            raise ValueError("the wall has no extent along y")
        eta = (x[:, 1] - lo[1]) / (hi[1] - lo[1])
        x1, x0 = _envelope(eta, x[:, 0]), -_envelope(eta, -x[:, 0])
        z1, z0 = _envelope(eta, x[:, 2]), -_envelope(eta, -x[:, 2])
        pad = margin * max(np.max(z1 - z0), 1e-300)
        ends = [BoxSection(y, (x0[j], x1[j]), (z0[j] - pad, z1[j] + pad)) for j, y in enumerate((lo[1], hi[1]))]
        return cls(*ends, shape)

    def _limits(self, eta: np.ndarray):
        def line(a, b):
            return a + eta * (b - a)

        r, t = self.root, self.tip
        return line(r.x[0], t.x[0]), line(r.x[1], t.x[1]), line(r.z[0], t.z[0]), line(r.z[1], t.z[1])

    def coordinates(self, x: np.ndarray) -> np.ndarray:
        """Box coordinates :math:`(\\xi, \\eta, \\zeta)` of points, in [0, 1] inside the box.

        Parameters
        ----------
        x : numpy.ndarray
            ``(m, 3)`` points.

        Returns
        -------
        numpy.ndarray
            ``(m, 3)``.
        """
        eta = (x[:, 1] - self.root.y) / (self.tip.y - self.root.y)
        x0, x1, z0, z1 = self._limits(eta)
        return np.stack([(x[:, 0] - x0) / (x1 - x0), eta, (x[:, 2] - z0) / (z1 - z0)], axis=1)

    def weights(self, x: np.ndarray, tolerance: float = 1e-6) -> np.ndarray:
        """Weights of the control points at given points.

        Parameters
        ----------
        x : numpy.ndarray
            ``(m, 3)`` points of the undeformed wall.
        tolerance : float, optional
            Distance outside the box that is accepted, in box coordinates.

        Returns
        -------
        numpy.ndarray
            ``(m, nx ny nz)``, control points in the order of ``points.reshape(-1, 3)``.

        Raises
        ------
        ValueError
            If points lie outside the box.
        """
        c = self.coordinates(x)
        out = np.any((c < -tolerance) | (c > 1.0 + tolerance), axis=1)
        if np.any(out):
            raise ValueError(f"{int(out.sum())} of {len(x)} wall nodes are outside the FFD box, e.g. {x[np.argmax(out)].tolist()}")
        a, b, d = (bernstein(n, t) for n, t in zip(self.shape, c.T))
        return np.einsum("mi,mj,mk->mijk", a, b, d).reshape(len(x), -1)


class ShapeVariables:
    """Shape design variables of an FFD box.

    Parameters
    ----------
    box : FFDBox
        The box.
    shape : bool, optional
        Displacements of single control points.
    twist : bool, optional
        Twist of the span stations except the first one.

    Attributes
    ----------
    names : list of str
        ``shape_i_j_k`` (chord, span, thickness station) and ``twist_j``.
    kinds : list of str
        ``"shape"`` or ``"twist"`` per variable.
    matrix : numpy.ndarray
        ``(nx ny nz, len(names))``: displacement of the control points along z per unit of a variable.
    """

    def __init__(self, box: FFDBox, shape: bool = True, twist: bool = False):
        nx, ny, nz = box.shape
        if shape and nx < 3:
            raise ValueError("shape variables need at least 3 control points along the chord")
        if twist and ny < 2:
            raise ValueError("twist needs at least 2 control points along the span")
        self.box = box
        self.names, self.kinds, columns = [], [], []
        if shape:
            for i in range(1, nx - 1):
                for j in range(ny):
                    for k in range(nz):
                        c = np.zeros((nx, ny, nz))
                        c[i, j, k] = box.chords[j]
                        self.names.append(f"shape_{i}_{j}_{k}")
                        self.kinds.append("shape")
                        columns.append(c.ravel())
        if twist:
            for j in range(1, ny):
                c = np.zeros((nx, ny, nz))
                x = box.points[:, j, :, 0]
                c[:, j, :] = -np.radians(1.0) * (x - (x[0] + 0.25 * box.chords[j]))
                self.names.append(f"twist_{j}")
                self.kinds.append("twist")
                columns.append(c.ravel())
        if not columns:
            raise ValueError("no shape variables selected")
        self.matrix = np.stack(columns, axis=1)

    def displacement_matrix(self, x: np.ndarray, tolerance: float = 1e-6) -> np.ndarray:
        """Displacement along z of points of the undeformed wall per unit of every variable.

        Parameters
        ----------
        x : numpy.ndarray
            ``(m, 3)`` points.
        tolerance : float, optional
            See :meth:`FFDBox.weights`.

        Returns
        -------
        numpy.ndarray
            ``(m, len(names))``.
        """
        return self.box.weights(x, tolerance) @ self.matrix

    def control_points(self, values: np.ndarray) -> np.ndarray:
        """Displaced control points.

        Parameters
        ----------
        values : numpy.ndarray
            Values of the variables.

        Returns
        -------
        numpy.ndarray
            ``(nx, ny, nz, 3)``.
        """
        p = self.box.points.copy()
        p[..., 2] += (self.matrix @ np.asarray(values)).reshape(self.box.shape)
        return p
