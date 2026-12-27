"""Transfer of motions from structural points to the wall, and of forces back.

Both are one linear map: the wall moves with :math:`\\mathbf u_a = H\\mathbf u_s`, and the forces at the structural points are
:math:`\\mathbf f_s = H^T\\mathbf f_a`. The virtual work is then the same on both sides for every motion and every force,

.. math:: \\mathbf f_s\\cdot\\mathbf u_s = \\mathbf f_a\\cdot H\\mathbf u_s = \\mathbf f_a\\cdot\\mathbf u_a .

``"plate"``
    For points on one plane, such as a plate model of a wing: the infinite-plate spline of :cite:t:`harder1972`. Each
    displacement component is a thin-plate spline :math:`r^2\\ln r` in the two coordinates of the plane plus a linear function. A wall
    node at the height :math:`h` over the plane also moves with the rotation of the plate, by :math:`-h\\nabla w`.
``"volume"``
    For points that are not on one plane: the spline :math:`r` in three dimensions plus a linear function.

Both reproduce translations and small rotations exactly, so that the total force and moment are conserved too.
"""

from __future__ import annotations

import numpy as np

__all__ = ["Transfer"]


def _solve_basis(points: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Coefficients ``(n + d + 1, n)`` of the interpolants of the unit vectors: the kernel with a linear polynomial."""
    n, d = points.shape
    P = np.concatenate([np.ones((n, 1)), points], axis=1)
    A = np.block([[kernel, P], [P.T, np.zeros((d + 1, d + 1))]])
    return np.linalg.solve(A, np.eye(n + d + 1, n))


class Transfer:
    """Linear map between structural points and wall nodes.

    Parameters
    ----------
    points : numpy.ndarray
        Structural points ``(n_s, 3)``.
    wall : numpy.ndarray
        Wall nodes ``(n_a, 3)``, in the same coordinates.
    method : str, optional
        ``"plate"`` or ``"volume"`` (module description).

    Raises
    ------
    ValueError
        If the points do not suit the method, or two of them coincide.

    Notes
    -----
    Splines extrapolate linearly far from the points. Points should therefore cover the wall.
    """

    def __init__(self, points: np.ndarray, wall: np.ndarray, method: str = "plate"):
        points, wall = np.asarray(points, dtype=np.float64), np.asarray(wall, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3:
            raise ValueError("a spline needs at least three structural points")
        center = points.mean(axis=0)
        size = np.linalg.norm(np.ptp(points, axis=0))
        _, sv, axes = np.linalg.svd(points - center, full_matrices=False)
        flat = sv[2] <= 1e-6 * sv[0]
        if sv[1] <= 1e-6 * sv[0]:
            raise ValueError("the structural points are on one line; describe beam motions by rigid motions or add points off the axis")
        x, y = (points - center) / size, (wall - center) / size
        self.method, self.n_points, self.n_wall = method, len(points), len(wall)
        if method == "plate":
            if not flat:
                raise ValueError("transfer 'plate' needs structural points on one plane; use 'volume'")
            axes = axes * np.sign(axes[np.arange(3), np.argmax(np.abs(axes), axis=1)])[:, None]
            a, b = x @ axes[:2].T, y @ axes[:2].T
            coef = self._basis(a, self._plate(a, a)[0])
            values, slopes = self._plate(b, a)
            self._N = values @ coef[:-3] + coef[-3] + b @ coef[-2:]
            # displacement of the wall by the rotation of the plate, u = -h grad(w), per unit w at every point
            h = (y @ axes[2])[:, None]
            grad = [slopes[c] @ coef[:-3] + coef[-2 + c] for c in range(2)]
            self._R = [-h * g for g in grad]
            self._axes = axes
        elif method == "volume":
            if flat:
                raise ValueError("transfer 'volume' needs structural points that are not on one plane; use 'plate'")
            coef = self._basis(x, self._distance(x, x))
            self._N = self._distance(y, x) @ coef[:-4] + coef[-4] + y @ coef[-3:]
            self._R = None
        else:
            raise ValueError(f"unknown transfer {method!r}; choose from ['plate', 'volume']")

    @staticmethod
    def _basis(points, kernel):
        try:
            return _solve_basis(points, kernel)
        except np.linalg.LinAlgError as exc:
            raise ValueError("two structural points coincide") from exc

    @staticmethod
    def _distance(a, b):
        return np.sqrt(sum((a[:, None, c] - b[None, :, c]) ** 2 for c in range(3)))

    @staticmethod
    def _plate(a, b):
        """The kernel ``r^2 ln r^2`` and its two derivatives with respect to ``a``."""
        d = [a[:, None, c] - b[None, :, c] for c in range(2)]
        r2 = d[0] ** 2 + d[1] ** 2
        log = np.log(np.where(r2 > 0.0, r2, 1.0))
        slope = 2.0 * (log + (r2 > 0.0))
        return r2 * log, (slope * d[0], slope * d[1])

    def displacement(self, u: np.ndarray) -> np.ndarray:
        """Motion of the wall, :math:`H\\mathbf u_s`.

        Parameters
        ----------
        u : numpy.ndarray
            Displacements of the structural points ``(n_s, 3)``.

        Returns
        -------
        numpy.ndarray
            ``(n_a, 3)``.
        """
        u = np.asarray(u, dtype=np.float64)
        out = self._N @ u
        if self._R is not None:
            w = u @ self._axes[2]
            for c in range(2):
                out += np.outer(self._R[c] @ w, self._axes[c])
        return out

    def forces(self, f: np.ndarray) -> np.ndarray:
        """Forces at the structural points, :math:`H^T\\mathbf f_a`.

        Parameters
        ----------
        f : numpy.ndarray
            Forces at the wall nodes ``(n_a, 3)``.

        Returns
        -------
        numpy.ndarray
            ``(n_s, 3)``.
        """
        f = np.asarray(f, dtype=np.float64)
        out = self._N.T @ f
        if self._R is not None:
            for c in range(2):
                out += np.outer(self._R[c].T @ (f @ self._axes[c]), self._axes[2])
        return out
