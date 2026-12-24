"""Structural models in modal form, and their file format.

A structure is a set of :math:`n` motions :math:`\\boldsymbol\\varphi_i` with generalized coordinates :math:`\\xi_i`, so that its
displacement is :math:`\\sum_i\\boldsymbol\\varphi_i\\xi_i`, and the matrices of

.. math:: M\\ddot\\xi + C\\dot\\xi + K\\xi = \\mathbf f .

The motions are natural modes from a finite-element code or a ground vibration test, given at structural points, or rigid motions,
such as the plunge and pitch of a wing section on springs. The matrices need not be diagonal.

The file is JSON, in any consistent set of units (the pound-inch-second set included)::

    {
      "description": "free text",
      "points": [[x, y, z], ...],
      "modes": [
        {"name": "bending", "shape": [w1, w2, ...], "mass": 1.0, "frequency": 9.6, "damping": 0.0},
        {"name": "torsion", "shape": [[u1, v1, w1], ...], "mass": 1.0, "frequency": 38.1},
        {"name": "pitch", "rotation": [0, 1, 0], "center": [0.25, 0, 0], "mass": 2.0, "frequency": 5.2}
      ]
    }

* ``shape``: displacements at the points, three components or only that along :math:`z`.
* ``translation``, ``rotation`` and ``center`` (all optional, together instead of ``shape``): a rigid motion
  :math:`\\mathbf t+\\boldsymbol\\omega\\times(\\mathbf x-\\mathbf x_0)`, exact at every wall node.
* ``mass`` (default 1), ``frequency`` in cycles per unit time, and ``damping`` as a fraction of the critical one.
* ``mass_matrix``, ``stiffness_matrix`` and ``damping_matrix`` at the top level replace the diagonal ones.

The structure must belong to the walls of the mesh: for a half model with a symmetry plane it is that half, and for a
quasi-2-D mesh the part of the section within the width of the mesh.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = ["RigidMotion", "StructuralModel", "load_structure", "parse_structure"]


@dataclass(frozen=True)
class RigidMotion:
    """The displacement field :math:`\\mathbf t+\\boldsymbol\\omega\\times(\\mathbf x-\\mathbf x_0)`.

    Attributes
    ----------
    translation, rotation, center : tuple of float
        :math:`\\mathbf t`, :math:`\\boldsymbol\\omega` and :math:`\\mathbf x_0`.
    """

    translation: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0)
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __call__(self, points: np.ndarray) -> np.ndarray:
        """Displacement at points ``(n, 3)``."""
        return np.asarray(self.translation) + np.cross(np.asarray(self.rotation), np.asarray(points) - np.asarray(self.center))


@dataclass(frozen=True)
class StructuralModel:
    """A structure in generalized coordinates.

    Attributes
    ----------
    names : tuple of str
        Names of the motions.
    shapes : tuple of RigidMotion or numpy.ndarray
        Per motion, a rigid motion or the displacements ``(n_points, 3)``.
    mass, damping, stiffness : numpy.ndarray
        Matrices ``(n, n)``.
    points : numpy.ndarray
        Structural points ``(n_points, 3)``; empty if all motions are rigid.
    description : str
        Free text.
    """

    names: tuple[str, ...]
    shapes: tuple[RigidMotion | np.ndarray, ...]
    mass: np.ndarray
    damping: np.ndarray
    stiffness: np.ndarray
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    description: str = ""

    def __post_init__(self):
        n = len(self.names)
        if n == 0 or len(set(self.names)) != n or len(self.shapes) != n:
            raise ValueError("a structure needs at least one mode, and different names")
        for key in ("mass", "damping", "stiffness"):
            A = np.array(getattr(self, key), dtype=np.float64)
            if A.shape != (n, n) or not np.all(np.isfinite(A)):
                raise ValueError(f"the {key} matrix must have {n} rows and columns of finite numbers")
            if key != "damping" and not np.allclose(A, A.T, rtol=1e-6, atol=1e-10 * np.abs(A).max()):
                raise ValueError(f"the {key} matrix must be symmetric")
            object.__setattr__(self, key, A)
        if np.linalg.eigvalsh(self.mass)[0] <= 0.0:
            raise ValueError("the mass matrix must be positive definite")
        if np.linalg.eigvalsh(self.stiffness)[0] < -1e-10 * np.abs(self.stiffness).max():
            raise ValueError("the stiffness matrix must not have negative eigenvalues")

    @property
    def n_modes(self) -> int:
        """Number of motions."""
        return len(self.names)

    def natural_frequencies(self) -> np.ndarray:
        """Undamped angular frequencies in vacuum, ascending."""
        L = np.linalg.cholesky(self.mass)
        A = np.linalg.solve(L, np.linalg.solve(L, self.stiffness).T)
        return np.sqrt(np.maximum(np.linalg.eigvalsh(0.5 * (A + A.T)), 0.0))


def parse_structure(data: Mapping) -> StructuralModel:
    """Build a structure from the contents of its file.

    Parameters
    ----------
    data : mapping
        The parsed JSON document (format in the module description).

    Returns
    -------
    StructuralModel
        The structure.

    Raises
    ------
    ValueError
        For unknown keys and missing or inconsistent values.
    """
    allowed = {"description", "points", "modes", "mass_matrix", "stiffness_matrix", "damping_matrix"}
    if set(data) - allowed:
        raise ValueError(f"unknown key(s) {sorted(set(data) - allowed)}; allowed: {sorted(allowed)}")
    points = np.array(data.get("points", []), dtype=np.float64).reshape(-1, 3)
    modes = data.get("modes", [])
    names, shapes = [], []
    mass, omega, zeta = np.ones(len(modes)), np.full(len(modes), np.nan), np.zeros(len(modes))
    allowed = {"name", "shape", "translation", "rotation", "center", "mass", "frequency", "damping"}
    for i, m in enumerate(modes):
        if set(m) - allowed:
            raise ValueError(f"unknown key(s) {sorted(set(m) - allowed)} of mode {i + 1}; allowed: {sorted(allowed)}")
        names.append(str(m.get("name", f"mode{i + 1}")))
        rigid = {k: tuple(float(v) for v in m[k]) for k in ("translation", "rotation", "center") if k in m}
        if ("shape" in m) == bool(rigid):
            raise ValueError(f"mode {names[-1]!r} needs either a shape or a rigid motion")
        if rigid:
            if any(len(v) != 3 for v in rigid.values()):
                raise ValueError(f"the rigid motion of mode {names[-1]!r} needs vectors of three components")
            shapes.append(RigidMotion(**rigid))
        else:
            s = np.array(m["shape"], dtype=np.float64)
            if s.shape == (len(points),):
                s = np.stack([0.0 * s, 0.0 * s, s], axis=1)
            if s.shape != (len(points), 3) or not len(points):
                raise ValueError(f"the shape of mode {names[-1]!r} does not match the {len(points)} points")
            shapes.append(s)
        mass[i], zeta[i] = float(m.get("mass", 1.0)), float(m.get("damping", 0.0))
        if "frequency" in m:
            omega[i] = 2.0 * np.pi * float(m["frequency"])
    if "stiffness_matrix" not in data and np.any(np.isnan(omega)):
        raise ValueError("every mode needs a frequency, or the file a stiffness_matrix")
    if "damping_matrix" not in data and np.any(zeta != 0.0) and np.any(np.isnan(omega)):
        raise ValueError("damping needs the frequencies of the modes")
    M = data.get("mass_matrix", np.diag(mass))
    K = data.get("stiffness_matrix", np.diag(mass * omega**2))
    C = data.get("damping_matrix", np.diag(np.where(zeta != 0.0, 2.0 * zeta * mass * np.nan_to_num(omega), 0.0)))
    return StructuralModel(tuple(names), tuple(shapes), M, C, K, points, str(data.get("description", "")))


def load_structure(path: str | Path) -> StructuralModel:
    """Read a structure file.

    Parameters
    ----------
    path : str or pathlib.Path
        JSON file.

    Returns
    -------
    StructuralModel
        The structure.

    Raises
    ------
    ValueError
        If the file is not a valid structure.
    """
    try:
        return parse_structure(json.loads(Path(path).read_text()))
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
