"""Sections ``[aeroelastic]`` and ``[flutter]`` of a case file.

``rans-warp gaf CASE.toml`` computes generalized aerodynamic forces about the converged state of the case
(:mod:`rans_warp.aeroelastic.gaf`), and ``rans-warp flutter CASE.toml`` uses them (:mod:`rans_warp.aeroelastic.flutter`)::

    [aeroelastic]
    structure = "wing.json"              # rans_warp.aeroelastic.structure
    grid_unit = 0.0254                   # length units of the structure per grid unit
    origin = [0.0, 0.0, 0.0]             # grid coordinates of the origin of the structure
    transfer = "plate"                   # or "volume", for points that are not on one plane
    reduced_frequencies = [0.0, 0.05, 0.1, 0.2]   # k = omega c / (2 V), c = [reference] length

    [flutter]
    density = 0.0995                     # or velocity = ...: held fixed while the dynamic pressure grows
    dynamic_pressures = [100.0, 8000.0]  # range of the sweep, in the units of the structure
    points = 80

The linear solver takes its options from ``[lfd]``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

__all__ = ["AeroelasticConfig", "FlutterConfig"]


@dataclass(frozen=True)
class AeroelasticConfig:
    """Structure and generalized forces (``[aeroelastic]``).

    Attributes
    ----------
    structure : pathlib.Path
        Structure file (:mod:`rans_warp.aeroelastic.structure`).
    grid_unit : float
        Length units of the structure per grid unit.
    origin : tuple of float
        Grid coordinates of the origin of the structure. The axes are parallel.
    transfer : str
        ``"plate"`` or ``"volume"`` (:mod:`rans_warp.aeroelastic.transfer`). Not used for rigid motions.
    reduced_frequencies : tuple of float
        :math:`k=\\omega c/(2V)` of the generalized forces, ascending. They should enclose the flutter frequency.
    """

    structure: Path
    grid_unit: float = 1.0
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    transfer: str = "plate"
    reduced_frequencies: tuple[float, ...] = (0.0, 0.05, 0.1, 0.2, 0.3)

    def __post_init__(self):
        if not 0.0 < self.grid_unit < float("inf"):
            raise ValueError("grid_unit must be positive")
        if len(self.origin) != 3:
            raise ValueError("origin needs three coordinates")
        object.__setattr__(self, "origin", tuple(float(v) for v in self.origin))
        if self.transfer not in ("plate", "volume"):
            raise ValueError(f"transfer must be 'plate' or 'volume', got {self.transfer!r}")
        k = self.reduced_frequencies
        if isinstance(k, (str, bytes)) or len(k) < 2 or any(isinstance(v, (bool, str)) or not 0.0 <= v < float("inf") for v in k) \
                or any(b <= a for a, b in zip(k, k[1:])):
            raise ValueError("reduced_frequencies must be two or more non-negative numbers in ascending order")
        object.__setattr__(self, "reduced_frequencies", tuple(float(v) for v in k))


@dataclass(frozen=True)
class FlutterConfig:
    """Sweep of the dynamic pressure (``[flutter]``), in the units of the structure.

    Attributes
    ----------
    dynamic_pressures : tuple of float
        Lowest and highest value.
    density, velocity : float or None
        Exactly one of them, held fixed along the sweep.
    points : int
        Number of equidistant values in the output.
    """

    dynamic_pressures: tuple[float, float]
    density: float | None = None
    velocity: float | None = None
    points: int = 50

    def __post_init__(self):
        q = tuple(float(v) for v in self.dynamic_pressures)
        if len(q) != 2 or not 0.0 < q[0] < q[1] < float("inf"):
            raise ValueError("dynamic_pressures must be the positive lowest and highest value of the sweep")
        object.__setattr__(self, "dynamic_pressures", q)
        if (self.density is None) == (self.velocity is None):
            raise ValueError("give either density or velocity")
        if not 0.0 < (self.density or self.velocity or 0.0) < float("inf"):
            raise ValueError("density or velocity must be positive")
        if self.points < 2:
            raise ValueError("points must be at least 2")
