"""``[design]`` section of a case file: shape design with ``rans-warp design`` (:mod:`rans_warp.design`).

Example (transonic airfoil, drag at constant lift)::

    [design]
    objective = "CD"                     # coefficient to minimize
    alpha = [0.0, 5.0]                   # limits in degrees; without it the angle of attack is fixed
    max_iterations = 30

    [design.ffd]
    points = [10, 1, 2]                  # control points along x, y, z (1 along the span: 2-D)
    shape_limit = 0.03                   # largest displacement of a control point, in local chords
    twist_limit = 0.0                    # degrees; above zero: twist of the span stations but the first

    [design.constraints]
    CL = "baseline"                      # equality with the start, or a number
    CM = { min = -0.10 }                 # min and max: a number or "baseline"
    volume = { min = 1.0 }               # relative to the start
    thickness = { min = 0.9, chord = [0.1, 0.35, 0.8] }   # relative, per station
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from rans_warp.post.forces import COEFFICIENTS

__all__ = ["BASELINE", "ConstraintLimits", "DesignConfig", "FFDConfig", "GEOMETRIC", "OPTIMIZERS"]

#: Constraint value that stands for the value at the start.
BASELINE = "baseline"
#: Geometric constraints, relative to the start.
GEOMETRIC = ("volume", "thickness")
#: Optimizers.
OPTIMIZERS = ("sqp", "ipopt")


def _stations(name: str, values) -> tuple[float, ...]:
    out = tuple(float(v) for v in values)
    if not out or not all(0.0 < v < 1.0 for v in out):
        raise ValueError(f"{name} stations must lie between 0 and 1, ends excluded")
    return out


@dataclass(frozen=True)
class FFDConfig:
    """Free-form deformation box and its variables (``[design.ffd]``).

    Attributes
    ----------
    points : tuple of int
        Control points along the chord (x), the span (y) and the thickness (z).
    shape_limit : float
        Largest displacement of a control point in local chords (0: no shape variables).
    twist_limit : float
        Largest twist of a span station in degrees (0: no twist variables).
    margin : float
        Height of the automatic box above and below the wall, relative to the thickness.
    root, tip : dict or None
        End sections ``{y = , x = [lo, hi], z = [lo, hi]}`` of the box, both or none (default: a box around the walls).
    """

    points: tuple[int, int, int] = (8, 1, 2)
    shape_limit: float = 0.03
    twist_limit: float = 0.0
    margin: float = 0.1
    root: Mapping | None = None
    tip: Mapping | None = None

    def __post_init__(self):
        p = self.points
        if isinstance(p, str) or len(p) != 3 or not all(isinstance(n, int) and not isinstance(n, bool) for n in p):
            raise ValueError("points must be three integers")
        if p[0] < 3 or p[1] < 1 or p[2] < 2:
            raise ValueError("points must be at least [3, 1, 2]")
        object.__setattr__(self, "points", tuple(p))
        if self.shape_limit < 0.0 or self.twist_limit < 0.0 or self.margin < 0.0:
            raise ValueError("shape_limit, twist_limit and margin must not be negative")
        if self.shape_limit == 0.0 and self.twist_limit == 0.0:
            raise ValueError("shape_limit or twist_limit must be positive")
        if self.twist_limit > 0.0 and p[1] < 2:
            raise ValueError("twist needs at least 2 control points along the span")
        if (self.root is None) != (self.tip is None):
            raise ValueError("give both root and tip, or none")
        for name in ("root", "tip"):
            v = getattr(self, name)
            if v is not None and set(v) != {"y", "x", "z"}:
                raise ValueError(f"{name} needs exactly the keys y, x and z")


@dataclass(frozen=True)
class ConstraintLimits:
    """Limits of one constraint.

    Attributes
    ----------
    min, max : float, str or None
        A number, :data:`BASELINE` or no limit; both equal for an equality.
    chord, span : tuple of float or None
        Stations of ``thickness``.
    """

    min: float | str | None = None
    max: float | str | None = None
    chord: tuple[float, ...] | None = None
    span: tuple[float, ...] | None = None

    def __post_init__(self):
        for name in ("min", "max"):
            v = getattr(self, name)
            if v is not None and v != BASELINE and (isinstance(v, (str, bool)) or not isinstance(v, (int, float))):
                raise ValueError(f"{name} must be a number or {BASELINE!r}")
        if self.min is None and self.max is None:
            raise ValueError("a constraint needs min, max or both")
        numbers = [v for v in (self.min, self.max) if v is not None and v != BASELINE]
        if len(numbers) == 2 and numbers[0] > numbers[1]:
            raise ValueError("min is larger than max")
        for name in ("chord", "span"):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, _stations(name, getattr(self, name)))

    def limits(self, baseline: float) -> tuple[float, float]:
        """Numerical limits.

        Parameters
        ----------
        baseline : float
            Value of the constrained quantity at the start.

        Returns
        -------
        tuple of float
            Lower and upper limit, infinite where there is none.
        """
        def number(v, none):
            return none if v is None else float(baseline) if v == BASELINE else float(v)

        return number(self.min, -float("inf")), number(self.max, float("inf"))


@dataclass(frozen=True)
class DesignConfig:
    """Shape design (``[design]``, used by ``rans-warp design``).

    Attributes
    ----------
    objective : str
        Force coefficient to minimize (:data:`rans_warp.post.forces.COEFFICIENTS`).
    alpha : tuple of float or None
        Limits of the angle of attack in degrees; ``None``: fixed.
    markers : tuple of str or None
        Walls that change their shape (default: those of the forces). Other walls stay in place.
    optimizer : str
        ``"sqp"`` (:mod:`rans_warp.design.sqp`) or ``"ipopt"`` (needs the package ``cyipopt``).
    max_iterations : int
        Trial designs of ``sqp``, iterations of ``ipopt``.
    trust_radius : float
        ``sqp``: largest change of a variable in one step, relative to its limit. A transonic flow needs small steps:
        a shock that jumps costs many Newton steps.
    optimality_tol, objective_tol, constraint_tol : float
        Tolerances of the optimizer for the scaled problem (:class:`rans_warp.design.sqp.SQPSettings`); the objective is
        relative to its value at the start.
    flow_tol : float
        Residual of the flow at every design, relative to the first residual of the starting run.
    restart_cfl : float
        First CFL number if a design needs pseudo-time stepping again.
    ffd : FFDConfig
        Deformation box and variables.
    constraints : dict of str to ConstraintLimits
        Limits of force coefficients, ``volume`` and ``thickness``. A single number or ``"baseline"`` is an equality.
    """

    objective: str = "CD"
    alpha: tuple[float, float] | None = None
    markers: tuple[str, ...] | None = None
    optimizer: str = "sqp"
    max_iterations: int = 30
    trust_radius: float = 0.2
    optimality_tol: float = 1e-3
    objective_tol: float = 1e-4
    constraint_tol: float = 1e-4
    flow_tol: float = 1e-8
    restart_cfl: float = 10.0
    ffd: FFDConfig = field(default_factory=FFDConfig)
    constraints: Mapping[str, ConstraintLimits] = field(default_factory=dict)

    def __post_init__(self):
        if self.objective not in COEFFICIENTS:
            raise ValueError(f"unknown objective {self.objective!r}; choose from {list(COEFFICIENTS)}")
        if self.alpha is not None:
            a = self.alpha
            if isinstance(a, (str, int, float)) or len(a) != 2 or not a[0] < a[1]:
                raise ValueError("alpha must be two increasing limits in degrees")
            object.__setattr__(self, "alpha", (float(a[0]), float(a[1])))
        if self.markers is not None:
            if isinstance(self.markers, str) or not self.markers:
                raise ValueError("markers must be a list of names")
            object.__setattr__(self, "markers", tuple(self.markers))
        if self.optimizer not in OPTIMIZERS:
            raise ValueError(f"optimizer must be one of {list(OPTIMIZERS)}")
        if self.max_iterations < 0:
            raise ValueError("max_iterations must not be negative")
        if not 0.0 < self.trust_radius <= 1.0:
            raise ValueError("trust_radius must be in (0, 1]")
        if min(self.optimality_tol, self.objective_tol, self.constraint_tol, self.flow_tol, self.restart_cfl) <= 0.0:
            raise ValueError("tolerances and restart_cfl must be positive")
        if isinstance(self.ffd, Mapping):
            unknown = set(self.ffd) - set(FFDConfig.__dataclass_fields__)
            if unknown:
                raise ValueError(f"unknown key(s) in [design.ffd]: {sorted(unknown)}")
            object.__setattr__(self, "ffd", FFDConfig(**self.ffd))
        out = {}
        for name, v in self.constraints.items():
            if name not in COEFFICIENTS + GEOMETRIC:
                raise ValueError(f"unknown constraint {name!r}; choose from {list(COEFFICIENTS + GEOMETRIC)}")
            if name == self.objective:
                raise ValueError(f"{name} is the objective and cannot be a constraint")
            if not isinstance(v, ConstraintLimits):
                if isinstance(v, Mapping):
                    unknown = set(v) - ({"min", "max", "chord", "span"} if name == "thickness" else {"min", "max"})
                    if unknown:
                        raise ValueError(f"unknown key(s) in constraint {name}: {sorted(unknown)}")
                else:
                    v = {"min": v, "max": v}
                try:
                    v = ConstraintLimits(**v)
                except ValueError as exc:
                    raise ValueError(f"constraint {name}: {exc}") from exc
            out[name] = v
        object.__setattr__(self, "constraints", out)
