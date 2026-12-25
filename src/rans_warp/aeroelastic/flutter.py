"""Flutter and divergence with the p-k method (milestone M16).

A structure in a flow of dynamic pressure :math:`q` moves with :math:`\\xi(t) = \\operatorname{Re}(\\hat\\xi e^{pt})` where

.. math:: \\big[p^2M + pC + K - q\\,Q(k)\\big]\\hat\\xi = 0, \\qquad k = \\frac{\\operatorname{Im}(p)\\,c}{2V} .

:math:`Q(k)` are the generalized aerodynamic forces per unit dynamic pressure for harmonic motion, at one Mach number.
Frequency and damping are exact for the coupled linear system where the damping vanishes, that is at the flutter point; elsewhere
the damping is an approximation, good for small damping :cite:p:`hassig1971`.

Along a sweep the dynamic pressure grows from zero, and every root is followed from its natural frequency in vacuum: at each step,
the root nearest to the last one in value and shape, with :math:`k` iterated to its own frequency. Steps in which a root moves or
changes shape too much are halved. Where a root loses its damping, the flutter point is located by bisection and secant steps.

A sweep has a fixed Mach number, so one more quantity defines the flight condition for a dynamic pressure: the **density**,
which gives :math:`V=\\sqrt{2q/\\rho}` (the speed of sound follows, as in wind-tunnel tests at a given density), or the **velocity**, which
gives :math:`\\rho=2q/V^2` (a tunnel whose total pressure is raised).

Static divergence is found separately from :math:`\\det(K-qQ(0))=0`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from rans_warp.aeroelastic.structure import StructuralModel

__all__ = ["CriticalPoint", "FlutterSweep", "FrequencyInterpolation", "flutter_sweep"]


class FrequencyInterpolation:
    """Smooth interpolation of :math:`Q(k)` between the computed reduced frequencies.

    Parameters
    ----------
    k : numpy.ndarray
        Non-negative reduced frequencies ``(m,)``, different from each other.
    Q : numpy.ndarray
        Complex matrices ``(m, n, n)``.

    Raises
    ------
    ValueError
        For less than two frequencies, or negative or repeated ones.

    Notes
    -----
    A cubic spline through the samples and their mirror images :math:`Q(-k)=\\overline{Q(k)}`, so that the real part is even and the
    imaginary part odd. Outside the largest frequency the value there is kept.
    """

    def __init__(self, k: np.ndarray, Q: np.ndarray):
        k, Q = np.asarray(k, dtype=np.float64), np.asarray(Q, dtype=np.complex128)
        order = np.argsort(k)
        k, Q = k[order], Q[order]
        if len(k) < 2 or len(Q) != len(k) or k[0] < 0.0 or np.any(np.diff(k) <= 0.0):
            raise ValueError("generalized forces are needed at two or more different, non-negative reduced frequencies")
        self.k_max = float(k[-1])
        if k[0] == 0.0:
            Q = np.concatenate([Q[:1].real, Q[1:]])
        mirrored = k > 0.0
        self._k = np.concatenate([-k[mirrored][::-1], k])
        self._Q = np.concatenate([np.conj(Q[mirrored][::-1]), Q])
        n, h = len(self._k), np.diff(self._k)
        # second derivatives at the knots, constant in the first and last interval
        A = np.zeros((n, n))
        rhs = np.zeros_like(self._Q)
        A[0, :2], A[-1, -2:] = (1.0, -1.0), (-1.0, 1.0)
        slope = np.diff(self._Q, axis=0) / h[:, None, None]
        for i in range(1, n - 1):
            A[i, i - 1:i + 2] = h[i - 1], 2.0 * (h[i - 1] + h[i]), h[i]
            rhs[i] = 6.0 * (slope[i] - slope[i - 1])
        self._D = np.linalg.solve(A, rhs.reshape(n, -1)).reshape(rhs.shape)

    def __call__(self, k: float) -> np.ndarray:
        """The matrix at a reduced frequency."""
        k = min(max(k, -self.k_max), self.k_max)
        i = min(max(int(np.searchsorted(self._k, k)) - 1, 0), len(self._k) - 2)
        h = self._k[i + 1] - self._k[i]
        b = (k - self._k[i]) / h
        a = 1.0 - b
        return (a * self._Q[i] + b * self._Q[i + 1]
                + ((a**3 - a) * self._D[i] + (b**3 - b) * self._D[i + 1]) * h * h / 6.0)


@dataclass(frozen=True)
class CriticalPoint:
    """A flutter or divergence point.

    Attributes
    ----------
    mode : str
        Name of the root, after the motion that dominates it in vacuum (``"divergence"`` for a static instability).
    dynamic_pressure, velocity, density : float
        The condition, in the units of the structure.
    omega : float
        Angular frequency.
    reduced_frequency : float
        :math:`k=\\omega c/(2V)`.
    shape : numpy.ndarray
        Complex amplitudes of the motions, largest component one.
    """

    mode: str
    dynamic_pressure: float
    velocity: float
    density: float
    omega: float
    reduced_frequency: float
    shape: np.ndarray


@dataclass
class FlutterSweep:
    """Roots along a sweep of the dynamic pressure.

    Attributes
    ----------
    modes : tuple of str
        Names of the roots.
    dynamic_pressure, velocity, density : numpy.ndarray
        The conditions ``(m,)``.
    roots : numpy.ndarray
        :math:`p`, ``(m, n)``.
    flutter : list of CriticalPoint
        Points where a root loses its damping, by dynamic pressure.
    divergence : list of CriticalPoint
        Static instabilities, by dynamic pressure.
    warnings : list of str
        Reasons to doubt the result.
    """

    modes: tuple[str, ...]
    dynamic_pressure: np.ndarray
    velocity: np.ndarray
    density: np.ndarray
    roots: np.ndarray
    flutter: list[CriticalPoint] = field(default_factory=list)
    divergence: list[CriticalPoint] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def frequencies(self) -> np.ndarray:
        """Angular frequencies :math:`\\operatorname{Im}p`."""
        return self.roots.imag

    @property
    def damping(self) -> np.ndarray:
        """:math:`g=2\\operatorname{Re}p/\\operatorname{Im}p`, positive when unstable; ``nan`` for roots without oscillation."""
        return 2.0 * self.roots.real / np.where(self.roots.imag > 0.0, self.roots.imag, np.nan)


def _condition(q: float, density: float | None, velocity: float | None) -> tuple[float, float]:
    """Velocity and density of a dynamic pressure."""
    if density is not None:
        return float(np.sqrt(2.0 * q / density)), density
    return velocity, 2.0 * q / velocity**2


class _Roots:
    """Eigenvalues of the coupled system at one dynamic pressure and reduced frequency, and their iteration."""

    def __init__(self, structure: StructuralModel, forces: FrequencyInterpolation, length: float, density, velocity):
        self.s, self.Q, self.length = structure, forces, length
        self.condition = lambda q: _condition(q, density, velocity)
        n = structure.n_modes
        self.Minv = np.linalg.inv(structure.mass)
        self.A = np.zeros((2 * n, 2 * n), dtype=np.complex128)
        self.A[:n, n:] = np.eye(n)
        self.A[n:, n:] = -self.Minv @ structure.damping
        w = structure.natural_frequencies()
        self.scale = w[w > 0.0].max() if np.any(w > 0.0) else 1.0

    def eigen(self, q: float, k: float) -> tuple[np.ndarray, np.ndarray]:
        """Roots and shapes for a frozen reduced frequency, with a non-negative imaginary part."""
        n = self.s.n_modes
        A = self.A.copy()
        A[n:, :n] = -self.Minv @ (self.s.stiffness - (q * self.Q(k) if q > 0.0 else 0.0))
        # the unknowns are scaled to displacements and velocities of the same size
        A[:n, n:] *= self.scale
        A[n:, :n] /= self.scale
        p, v = np.linalg.eig(A)
        p = np.where(np.abs(p.imag) <= 1e-9 * self.scale, p.real, p)  # without oscillation
        keep = p.imag >= 0.0
        v = v[:n, keep]
        return p[keep], v / np.linalg.norm(v, axis=0)

    def follow(self, q: float, p0: complex, v0: np.ndarray) -> tuple[complex, np.ndarray, float]:
        """The root nearest to a known one: value, shape and their relative change (infinite without convergence)."""
        V, _ = self.condition(q)
        per_omega = self.length / (2.0 * V) if V > 0.0 else 0.0
        k, last = max(p0.imag, 0.0) * per_omega, None
        for _ in range(60):
            roots, shapes = self.eigen(q, k)
            likeness = np.abs(v0.conj() @ shapes) ** 2
            j = int(np.argmin(np.abs(roots - p0) / max(abs(p0), 1e-3 * self.scale) + 1.0 - likeness))
            p, v = complex(roots[j]), shapes[:, j]
            miss = p.imag * per_omega - k
            if abs(miss) <= 1e-13 * self.scale * per_omega:
                return p, v, max(abs(p - p0) / max(abs(p0), 1e-2 * self.scale), float(1.0 - likeness[j]))
            step = miss
            if last is not None and last[1] != miss:  # secant step for the real unknown k
                secant = -miss * (k - last[0]) / (miss - last[1])
                step = secant if abs(secant) <= 20.0 * abs(miss) else miss
            last = (k, miss)
            k = max(k + step, 0.0)
        return p, v, np.inf


def flutter_sweep(structure: StructuralModel, k: np.ndarray, Q: np.ndarray, length: float, dynamic_pressures: np.ndarray,
                  density: float | None = None, velocity: float | None = None, max_change: float = 0.05) -> FlutterSweep:
    """Frequencies and damping of an aeroelastic system over the dynamic pressure, with its flutter and divergence points.

    Parameters
    ----------
    structure : StructuralModel
        The structure.
    k : numpy.ndarray
        Reduced frequencies :math:`\\omega c/(2V)` of the generalized forces.
    Q : numpy.ndarray
        Generalized forces ``(m, n, n)`` per unit dynamic pressure, in the units of the structure: ``Q[l, i, j]`` acts on motion ``i`` per
        unit amplitude of motion ``j``.
    length : float
        :math:`c`, in the units of the structure.
    dynamic_pressures : numpy.ndarray
        Ascending, positive values at which roots are returned.
    density, velocity : float, optional
        Exactly one of them, held fixed along the sweep.
    max_change : float, optional
        Largest relative change of a root, or of its shape, in one step; larger ones are halved.

    Returns
    -------
    FlutterSweep
        The first point of a root is where it loses its damping for the first time; later losses are listed too.

    Raises
    ------
    ValueError
        For inconsistent input.
    """
    qs = np.asarray(dynamic_pressures, dtype=np.float64).reshape(-1)
    if (density is None) == (velocity is None) or not (density or velocity) > 0.0:
        raise ValueError("give either a positive density or a positive velocity")
    if not len(qs) or qs[0] <= 0.0 or np.any(np.diff(qs) <= 0.0):
        raise ValueError("dynamic pressures must be positive and ascending")
    n = structure.n_modes
    if np.shape(Q)[1:] != (n, n):
        raise ValueError(f"the generalized forces must be matrices of the {n} modes of the structure, got shape {np.shape(Q)}")
    forces = FrequencyInterpolation(k, Q)
    system = _Roots(structure, forces, length, density, velocity)
    p0, v0 = system.eigen(0.0, 0.0)
    order = np.argsort(p0.imag, kind="stable")[-n:]  # a free rigid-body motion has a double zero root
    p0, v0 = p0[order], v0[:, order]
    names = []
    for j in range(n):  # each root is named after its largest motion that has no root yet
        size = np.abs(v0[:, j]) * np.sqrt(np.diag(structure.mass))
        names.append(next(structure.names[i] for i in np.argsort(-size) if structure.names[i] not in names))
    out = np.zeros((len(qs), n), dtype=np.complex128)
    points, warnings = [], []

    def point(j, q, p, v):
        V, rho = system.condition(q)
        return CriticalPoint(names[j], q, V, rho, p.imag, p.imag * length / (2.0 * V), v / v[np.argmax(np.abs(v))])

    for j in range(n):
        q, p, v = 0.0, complex(p0[j]), v0[:, j]
        step = qs[0] / 8.0
        smallest = 1e-6 * qs[-1]
        for m, target in enumerate(qs):
            while q < target:
                dq = min(step, target - q)
                new, shape, change = system.follow(q + dq, p, v)
                if change > max_change and dq > smallest:
                    step = 0.5 * dq
                    continue
                if change > max_change:
                    text = f"root {names[j]!r} is not continuous near the dynamic pressure {q:.6g}; it may be another root beyond"
                    if not any(names[j] in w for w in warnings):
                        warnings.append(text)
                tiny = 1e-10 * system.scale
                if new.real > tiny and new.imag > 0.0 and p.imag > 0.0 and p.real <= tiny:
                    points.append(point(j, *_crossing(system, q, p, v, q + dq, new)))
                q, p, v = q + dq, new, shape
                if change < 0.3 * max_change:
                    step = 2.0 * dq
            out[m, j] = p
    # two roots that arrive at the same value are one root followed twice
    for j in range(n):
        for i in range(j):
            if np.any(np.abs(out[:, i] - out[:, j]) < 1e-9 * system.scale):
                warnings.append(f"roots {names[i]!r} and {names[j]!r} coincide: one of them was lost")
    V, rho = np.array([system.condition(q) for q in qs]).T
    beyond = qs[np.any(out.imag * length / (2.0 * V[:, None]) > forces.k_max, axis=1)]
    if len(beyond):
        warnings.append(f"roots at dynamic pressures up to {beyond[-1]:.6g} have reduced frequencies above the largest computed one, "
                        f"{forces.k_max:g}; its forces were used")
    for c in points:
        if c.reduced_frequency > forces.k_max:
            warnings.append(f"the flutter point of {c.mode!r} at {c.dynamic_pressure:.6g} is beyond the computed reduced frequencies")
    points.sort(key=lambda c: c.dynamic_pressure)
    return FlutterSweep(tuple(names), qs, V, rho, out, points, _divergence(system, qs[-1]), warnings)


def _crossing(system: _Roots, q: float, p: complex, v: np.ndarray, q1: float, p1: complex) -> tuple[float, complex, np.ndarray]:
    """Flutter point between a stable and an unstable condition (Illinois iteration)."""
    a, fa, b, fb = q, p.real, q1, p1.real
    if fa >= -1e-12 * system.scale:  # unstable from the start of the sweep
        return max(q, 1e-12 * q1), p, v
    side, x, root, shape = 0, b, p1, v
    for _ in range(100):
        x = (a * fb - b * fa) / (fb - fa)
        root, shape, _ = system.follow(x, p, v)
        if abs(root.real) <= 1e-13 * system.scale or b - a <= 1e-13 * b:
            break
        if root.real > 0.0:
            b, fb = x, root.real
            fa, side = (0.5 * fa if side > 0 else fa), 1
        else:
            a, fa = x, root.real
            fb, side = (0.5 * fb if side < 0 else fb), -1
    return x, root, shape


def _divergence(system: _Roots, q_max: float) -> list[CriticalPoint]:
    """Dynamic pressures up to a limit at which the static stiffness is singular."""
    Q0, K = system.Q(0.0).real, system.s.stiffness
    # det(K - q Q0) = 0 as an eigenvalue problem that allows a singular K or Q0: with a shift to q = -q_max
    lam, vec = np.linalg.eig(np.linalg.solve(K + q_max * Q0, Q0)) if np.linalg.cond(K + q_max * Q0) < 1e14 else ([], None)
    out = []
    for i, x in enumerate(lam):
        # Q0 v = x (K + q_max Q0) v, so that K v = (1/x - q_max) Q0 v
        if abs(x) < 1e-14 / q_max or abs(x.imag) > 1e-9 * abs(x):
            continue
        q = float(1.0 / x.real - q_max)
        if 1e-10 * q_max < q <= q_max:
            V, rho = system.condition(q)
            v = vec[:, i].real
            out.append(CriticalPoint("divergence", q, V, rho, 0.0, 0.0, v / v[np.argmax(np.abs(v))]))
    return sorted(out, key=lambda c: c.dynamic_pressure)
