"""Solution variables: conservative or pressure-primitive.

The discretizations can use either of two sets of nodal unknowns. The trial
functions are linear in the chosen set inside each element:

* ``"conservative"``: :math:`U = (\\rho, \\rho u, \\rho v, \\rho w, \\rho E, \\rho\\tilde\\nu)`;
* ``"primitive"``: :math:`Q = (p, u, v, w, T, \\tilde\\nu)` with the
  nondimensional temperature :math:`T = \\gamma p/\\rho` (1 in the free
  stream), so that :math:`\\rho = \\gamma p/T`.

The residual is always that of the conservation laws for :math:`U(Q)`. With
primitive variables, the state and its gradient at a quadrature point are
:math:`U(Q_h)` and :math:`\\partial_j U = M(Q_h)\\,\\partial_j Q_h`, with
:math:`M = \\partial U/\\partial Q`. The derivative of the residual with respect
to a nodal value :math:`Q_b` needs, besides :math:`M`, the derivative of
:math:`M` along a direction :math:`v`,
:math:`M'[v] = \\frac{d}{d\\epsilon} M(Q + \\epsilon v)|_{\\epsilon=0}`, because
:math:`\\partial(\\partial_j U)/\\partial Q_b = \\partial_j\\phi_b\\, M + \\phi_b\\, M'[\\partial_j Q_h]`.

The change of variables is a second-order consistent perturbation of the
scheme. With primitive variables the wall-node pressure and temperature enter
the mass, momentum and energy fluxes inside the wall cells directly. With
conservative variables and :math:`\\rho\\mathbf u = 0` at a no-slip node, the
Galerkin mass flux does not depend on the wall-node density
(:cite:t:`kamenetskiy2014` describe SUPG codes that offer both entropy and
pressure-primitive variables).

The element kernels only need products with these matrices.
:func:`state_tangent`, :func:`state_second` and :func:`state_gradient` compute
them from the derivatives of :math:`U(Q)`, with fewer operations and registers
than dense :math:`6\\times6` matrices.

Warp functions take the variable set as an ``int`` (:data:`CONSERVATIVE` or
:data:`PRIMITIVE`), so that one kernel serves both.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from rans_warp.physics.gas import GAMMA
from rans_warp.physics.inviscid import GAMMA1
from rans_warp.types import mat36d, mat66d, vec6d

__all__ = [
    "CONSERVATIVE",
    "PRIMITIVE",
    "VARIABLE_SETS",
    "conservative_from_primitive",
    "cons_from_prim",
    "dcons_dprim",
    "dcons_dprim_dir",
    "from_conservative",
    "prim_from_cons",
    "prim_second",
    "prim_tangent",
    "primitive_from_conservative",
    "state_conservative",
    "state_gradient",
    "state_jacobian",
    "state_jacobian_dir",
    "state_second",
    "state_tangent",
    "to_conservative",
    "variable_set_id",
]

CONSERVATIVE: int = 0
PRIMITIVE: int = 1
VARIABLE_SETS: dict[str, int] = {"conservative": CONSERVATIVE, "primitive": PRIMITIVE}
"""Names of the variable sets and their ids in Warp kernels."""


def variable_set_id(name: str) -> int:
    """Kernel id of a variable set.

    Parameters
    ----------
    name : str
        ``"conservative"`` or ``"primitive"``.

    Returns
    -------
    int
        :data:`CONSERVATIVE` or :data:`PRIMITIVE`.

    Raises
    ------
    ValueError
        For an unknown name.
    """
    try:
        return VARIABLE_SETS[name]
    except KeyError:
        raise ValueError(f"Unknown variable set {name!r}; choose from {sorted(VARIABLE_SETS)}") from None


# ----------------------------------------------------------------------------
# NumPy conversions
# ----------------------------------------------------------------------------
def conservative_from_primitive(Q: np.ndarray, gamma: float = GAMMA) -> np.ndarray:
    """:math:`U(Q)` for states ``(..., 6)`` of :math:`(p, u, v, w, T, \\tilde\\nu)`."""
    Q = np.asarray(Q, dtype=np.float64)
    p, vel, T, nut = Q[..., 0], Q[..., 1:4], Q[..., 4], Q[..., 5]
    rho = gamma * p / T
    U = np.empty_like(Q)
    U[..., 0] = rho
    U[..., 1:4] = rho[..., None] * vel
    U[..., 4] = p / (gamma - 1.0) + 0.5 * rho * np.sum(vel * vel, axis=-1)
    U[..., 5] = rho * nut
    return U


def primitive_from_conservative(U: np.ndarray, gamma: float = GAMMA) -> np.ndarray:
    """:math:`Q(U)` for conservative states ``(..., 6)``."""
    U = np.asarray(U, dtype=np.float64)
    rho = U[..., 0]
    vel = U[..., 1:4] / rho[..., None]
    p = (gamma - 1.0) * (U[..., 4] - 0.5 * rho * np.sum(vel * vel, axis=-1))
    Q = np.empty_like(U)
    Q[..., 0] = p
    Q[..., 1:4] = vel
    Q[..., 4] = gamma * p / rho
    Q[..., 5] = U[..., 5] / rho
    return Q


def to_conservative(X: np.ndarray, variables: str, gamma: float = GAMMA) -> np.ndarray:
    """Conservative state from nodal unknowns of a variable set (a copy)."""
    if variable_set_id(variables) == PRIMITIVE:
        return conservative_from_primitive(X, gamma)
    return np.array(X, dtype=np.float64)


def from_conservative(U: np.ndarray, variables: str, gamma: float = GAMMA) -> np.ndarray:
    """Nodal unknowns of a variable set from a conservative state (a copy)."""
    if variable_set_id(variables) == PRIMITIVE:
        return primitive_from_conservative(U, gamma)
    return np.array(U, dtype=np.float64)


# ----------------------------------------------------------------------------
# Warp functions
# ----------------------------------------------------------------------------
@wp.func
def cons_from_prim(Q: vec6d) -> vec6d:
    """:math:`U(Q)`."""
    gam = GAMMA1 + wp.float64(1.0)
    rho = gam * Q[0] * (wp.float64(1.0) / Q[4])
    u = wp.vec3d(Q[1], Q[2], Q[3])
    return vec6d(rho, rho * Q[1], rho * Q[2], rho * Q[3], Q[0] / GAMMA1 + wp.float64(0.5) * rho * wp.dot(u, u),
                 rho * Q[5])


@wp.func
def prim_from_cons(U: vec6d) -> vec6d:
    """:math:`Q(U)`."""
    rho = U[0]
    u = wp.vec3d(U[1], U[2], U[3]) / rho
    p = GAMMA1 * (U[4] - wp.float64(0.5) * rho * wp.dot(u, u))
    return vec6d(p, u[0], u[1], u[2], (GAMMA1 + wp.float64(1.0)) * p / rho, U[5] / rho)


@wp.func
def dcons_dprim(Q: vec6d) -> mat66d:
    """:math:`M = \\partial U/\\partial Q`."""
    gam = GAMMA1 + wp.float64(1.0)
    Ti = wp.float64(1.0) / Q[4]
    rho = gam * Q[0] * Ti
    rp = gam * Ti  # d rho / dp
    rT = -rho * Ti  # d rho / dT
    u = wp.vec3d(Q[1], Q[2], Q[3])
    k = wp.float64(0.5) * wp.dot(u, u)
    M = mat66d()
    M[0, 0] = rp
    M[0, 4] = rT
    for i in range(3):
        M[1 + i, 0] = rp * u[i]
        M[1 + i, 1 + i] = rho
        M[1 + i, 4] = rT * u[i]
        M[4, 1 + i] = rho * u[i]
    M[4, 0] = wp.float64(1.0) / GAMMA1 + k * rp
    M[4, 4] = k * rT
    M[5, 0] = rp * Q[5]
    M[5, 4] = rT * Q[5]
    M[5, 5] = rho
    return M


@wp.func
def dcons_dprim_dir(Q: vec6d, v: vec6d) -> mat66d:
    """:math:`M'[v]`, the derivative of :func:`dcons_dprim` along :math:`v`."""
    gam = GAMMA1 + wp.float64(1.0)
    p = Q[0]
    Ti = wp.float64(1.0) / Q[4]
    rho = gam * p * Ti
    rp = gam * Ti
    rT = -rho * Ti
    drho = rp * v[0] + rT * v[4]
    drp = -rp * Ti * v[4]
    drT = -rp * Ti * v[0] + wp.float64(2.0) * rho * Ti * Ti * v[4]
    u = wp.vec3d(Q[1], Q[2], Q[3])
    du = wp.vec3d(v[1], v[2], v[3])
    k = wp.float64(0.5) * wp.dot(u, u)
    dk = wp.dot(u, du)
    D = mat66d()
    D[0, 0] = drp
    D[0, 4] = drT
    for i in range(3):
        D[1 + i, 0] = drp * u[i] + rp * du[i]
        D[1 + i, 1 + i] = drho
        D[1 + i, 4] = drT * u[i] + rT * du[i]
        D[4, 1 + i] = drho * u[i] + rho * du[i]
    D[4, 0] = dk * rp + k * drp
    D[4, 4] = dk * rT + k * drT
    D[5, 0] = drp * Q[5] + rp * v[5]
    D[5, 4] = drT * Q[5] + rT * v[5]
    D[5, 5] = drho
    return D


@wp.func
def state_conservative(X: vec6d, vs: int) -> vec6d:
    """Conservative state from the unknowns ``X`` of variable set ``vs``."""
    if vs == 1:
        return cons_from_prim(X)
    return X


@wp.func
def state_jacobian(X: vec6d, vs: int) -> mat66d:
    """:math:`\\partial U/\\partial X` (the identity for conservative variables)."""
    if vs == 1:
        return dcons_dprim(X)
    return wp.identity(n=6, dtype=wp.float64)


@wp.func
def state_jacobian_dir(X: vec6d, v: vec6d, vs: int) -> mat66d:
    """Derivative of :func:`state_jacobian` along ``v`` (zero for conservative variables)."""
    if vs == 1:
        return dcons_dprim_dir(X, v)
    return mat66d()


@wp.func
def state_tangent(X: vec6d, v: vec6d, vs: int) -> vec6d:
    """:math:`M v`, the derivative of :func:`state_conservative` along ``v``."""
    if vs != 1:
        return v
    Ti = wp.float64(1.0) / X[4]
    rp = (GAMMA1 + wp.float64(1.0)) * Ti
    rho = rp * X[0]
    u = wp.vec3d(X[1], X[2], X[3])
    du = wp.vec3d(v[1], v[2], v[3])
    drho = rp * v[0] - rho * Ti * v[4]
    return vec6d(
        drho,
        drho * u[0] + rho * du[0],
        drho * u[1] + rho * du[1],
        drho * u[2] + rho * du[2],
        v[0] / GAMMA1 + wp.float64(0.5) * wp.dot(u, u) * drho + rho * wp.dot(u, du),
        drho * X[5] + rho * v[5],
    )


@wp.func
def state_second(X: vec6d, v: vec6d, w: vec6d, vs: int) -> vec6d:
    """:math:`M'[v]\\,w`, the second derivative of :func:`state_conservative` along ``v`` and ``w`` (symmetric)."""
    if vs != 1:
        return vec6d()
    Ti = wp.float64(1.0) / X[4]
    rp = (GAMMA1 + wp.float64(1.0)) * Ti
    rho = rp * X[0]
    u = wp.vec3d(X[1], X[2], X[3])
    uv = wp.vec3d(v[1], v[2], v[3])
    uw = wp.vec3d(w[1], w[2], w[3])
    rv = rp * v[0] - rho * Ti * v[4]
    rw = rp * w[0] - rho * Ti * w[4]
    rvw = Ti * (wp.float64(2.0) * rho * Ti * v[4] * w[4] - rp * (v[0] * w[4] + w[0] * v[4]))
    return vec6d(
        rvw,
        rvw * u[0] + rv * uw[0] + rw * uv[0],
        rvw * u[1] + rv * uw[1] + rw * uv[1],
        rvw * u[2] + rv * uw[2] + rw * uv[2],
        wp.float64(0.5) * wp.dot(u, u) * rvw + rv * wp.dot(u, uw) + rw * wp.dot(u, uv) + rho * wp.dot(uv, uw),
        rvw * X[5] + rv * w[5] + rw * v[5],
    )


@wp.func
def state_gradient(X: vec6d, GX: mat36d, vs: int) -> mat36d:
    """Conservative gradient :math:`\\partial_j U = M\\,\\partial_j X` (rows: directions)."""
    if vs != 1:
        return GX
    return wp.matrix_from_rows(state_tangent(X, GX[0], vs), state_tangent(X, GX[1], vs), state_tangent(X, GX[2], vs))


@wp.func
def prim_tangent(U: vec6d, w: vec6d) -> vec6d:
    """Derivative of :func:`prim_from_cons` along ``w``."""
    ri = wp.float64(1.0) / U[0]
    u = ri * wp.vec3d(U[1], U[2], U[3])
    T = (GAMMA1 + wp.float64(1.0)) * GAMMA1 * (ri * U[4] - wp.float64(0.5) * wp.dot(u, u))
    wm = wp.vec3d(w[1], w[2], w[3])
    du = ri * (wm - w[0] * u)
    dp = GAMMA1 * (w[4] - wp.dot(u, wm) + wp.float64(0.5) * wp.dot(u, u) * w[0])
    return vec6d(dp, du[0], du[1], du[2], ri * ((GAMMA1 + wp.float64(1.0)) * dp - T * w[0]), ri * (w[5] - ri * U[5] * w[0]))


@wp.func
def prim_second(U: vec6d, v: vec6d, w: vec6d) -> vec6d:
    """Second derivative of :func:`prim_from_cons` along ``v`` and ``w`` (symmetric)."""
    ri = wp.float64(1.0) / U[0]
    a = prim_tangent(U, v)
    b = prim_tangent(U, w)
    d2p = -GAMMA1 * U[0] * (a[1] * b[1] + a[2] * b[2] + a[3] * b[3])
    out = -ri * (w[0] * a + v[0] * b)
    out[0] = d2p
    out[4] += ri * (GAMMA1 + wp.float64(1.0)) * d2p
    return out
