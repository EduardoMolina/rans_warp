"""Tests of the SUPG Euler discretization (milestone M3)."""

import numpy as np
import pytest
import warp as wp

from rans_warp.discretization.euler import BCKind, EulerDiscretization, EulerSettings
from rans_warp.mesh.generators import box_mesh
from rans_warp.mesh.mesh import Marker
from rans_warp.physics.gas import FreeStream, primitive_to_conservative
from rans_warp.types import vec6d
from rans_warp.verification.euler_mms import euler_flux_numpy

KINDS = ["tet", "hex", "prism", "pyramid", "mixed"]
FS = FreeStream(mach=0.7, alpha=5.0, beta=3.0, nut=0.5)


def _farfield(mesh):
    return {m.name: "farfield" for m in mesh.markers}


def _smooth_state(x):
    rho = 1 + 0.2 * np.sin(3 * x[:, 0])
    vel = np.stack([0.7 + 0.2 * x[:, 1], 0.1 * np.cos(2 * x[:, 2]), -0.2 * x[:, 0]], 1)
    p = (1 + 0.3 * x[:, 2] ** 2) / 1.4
    return primitive_to_conservative(rho, vel, p, 1 + x[:, 1])


def _dense_jacobian(A, n):
    nnz = A.nnz_sync()
    offs, cols, vals = A.offsets.numpy(), A.columns.numpy()[:nnz], A.values.numpy()[:nnz]
    J = np.zeros((6 * n, 6 * n))
    for i in range(n):
        for p in range(offs[i], offs[i + 1]):
            J[6 * i:6 * i + 6, 6 * cols[p]:6 * cols[p] + 6] = vals[p]
    return J


def _fd_jacobian(disc, U0, coeffs, h=1e-7):
    n = len(U0)
    J = np.zeros((6 * n, 6 * n))
    for c in range(6 * n):
        Up, Um = U0.copy(), U0.copy()
        Up.reshape(-1)[c] += h
        Um.reshape(-1)[c] -= h
        Rp = disc.residual(wp.array(Up, dtype=vec6d, device=disc.device), coeffs).numpy().reshape(-1)
        Rm = disc.residual(wp.array(Um, dtype=vec6d, device=disc.device), coeffs).numpy().reshape(-1)
        J[:, c] = (Rp - Rm) / (2 * h)
    return J


@pytest.mark.parametrize("kind", KINDS)
def test_freestream_preservation(kind, device):
    m = box_mesh(kind, 3, perturb=0.25, seed=2)
    disc = EulerDiscretization(m, FS, _farfield(m), device=device)
    R = disc.residual(disc.freestream_state()).numpy()
    assert np.abs(R).max() < 1e-14


@pytest.mark.parametrize("stabilization", ["supg", "galerkin"])
def test_jacobian_matches_finite_differences(stabilization, device):
    m = box_mesh("mixed", 2, perturb=0.2, seed=3)
    kinds = ["farfield", "slip_wall", "supersonic_inflow", "supersonic_outflow", "slip_wall", "pressure_outlet",
             "farfield"]
    bcs = {mk.name: k for mk, k in zip(m.markers, kinds)}
    disc = EulerDiscretization(m, FS, bcs, EulerSettings(stabilization=stabilization), device=device)
    disc.set_source(lambda x: np.stack([np.sin(x[:, 0] + k) for k in range(6)], 1))
    U0 = _smooth_state(m.coords)
    U = wp.array(U0, dtype=vec6d, device=device)
    coeffs = disc.coefficients(U)
    nu = np.concatenate([v.numpy() for v in coeffs.nu.values()])
    assert np.all(nu > 0)  # shock capturing is active, and frozen in both Jacobians
    J = _dense_jacobian(disc.jacobian(U, coeffs), m.n_nodes)
    Jfd = _fd_jacobian(disc, U0, coeffs)
    assert np.abs(J - Jfd).max() < 1e-7 * np.abs(Jfd).max()


def _boundary_flux_integral(m, U0):
    """Integral of F(U_h).n over the boundary with a high-order face rule (NumPy reference)."""
    from rans_warp.mesh.reference import face_quadrature, face_shape_functions, face_shape_gradients

    ref = np.zeros(6)
    for ft, f in m.faces.items():
        if len(f) == 0:
            continue
        pts, w = face_quadrature(ft, 8)
        N, dN = face_shape_functions(ft, pts), face_shape_gradients(ft, pts)
        X, Uf = m.coords[f], U0[f]
        for q in range(len(w)):
            nq = np.cross(np.einsum("a,fak->fk", dN[q, :, 0], X), np.einsum("a,fak->fk", dN[q, :, 1], X))
            ref += w[q] * euler_flux_numpy(np.einsum("a,fak->fk", N[q], Uf), nq).sum(axis=0)
    return ref


def test_discrete_conservation(cpu_device):
    """Interior contributions cancel: with extrapolated boundary fluxes the residuals sum to the boundary integral."""
    m = box_mesh("mixed", 3, perturb=0.2, seed=4)
    U0 = _smooth_state(m.coords)
    U = wp.array(U0, dtype=vec6d, device=cpu_device)
    disc = EulerDiscretization(m, FS, {mk.name: "supersonic_outflow" for mk in m.markers}, device=cpu_device)
    total = disc.residual(U).numpy().sum(axis=0)
    # degree-2 face quadrature of a non-polynomial flux: agreement to quadrature accuracy
    np.testing.assert_allclose(total, _boundary_flux_integral(m, U0), rtol=2e-4, atol=1e-6)


def _numpy_flux_jacobian(U, n):
    J = np.zeros((6, 6))
    for c in range(6):
        Uc = U.astype(np.complex128)
        Uc[c] += 1e-30j
        J[:, c] = euler_flux_numpy(Uc[None], n)[0].imag / 1e-30
    return J


def _numpy_abs(U, n, eps):
    nn = np.linalg.norm(n)
    rho, vel, p = U[0], U[1:4] / U[0], 0.4 * (U[4] - 0.5 * U[0] * np.sum((U[1:4] / U[0]) ** 2))
    c = np.sqrt(1.4 * p / rho)
    lam, R = np.linalg.eig(_numpy_flux_jacobian(U, n / nn))
    lam = lam.real
    d = eps * c
    lam_fix = np.where(np.abs(lam) < d, (lam**2 + d**2) / (2 * d), np.abs(lam))
    return nn * (R @ np.diag(lam_fix) @ np.linalg.inv(R)).real


def test_tau_and_time_scale_on_uniform_hexes(cpu_device):
    m = box_mesh("hex", 4)
    fs = FreeStream(mach=2.0, alpha=10.0)
    settings = EulerSettings(shock_capturing=False)
    disc = EulerDiscretization(m, fs, _farfield(m), settings, device=cpu_device)
    co = disc.coefficients(disc.freestream_state())
    ct = next(iter(co.dt))
    # P1 gradients at the centroid of a cube of side h: (+-1, +-1, +-1) / (4h)
    h = 0.25
    g = np.array([[sx, sy, sz] for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)]) / (4 * h)
    s = np.sum(np.abs(g @ fs.velocity) + np.linalg.norm(g, axis=1))
    np.testing.assert_allclose(co.dt[ct].numpy(), 1.0 / s, rtol=1e-12)
    tinv = sum(_numpy_abs(fs.state, gk, settings.entropy_fix) for gk in g)
    tau = co.tau[ct].numpy()
    np.testing.assert_allclose(tau, np.broadcast_to(np.linalg.inv(tinv), tau.shape), rtol=1e-9, atol=1e-12)
    assert not np.any(co.nu[ct].numpy())


def test_shock_capturing_vanishes_for_uniform_flow(cpu_device):
    m = box_mesh("tet", 3, perturb=0.2)
    disc = EulerDiscretization(m, FS, _farfield(m), device=cpu_device)
    co = disc.coefficients(disc.freestream_state())
    for v in co.nu.values():
        assert not np.any(v.numpy())


def test_shock_capturing_needs_density_variation(cpu_device):
    """No viscosity where the density is uniform (its gradient gives no direction for h)."""
    m = box_mesh("hex", (6, 3, 3), lengths=(50.0, 0.01, 1.0), perturb=0.1, seed=3)  # high aspect ratio
    x = m.coords
    vel = np.stack([0.7 * np.sin(300.0 * x[:, 1]), 0.0 * x[:, 0], 0.1 * x[:, 2]], 1)  # wall-like shear
    p = (1.0 + 0.2 * np.cos(0.1 * x[:, 0])) / 1.4
    disc = EulerDiscretization(m, FS, _farfield(m), device=cpu_device)
    ct = list(disc.dmesh.cells)[0]
    U = primitive_to_conservative(np.ones(m.n_nodes) + 1e-12 * np.sin(x[:, 0]), vel, p, np.ones(m.n_nodes))
    assert not np.any(disc.coefficients(wp.array(U, dtype=vec6d, device=cpu_device)).nu[ct].numpy())
    U = primitive_to_conservative(1.0 + 0.1 * x[:, 2], vel, p, np.ones(m.n_nodes))
    assert np.all(disc.coefficients(wp.array(U, dtype=vec6d, device=cpu_device)).nu[ct].numpy() > 0.0)


def test_shock_capturing_options(cpu_device):
    m = box_mesh("hex", 3, perturb=0.2, seed=5)
    U = wp.array(_smooth_state(m.coords), dtype=vec6d, device=cpu_device)
    nus = {}
    for beta in (1, 2, None):
        disc = EulerDiscretization(m, FS, _farfield(m), EulerSettings(sc_beta=beta), device=cpu_device)
        nus[beta] = disc.coefficients(U).nu[list(disc.dmesh.cells)[0]].numpy()
    np.testing.assert_allclose(nus[None], 0.5 * (nus[1] + nus[2]), rtol=1e-12)
    disc = EulerDiscretization(m, FS, _farfield(m), EulerSettings(sc_coefficient=3.0, sc_beta=1), device=cpu_device)
    np.testing.assert_allclose(disc.coefficients(U).nu[list(disc.dmesh.cells)[0]].numpy(), 3.0 * nus[1], rtol=1e-12)


def test_beta1_regularization(cpu_device):
    """The regularized beta = 1 viscosity vanishes smoothly in near-uniform flow.

    For a perturbation s * dU of the free stream, the original beta = 1 term
    nu_2 / d has degree 0 in s (finite however small s is: not smooth at
    s = 0); the regularized nu_2 / sqrt(d^2 + kappa^2) decreases linearly.
    For large variations both agree.
    """
    m = box_mesh("hex", 3, perturb=0.2, seed=5)
    U_inf = np.asarray(FS.state)
    dU = _smooth_state(m.coords) - U_inf

    def nu(kappa, s):
        disc = EulerDiscretization(m, FS, _farfield(m), EulerSettings(sc_beta=1, sc_smoothing=kappa),
                                   device=cpu_device)
        U = wp.array(U_inf + s * dU, dtype=vec6d, device=cpu_device)
        return disc.coefficients(U).nu[list(disc.dmesh.cells)[0]].numpy()

    raw = [nu(0.0, s) for s in (1e-4, 1e-5)]
    reg = [nu(1e-2, s) for s in (1e-4, 1e-5)]
    assert raw[1].max() > 0.5 * raw[0].max()  # no decrease: degree 0
    np.testing.assert_allclose(reg[1], 0.1 * reg[0], rtol=2e-3, atol=1e-14)  # linear in s
    assert np.all(reg[0] <= raw[0])
    # large variations (d >> kappa): the regularization changes nu by at most (kappa/d)^2 / 2
    big_raw, big_reg = nu(0.0, 1.0), nu(1e-4, 1.0)
    np.testing.assert_allclose(big_reg, big_raw, rtol=1e-4)



def _ramp(x, xs, xe):
    t = np.clip((2 * x - (xs + xe)) / (xe - xs), -1.0, 1.0)
    return np.where(x <= xs, 0.0, np.where(x >= xe, 1.0, 0.5 * (np.sin(0.5 * np.pi * t) + 1.0)))


def _larsson_numpy(disc, U, ct):
    """Reference Larsson viscosity: centroid state, exact gradient of a linear velocity field."""
    from rans_warp.discretization.euler import LARSSON_COMPRESSION, LARSSON_DENOMINATOR, LARSSON_SMOOTHING, LARSSON_XI
    from rans_warp.mesh.geometry import cell_volume_to_surface

    conn = disc.mesh.cells[ct]
    Uc = U[conn].mean(axis=1)  # centroid shape functions of hexahedra are 1/8
    rho = Uc[:, 0]
    u = Uc[:, 1:4] / rho[:, None]
    p = 0.4 * (Uc[:, 4] - 0.5 * rho * np.sum(u * u, 1))
    c = np.sqrt(1.4 * p / rho)
    hs = cell_volume_to_surface(disc.mesh.coords, conn, ct)
    return u, c, hs, LARSSON_XI, LARSSON_COMPRESSION, LARSSON_DENOMINATOR, LARSSON_SMOOTHING


def _larsson_case(m, G, u0, cpu_device, coef=1.0):
    vel = u0 + m.coords @ G.T
    U = primitive_to_conservative(np.ones(m.n_nodes), vel, np.full(m.n_nodes, 1 / 1.4), np.ones(m.n_nodes))
    disc = EulerDiscretization(m, FS, _farfield(m), EulerSettings(sc_method="larsson", sc_coefficient=coef),
                               device=cpu_device)
    ct = list(disc.dmesh.cells)[0]
    nu = disc.coefficients(wp.array(U, dtype=vec6d, device=cpu_device)).nu[ct].numpy()
    u, c, hs, xi_r, comp_r, (wv, wc), sm = _larsson_numpy(disc, U, ct)
    div = np.trace(G)
    w = np.linalg.norm([G[2, 1] - G[1, 2], G[0, 2] - G[2, 0], G[1, 0] - G[0, 1]])
    comp = -hs * div
    a, b = wv * w * hs, wc * c
    d = np.abs(a - b)
    den = 0.5 * (a + b + np.where(d >= sm * c, d, 0.5 * (d * d / (sm * c) + sm * c)))
    xi = _ramp(comp, 0.0, comp_r) * comp / den
    ref = coef * (np.linalg.norm(u, axis=1) + c) * hs * _ramp(xi, *xi_r)
    return nu, ref, hs, u, c


def test_larsson_shock_capturing(cpu_device):
    """Larsson sensor: on in compression, off in expansion, shear and boundary-layer-like vorticity."""
    m = box_mesh("hex", 4, perturb=0.2, seed=2)
    u0 = np.array([0.6, 0.1, 0.0])
    # strong compression: full switch, nu = (|u| + c) h_s
    nu, ref, hs, u, c = _larsson_case(m, np.diag([-0.5, 0.0, 0.0]), u0, cpu_device)
    np.testing.assert_allclose(nu, ref, rtol=1e-12)
    np.testing.assert_allclose(nu, (np.linalg.norm(u, axis=1) + c) * hs, rtol=1e-12)
    nu3 = _larsson_case(m, np.diag([-0.5, 0.0, 0.0]), u0, cpu_device, coef=3.0)[0]
    np.testing.assert_allclose(nu3, 3.0 * nu, rtol=1e-12)
    # expansion, uniform flow and pure shear: off
    for G in (np.diag([0.5, 0.2, 0.0]), np.zeros((3, 3)), np.array([[0, 0, 40.0], [0, 0, 0], [0, 0, 0]])):
        assert not np.any(_larsson_case(m, G, u0, cpu_device)[0])
    # the same compression inside strong shear (a boundary layer): the vorticity turns it off
    G = np.diag([-0.5, 0.0, 0.0])
    G[0, 2] = 40.0
    assert not np.any(_larsson_case(m, G, u0, cpu_device)[0])
    # partial switches match the reference formula: a sweep of the compression through both ramps
    # (h_s ~ 0.04, c ~ 1), and of the vorticity through the smoothed maximum (1.5 |w| h_s ~ 0.05 c)
    seen = set()
    for k in (0.01, 0.02, 0.06, 0.09, 0.12, 0.3):
        for wz in (0.0, 0.6, 0.85, 1.1):
            G = np.diag([-k, 0.0, 0.0])
            G[0, 1] = wz
            nu, ref, hs, u, c = _larsson_case(m, G, u0, cpu_device)
            np.testing.assert_allclose(nu, ref, rtol=1e-10, atol=1e-15)
            full = (np.linalg.norm(u, axis=1) + c) * hs
            seen |= {"partial" if 0 < r < 0.999 * f else ("full" if r > 0 else "off") for r, f in zip(ref, full)}
    assert seen == {"off", "partial", "full"}


def test_boundary_condition_resolution(cpu_device):
    m = box_mesh("hex", 2)
    m.markers[0] = Marker(m.markers[0].name, "BCFarfield")
    m.markers[1] = Marker(m.markers[1].name, "BCSymmetryPlane")
    bcs = {mk.name: BCKind.SLIP_WALL for mk in m.markers[2:]}
    disc = EulerDiscretization(m, FS, bcs, device=cpu_device)
    assert disc.bc_kinds[m.markers[0].name] == BCKind.FARFIELD
    assert disc.bc_kinds[m.markers[1].name] == BCKind.SLIP_WALL
    with pytest.raises(ValueError, match="No boundary condition"):
        EulerDiscretization(m, FS, {}, device=cpu_device)
    with pytest.raises(ValueError, match="unknown markers"):
        EulerDiscretization(m, FS, {"nope": "farfield"}, device=cpu_device)
    with pytest.raises(KeyError):
        EulerDiscretization(m, FS, {mk.name: "wall?" for mk in m.markers}, device=cpu_device)


def test_settings_validation():
    with pytest.raises(ValueError):
        EulerSettings(stabilization="gls")
    with pytest.raises(ValueError):
        EulerSettings(sc_beta=3)
    with pytest.raises(ValueError):
        EulerSettings(entropy_fix=-1.0)
    with pytest.raises(ValueError):
        EulerSettings(sc_smoothing=-1e-3)
    with pytest.raises(ValueError, match="sc_method"):
        EulerSettings(sc_method="jst")


def test_slip_wall_flux_is_pressure_only(cpu_device):
    """On a slip wall the mass and energy residuals get no boundary contribution."""
    m = box_mesh("hex", 2)
    U = wp.array(_smooth_state(m.coords), dtype=vec6d, device=cpu_device)
    walls = EulerDiscretization(m, FS, {mk.name: "slip_wall" for mk in m.markers}, device=cpu_device)
    R = walls.residual(U).numpy()
    # sum over nodes: interior terms cancel; walls add only pressure forces
    total = R.sum(axis=0)
    assert abs(total[0]) < 1e-13 and abs(total[4]) < 1e-13 and abs(total[5]) < 1e-13


def test_pressure_outlet_flux(cpu_device):
    """The outlet flux is the interior flux with the boundary pressure."""
    m = box_mesh("hex", 2)
    bcs = {mk.name: ("pressure_outlet" if mk.name == "xmax" else "farfield") for mk in m.markers}
    disc = EulerDiscretization(m, FS, bcs, EulerSettings(shock_capturing=False, stabilization="galerkin"),
                               device=cpu_device)
    U0 = _smooth_state(m.coords)
    ref = EulerDiscretization(m, FS, {**bcs, "xmax": "supersonic_outflow"},
                              EulerSettings(shock_capturing=False, stabilization="galerkin"), device=cpu_device)
    # boundary state with the interior nodal pressure: extrapolation up to interpolation (p(U_h) differs from
    # the interpolated p at the face quadrature points), and identical away from the outlet
    rho, vel, p = U0[:, 0], U0[:, 1:4] / U0[:, :1], 0.4 * (U0[:, 4] - 0.5 * np.sum(U0[:, 1:4] ** 2, 1) / U0[:, 0])
    Ub = primitive_to_conservative(np.ones_like(rho), np.zeros_like(vel), p)
    for d in (disc, ref):
        d.set_boundary_state(Ub)
    U = wp.array(U0, dtype=vec6d, device=cpu_device)
    outlet = m.boundary_nodes(["xmax"])
    others = np.setdiff1d(np.arange(m.n_nodes), outlet)
    R, Rref = disc.residual(U).numpy(), ref.residual(U).numpy()
    np.testing.assert_allclose(R[others], Rref[others], rtol=1e-14, atol=1e-15)
    assert np.abs(R - Rref).max() < 2e-3 * np.abs(Rref).max()
    # a different boundary pressure changes only the outlet nodes
    Ub2 = primitive_to_conservative(np.ones_like(rho), np.zeros_like(vel), p * 1.1)
    disc.set_boundary_state(Ub2)
    ref.set_boundary_state(Ub2)
    dR = np.abs(disc.residual(U).numpy() - ref.residual(U).numpy()).max(1)
    assert dR[outlet].max() > 1e-2 and np.all(dR[others] < 1e-14)


@pytest.mark.parametrize("kind", ["tet", "mixed"])
def test_primitive_freestream_preservation(kind, cpu_device):
    m = box_mesh(kind, 3, perturb=0.25, seed=2)
    disc = EulerDiscretization(m, FS, _farfield(m), EulerSettings(variables="primitive"), device=cpu_device)
    X = disc.freestream_state()
    np.testing.assert_allclose(X.numpy()[0], [1 / 1.4, *FS.velocity, 1.0, 0.5], rtol=1e-15)
    np.testing.assert_allclose(disc.conservative(X), np.tile(FS.state, (m.n_nodes, 1)), rtol=1e-14)
    assert np.abs(disc.residual(X).numpy()).max() < 1e-14


def test_primitive_jacobian_matches_finite_differences(cpu_device):
    from rans_warp.physics.variables import primitive_from_conservative

    m = box_mesh("mixed", 2, perturb=0.2, seed=3)
    kinds = ["farfield", "slip_wall", "supersonic_inflow", "supersonic_outflow", "slip_wall", "pressure_outlet",
             "farfield"]
    bcs = {mk.name: k for mk, k in zip(m.markers, kinds)}
    disc = EulerDiscretization(m, FS, bcs, EulerSettings(variables="primitive"), device=cpu_device)
    disc.set_source(lambda x: np.stack([np.sin(x[:, 0] + k) for k in range(6)], 1))
    X0 = primitive_from_conservative(_smooth_state(m.coords))
    X = wp.array(X0, dtype=vec6d, device=cpu_device)
    coeffs = disc.coefficients(X)
    assert np.all(np.concatenate([v.numpy() for v in coeffs.nu.values()]) > 0)
    J = _dense_jacobian(disc.jacobian(X, coeffs), m.n_nodes)
    Jfd = _fd_jacobian(disc, X0, coeffs)
    assert np.abs(J - Jfd).max() < 1e-7 * np.abs(Jfd).max()
    # the time matrix is dU/dQ at the nodes
    T = disc.time_matrix(X).numpy()
    h = 1e-6
    from rans_warp.physics.variables import conservative_from_primitive
    fd = (conservative_from_primitive(X0 + h * np.eye(6)[2]) - conservative_from_primitive(X0 - h * np.eye(6)[2])) / (
        2 * h)
    np.testing.assert_allclose(T[:, :, 2], fd, rtol=1e-8, atol=1e-10)
    assert EulerDiscretization(m, FS, bcs, device=cpu_device).time_matrix(X) is None


# ----------------------------------------------------------------------------
# Pressure switch of Ahrabi and Mavriplis (2020), enthalpy-form dissipation
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("variables", ["conservative", "primitive"])
def test_pressure_sc_jacobian_matches_finite_differences(variables, cpu_device):
    """The rho h_t form of the shock-capturing term is linearized exactly (with nu frozen)."""
    from rans_warp.physics.variables import primitive_from_conservative

    m = box_mesh("mixed", 2, perturb=0.2, seed=3)
    disc = EulerDiscretization(m, FS, _farfield(m), EulerSettings(sc_method="pressure", variables=variables),
                               device=cpu_device)
    X0 = _smooth_state(m.coords)
    if variables == "primitive":
        X0 = primitive_from_conservative(X0)
    X = wp.array(X0, dtype=vec6d, device=cpu_device)
    coeffs = disc.coefficients(X)
    for v in coeffs.nu.values():
        v.fill_(0.3)  # the switch need not fire on this smooth state: test the term itself
    J = _dense_jacobian(disc.jacobian(X, coeffs), m.n_nodes)
    Jfd = _fd_jacobian(disc, X0, coeffs)
    assert np.abs(J - Jfd).max() < 1e-7 * np.abs(Jfd).max()
    # the term differs from the rho E form only in the energy row
    ref = EulerDiscretization(m, FS, _farfield(m), EulerSettings(sc_method="larsson", variables=variables),
                              device=cpu_device)
    R1 = disc.residual(X, coeffs).numpy()
    R0 = ref.residual(X, coeffs).numpy()
    np.testing.assert_allclose(np.delete(R1, 4, axis=1), np.delete(R0, 4, axis=1), atol=1e-13)
    assert np.abs(R1[:, 4] - R0[:, 4]).max() > 1e-6


def _pressure_case(m, dpdx, cpu_device, **kw):
    """Uniform velocity along x, linear pressure p = p0 + dpdx x, density from constant temperature."""
    p = FS.pressure + dpdx * m.coords[:, 0]
    rho = p / FS.pressure
    U0 = primitive_to_conservative(rho, np.tile([0.8, 0.0, 0.0], (m.n_nodes, 1)), p, np.ones(m.n_nodes))
    disc = EulerDiscretization(m, FS, _farfield(m), EulerSettings(sc_method="pressure", **kw), device=cpu_device)
    co = disc.coefficients(wp.array(U0, dtype=vec6d, device=cpu_device))
    return np.concatenate([v.numpy() for v in co.nu.values()]), rho, p


def test_pressure_switch(cpu_device):
    from rans_warp.mesh.mesh import CellType

    m = box_mesh("hex", 4)  # uniform cubes of side 1/4: h_e = (1.5 / h^2)^(-1/2) = h sqrt(2/3)
    he = 0.25 * np.sqrt(2.0 / 3.0)
    assert not np.any(_pressure_case(m, 0.0, cpu_device)[0])  # uniform flow
    assert not np.any(_pressure_case(m, -0.3, cpu_device)[0])  # expansion along the flow: off
    kappa, (xs, xe) = 0.5, (0.05, 0.2)
    for dpdx in (0.05, 0.3, 3.0):  # weak (ramp), medium, strong (saturated) compressions
        nu, rho, p = _pressure_case(m, dpdx, cpu_device, sc_pressure_kappa=kappa, sc_pressure_ramp=(xs, xe))
        conn = m.cells[CellType.HEX]
        rc, pc = rho[conn].mean(axis=1), p[conn].mean(axis=1)
        c = np.sqrt(1.4 * pc / rc)
        dps = he * dpdx
        eps = dps / (dps + kappa * FS.pressure)
        th = 0.5 * np.pi * (2 * eps - (xs + xe)) / (xe - xs)
        psi = 0.0 if eps <= xs else 1.0 if eps >= xe else 0.5 * (np.sin(th) + 1)
        np.testing.assert_allclose(nu, psi * (0.8 + c) * he, rtol=1e-10, atol=1e-15)
        assert (psi == 0.0) == (dpdx == 0.05)
    with pytest.raises(ValueError, match="sc_pressure_ramp"):
        EulerSettings(sc_pressure_ramp=(0.2, 0.1))
    with pytest.raises(ValueError, match="sc_pressure_kappa"):
        EulerSettings(sc_pressure_kappa=0.0)
    assert EulerSettings(sc_pressure_ramp=[0.0, 0.3]).sc_pressure_ramp == (0.0, 0.3)
