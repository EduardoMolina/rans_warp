"""Tests of the SA-neg RANS discretization (milestone M6).

* free-stream preservation without walls;
* exact Jacobian (finite differences, coefficients frozen) with every boundary
  condition, for positive and for sign-changing :math:`\\tilde\\nu`;
* strong :math:`\\rho\\tilde\\nu = 0` at no-slip walls and the free-stream :math:`\\chi_\\infty`;
* the turbulence couples into the mean flow (eddy viscosity) and the
  Galerkin source integrates the pointwise source.
"""

import numpy as np
import pytest
import warp as wp

from rans_warp.discretization.euler import EulerDiscretization, EulerSettings, _residual_kernel
from rans_warp.discretization.navier_stokes import NavierStokesDiscretization
from rans_warp.discretization.rans import RANSDiscretization
from rans_warp.mesh.generators import box_mesh, flat_plate_mesh
from rans_warp.physics.gas import FreeStream, primitive_to_conservative
from rans_warp.physics.sa_neg import SAModel
from rans_warp.physics.viscous import ViscousGas
from rans_warp.types import vec6d

from test_euler import _dense_jacobian, _fd_jacobian

KINDS = ["tet", "hex", "prism", "pyramid", "mixed"]
FS = FreeStream(mach=0.7, alpha=5.0, beta=3.0)
GAS = ViscousGas(reynolds=5.0)


def _state(x, nut_offset=4.0):
    rho = 1 + 0.2 * np.sin(3 * x[:, 0])
    vel = np.stack([0.7 + 0.4 * x[:, 1] ** 2, 0.1 * np.cos(2 * x[:, 2]), -0.3 * x[:, 0] * x[:, 1]], 1)
    p = (1 + 0.3 * x[:, 2] ** 2) / 1.4
    nut = nut_offset + 8.0 * (x[:, 1] - 0.4) + 3.0 * np.sin(2 * x[:, 0])
    return primitive_to_conservative(rho, vel, p, nut)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("model", [SAModel(), SAModel(rc=True, qcr2000=True)], ids=["sa-neg", "rc-qcr2000"])
def test_freestream_preservation(kind, model, device):
    m = box_mesh(kind, 3, perturb=0.25, seed=2)
    disc = RANSDiscretization(m, FS, GAS, model, bcs={mk.name: "farfield" for mk in m.markers}, device=device)
    assert np.all(np.isinf(disc.wall_distance))
    U = disc.freestream_state()
    assert U.numpy()[0, 5] == pytest.approx(3.0)  # rho nut = chi_inf mu_inf
    R = disc.residual(U).numpy()
    assert np.abs(R).max() < 1e-14


def _all_bcs_disc(device, settings=None, turbulence=None):
    m = box_mesh("mixed", 2, perturb=0.2, seed=3)
    kinds = ["farfield", "supersonic_outflow", "no_slip_isothermal", "no_slip_adiabatic", "slip_wall",
             "pressure_outlet"]
    bcs = {mk.name: k for mk, k in zip(m.markers, kinds)}
    disc = RANSDiscretization(m, FS, GAS, turbulence, bcs, settings, wall_temperature=1.2,
                              wall_velocity={m.markers[3].name: (0.3, 0.0, -0.1)}, device=device)
    return m, disc


@pytest.mark.parametrize("nut_offset,model", [(4.0, SAModel()), (0.5, SAModel()), (4.0, SAModel(ft2=False)),
                                               (4.0, SAModel(rc=True)), (4.0, SAModel(qcr2000=True)),
                                               (0.5, SAModel(rc=True, qcr2000=True))],
                         ids=["positive", "sign-change", "noft2", "rc", "qcr2000", "rc-qcr2000-sign-change"])
def test_jacobian_matches_finite_differences(nut_offset, model, device):
    """Exact Jacobian with frozen coefficients (with RC they include the recovered velocity Hessian)."""
    m, disc = _all_bcs_disc(device, turbulence=model)
    U0 = _state(m.coords, nut_offset)
    if nut_offset < 1:
        assert np.any(U0[:, 5] < 0) and np.any(U0[:, 5] > 0)
    U = wp.array(U0, dtype=vec6d, device=device)
    coeffs = disc.coefficients(U)
    J = _dense_jacobian(disc.jacobian(U, coeffs), m.n_nodes)
    Jfd = _fd_jacobian(disc, U0, coeffs, h=1e-6)
    err = np.abs(J - Jfd)
    scale = np.abs(Jfd).max()
    assert err.max() < 1e-7 * scale
    # the turbulence row and its coupling are there
    rows5 = J[5::6]
    assert np.abs(rows5).max() > 1e-3 * scale
    assert np.abs(J[1::6, 5::6]).max() > 0.0  # momentum depends on rho nut (eddy viscosity)


def test_strong_wall_conditions(cpu_device):
    m, disc = _all_bcs_disc(cpu_device)
    walls = m.boundary_nodes([m.markers[2].name, m.markers[3].name])
    assert set(disc.wall_nodes) == set(walls)
    U = disc.freestream_state()
    Un = U.numpy()
    assert np.all(Un[walls, 5] == 0.0)
    mask = disc.pseudo_time_mask.numpy()
    assert np.all(mask[walls, 5] == 0.0)
    U2 = wp.array(_state(m.coords), dtype=vec6d, device=cpu_device)
    R = disc.residual(U2).numpy()
    np.testing.assert_allclose(R[walls, 5], U2.numpy()[walls, 5])
    assert np.all(disc.wall_distance[walls] == 0.0) and np.all(disc.wall_distance >= 0.0)


def test_laminar_limit(cpu_device):
    """With rho nut = 0 everywhere and no walls, the mean-flow residual equals the laminar one."""
    m = box_mesh("mixed", 2, perturb=0.2, seed=4)
    bcs = {mk.name: "farfield" for mk in m.markers}
    rans = RANSDiscretization(m, FS, GAS, bcs=bcs, device=cpu_device)
    lam = NavierStokesDiscretization(m, FS, GAS, bcs, device=cpu_device)
    U0 = _state(m.coords)
    U0[:, 5] = 0.0
    U = wp.array(U0, dtype=vec6d, device=cpu_device)
    Ub = U0.copy()
    rans.set_boundary_state(Ub)
    lam.set_boundary_state(Ub)
    np.testing.assert_allclose(rans.residual(U).numpy()[:, :5], lam.residual(U).numpy()[:, :5], rtol=1e-12,
                               atol=1e-14)


def test_eddy_viscosity_output(cpu_device):
    m = flat_plate_mesh("hex", n=(2, 4, 4))
    disc = RANSDiscretization(m, FreeStream(mach=0.2), ViscousGas(reynolds=1e6), device=cpu_device)
    mut = disc.eddy_viscosity(disc.freestream_state())
    chi = 3.0
    fv1 = chi**3 / (chi**3 + 7.1**3)
    away = np.setdiff1d(np.arange(m.n_nodes), disc.wall_nodes)
    np.testing.assert_allclose(mut[away], chi * fv1)
    assert np.all(mut[disc.wall_nodes] == 0.0)
    assert np.all(disc.wall_distance[disc.wall_nodes] == 0.0)
    with pytest.raises(ValueError):
        RANSDiscretization(m, FreeStream(mach=0.2), ViscousGas(reynolds=1e6), wall_distance=np.ones(3))


def test_settings_are_shared(cpu_device):
    m = box_mesh("tet", 2)
    disc = RANSDiscretization(m, FS, GAS, bcs={mk.name: "farfield" for mk in m.markers},
                              settings=EulerSettings(shock_capturing=False), device=cpu_device)
    assert disc.turbulent and disc.viscous_params.turb == 1 and disc.viscous_params.ft2 == 1
    assert disc.freestream.nut == pytest.approx(3.0)


@pytest.mark.parametrize("nut_offset", [4.0, 0.5], ids=["positive", "sign-change"])
def test_primitive_jacobian_matches_finite_differences(nut_offset, cpu_device):
    from rans_warp.physics.variables import primitive_from_conservative

    m, disc = _all_bcs_disc(cpu_device, settings=EulerSettings(variables="primitive"))
    X0 = primitive_from_conservative(_state(m.coords, nut_offset))
    X = wp.array(X0, dtype=vec6d, device=cpu_device)
    coeffs = disc.coefficients(X)
    J = _dense_jacobian(disc.jacobian(X, coeffs), m.n_nodes)
    Jfd = _fd_jacobian(disc, X0, coeffs, h=1e-6)
    assert np.abs(J - Jfd).max() < 1e-7 * np.abs(Jfd).max()


def test_primitive_wall_and_outputs(cpu_device):
    m, disc = _all_bcs_disc(cpu_device, settings=EulerSettings(variables="primitive"))
    walls = disc.wall_nodes
    X = disc.freestream_state()
    Xn = X.numpy()
    assert np.all(Xn[walls, 5] == 0.0)  # nut = 0 at the wall
    np.testing.assert_allclose(Xn[np.setdiff1d(np.arange(m.n_nodes), walls), 5], 3.0)  # nut = chi_inf (mu = rho = 1)
    from rans_warp.physics.variables import primitive_from_conservative
    Xp = primitive_from_conservative(_state(m.coords))
    R = disc.residual(wp.array(Xp, dtype=vec6d, device=cpu_device)).numpy()
    np.testing.assert_allclose(R[walls, 5], Xp[walls, 5])
    # the eddy viscosity does not depend on the variable set
    _, cons = _all_bcs_disc(cpu_device)
    U = _state(m.coords)
    np.testing.assert_allclose(disc.eddy_viscosity(wp.array(Xp, dtype=vec6d, device=cpu_device)),
                               cons.eddy_viscosity(wp.array(U, dtype=vec6d, device=cpu_device)), rtol=1e-12)


def test_corrections_change_the_residual(cpu_device):
    """RC changes only the turbulence rows, QCR2000 the mean flow (all rows through SUPG); the RC Hessian is frozen."""
    m = box_mesh("mixed", 3, perturb=0.2, seed=3)
    bcs = {mk.name: "farfield" for mk in m.markers}
    U0 = _state(m.coords)
    eps = 0.0 if cpu_device.is_cpu else 1e-13  # a GPU adds the cells in any order: no two residuals are bitwise equal
    res = {}
    for name in ("sa-neg", "sa-rc", "sa-qcr"):
        disc = RANSDiscretization(m, FS, GAS, SAModel.from_name(name), bcs, device=cpu_device)
        U = wp.array(U0, dtype=vec6d, device=cpu_device)
        res[name] = disc.residual(U, disc.coefficients(U)).numpy()
        if name == "sa-rc":
            c = disc.coefficients(U)
            assert c.rc_hessian is not None and c.rc_hessian.shape == (m.n_nodes,)
            np.testing.assert_allclose(disc.residual(U).numpy(), res[name], rtol=0.0, atol=eps * np.abs(res[name]).max())
    d_rc, d_qcr = res["sa-rc"] - res["sa-neg"], res["sa-qcr"] - res["sa-neg"]
    scale = np.abs(res["sa-neg"]).max(axis=0)
    assert np.abs(d_rc[:, 5]).max() > 1e-3 * scale[5] and np.abs(d_rc[:, :5]).max() < max(eps, 1e-15) * scale.max()
    assert np.abs(d_qcr[:, 1:5]).max() > 1e-4 * scale[1:5].max()


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("variables", ["conservative", "primitive"])
def test_velocity_hessian_exact_for_quadratics(kind, variables, cpu_device):
    """The least-squares fit recovers the Hessian of a quadratic velocity exactly, also at boundary nodes."""
    from rans_warp.physics.variables import primitive_from_conservative

    m = box_mesh(kind, 3, perturb=0.25, seed=4)
    disc = RANSDiscretization(m, FS, GAS, SAModel(rc=True), {mk.name: "farfield" for mk in m.markers},
                              EulerSettings(variables=variables), device=cpu_device)
    rng = np.random.default_rng(5)
    Hs = rng.standard_normal((3, 3, 3))
    Hs = 0.5 * (Hs + np.swapaxes(Hs, 1, 2))  # Hs[c] = Hessian of u_c
    b = rng.standard_normal((3, 3))
    x = m.coords
    vel = x @ b.T + 0.5 * np.einsum("nj,cjk,nk->nc", x, Hs, x)
    rho = 1.0 + 0.3 * x[:, 0]  # the fit uses the velocity, not the momentum
    U0 = primitive_to_conservative(rho, vel, np.full(m.n_nodes, 0.8), np.full(m.n_nodes, 3.0))
    X0 = primitive_from_conservative(U0) if variables == "primitive" else U0
    H = disc.velocity_hessian(wp.array(X0, dtype=vec6d, device=cpu_device)).numpy()
    expected = np.stack([Hs[:, 0, 0], Hs[:, 1, 1], Hs[:, 2, 2], Hs[:, 0, 1], Hs[:, 0, 2], Hs[:, 1, 2]], axis=1)
    np.testing.assert_allclose(H, np.broadcast_to(expected, H.shape), atol=1e-9 * np.abs(Hs).max())


@pytest.mark.parametrize("settings,model", [
    (dict(shock_capturing=False), SAModel()),
    (dict(sc_method="pressure", variables="primitive", viscous_strong_residual=False), SAModel()),
    (dict(sc_method="yzbeta", viscous_strong_residual=False), SAModel()),
    (dict(sc_method="yzbeta"), SAModel(rc=True, qcr2000=True)),
], ids=["conservative", "pressure", "yzbeta", "yzbeta-rc"])
def test_residual_evaluates_the_strong_sa_source_itself(settings, model, device):
    """Without given coefficients the volume kernel adds the SA source to the strong residual; the result is the same."""
    m, disc = _all_bcs_disc(device, EulerSettings(**settings), model)
    X = disc.solver_state(_state(m.coords, 0.5))
    full, short = disc.coefficients(X), disc._coefficients_for_residual(X)
    assert full.sa_in_source and not short.sa_in_source
    for ct in full.nu:  # a GPU adds the cells of the reconstructed viscous flux in any order
        for x, y in ((full.nu[ct].numpy(), short.nu[ct].numpy()), (full.tau[ct].numpy(), short.tau[ct].numpy())):
            np.testing.assert_allclose(y, x, rtol=0, atol=0 if device.is_cpu else 1e-11 * np.abs(x).max())
    a, b = disc.residual(X, full).numpy(), disc.residual(X).numpy()
    scale = np.abs(a).max(axis=0)
    np.testing.assert_allclose(b / scale, a / scale, rtol=0, atol=1e-13)
    # the term matters: leaving the source out of the strong residual changes the result
    short.sa_in_source = True
    assert np.abs(disc.residual(X, short).numpy() - a)[:, 5].max() > 1e-6 * np.abs(a[:, 5]).max()


def test_diffusive_wall_energy(cpu_device):
    """Only the energy rows of adiabatic wall nodes change; they hold what the full rows have without convection."""
    with pytest.raises(ValueError, match="wall_energy"):
        EulerSettings(wall_energy="none")
    st = dict(variables="primitive", sc_method="pressure")
    m, full = _all_bcs_disc(cpu_device, EulerSettings(**st))
    _, red = _all_bcs_disc(cpu_device, EulerSettings(**st, wall_energy="diffusive"))
    adiabatic = np.zeros(m.n_nodes, dtype=bool)
    adiabatic[full.wall_nodes[~full.wall_isothermal[full.wall_nodes]]] = True
    assert 0 < adiabatic.sum() < len(full.wall_nodes)
    U = _state(m.coords)
    R0, R1 = (d.residual(d.solver_state(U)).numpy() for d in (full, red))
    row = np.zeros_like(R0, dtype=bool)
    row[adiabatic, 4] = True
    np.testing.assert_array_equal(R1[~row], R0[~row])
    assert np.abs(R1[row] - R0[row]).max() > 0.1 * np.abs(R0[row]).max()
    # the convective part, from the residual without viscous fluxes, is what the reduced rows lack
    X = full.solver_state(U)
    coeffs = full.coefficients(X)
    full._volume_residual_kernel, full._physics_args, full._residual_args = _residual_kernel, lambda *a: [], lambda *a: []
    part = EulerDiscretization.residual(full, X, coeffs).numpy()
    np.testing.assert_allclose(R1[row], (R0 - part)[row], rtol=0, atol=1e-13 * np.abs(R0).max())
