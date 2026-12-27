"""Tests of the laminar Navier-Stokes discretization (milestone M5).

* free-stream preservation and an exact Jacobian (finite differences) with
  every boundary condition, no-slip walls included;
* strong wall conditions: replaced rows, initial state, pseudo-time mask;
* the viscous Jacobian of a fluid at rest equals the compressible Stokes
  stiffness matrix that warp.fem assembles on tetrahedra and hexahedra;
* the boundary term makes the viscous residual consistent: a flow with a
  constant viscous flux gives zero residual on tetrahedra.
"""

import numpy as np
import pytest
import scipy.sparse as sps
import warp as wp
import warp.fem as fem

from rans_warp.discretization.euler import BCKind, EulerDiscretization, EulerSettings
from rans_warp.discretization.navier_stokes import NavierStokesDiscretization
from rans_warp.mesh.elements import CellType
from rans_warp.mesh.generators import box_mesh
from rans_warp.mesh.mesh import Marker
from rans_warp.physics.gas import GAMMA, FreeStream, primitive_to_conservative
from rans_warp.physics.viscous import ViscousGas
from rans_warp.types import vec6d

from test_euler import _dense_jacobian, _fd_jacobian, _smooth_state

KINDS = ["tet", "hex", "prism", "pyramid", "mixed"]
FS = FreeStream(mach=0.7, alpha=5.0, beta=3.0, nut=0.5)
GAS = ViscousGas(reynolds=5.0)
GALERKIN = EulerSettings(stabilization="galerkin", shock_capturing=False)


@pytest.mark.parametrize("kind", KINDS)
def test_freestream_preservation(kind, device):
    m = box_mesh(kind, 3, perturb=0.25, seed=2)
    disc = NavierStokesDiscretization(m, FS, GAS, {mk.name: "farfield" for mk in m.markers}, device=device)
    assert disc.pseudo_time_mask is None and len(disc.wall_nodes) == 0
    R = disc.residual(disc.freestream_state()).numpy()
    assert np.abs(R).max() < 1e-14


def _all_bcs_disc(device, settings=None, law="sutherland"):
    m = box_mesh("mixed", 2, perturb=0.2, seed=3)
    kinds = ["farfield", "supersonic_outflow", "no_slip_isothermal", "no_slip_adiabatic", "slip_wall",
             "supersonic_inflow"]
    bcs = {mk.name: k for mk, k in zip(m.markers, kinds)}
    gas = ViscousGas(reynolds=5.0, viscosity_law=law)
    disc = NavierStokesDiscretization(m, FS, gas, bcs, settings, wall_temperature=1.2,
                                      wall_velocity={m.markers[3].name: (0.3, 0.0, -0.1)}, device=device)
    return m, disc


@pytest.mark.parametrize("law", ["sutherland", "constant"])
def test_jacobian_matches_finite_differences(law, device):
    m, disc = _all_bcs_disc(device, law=law)
    disc.set_source(lambda x: np.stack([np.sin(x[:, 0] + k) for k in range(6)], 1))
    U0 = _smooth_state(m.coords)
    U = wp.array(U0, dtype=vec6d, device=device)
    coeffs = disc.coefficients(U)
    J = _dense_jacobian(disc.jacobian(U, coeffs), m.n_nodes)
    Jfd = _fd_jacobian(disc, U0, coeffs)
    assert np.abs(J - Jfd).max() < 1e-7 * np.abs(Jfd).max()
    # the viscous part is not negligible here
    eu = EulerDiscretization(m, FS, {k: (v if v < 4 else 1) for k, v in disc.bc_kinds.items()}, device=device)
    eu.set_source(lambda x: np.stack([np.sin(x[:, 0] + k) for k in range(6)], 1))
    Je = _dense_jacobian(eu.jacobian(U, eu.coefficients(U)), m.n_nodes)
    assert np.abs(J - Je).max() > 0.1 * np.abs(Je).max()


def test_strong_wall_conditions(cpu_device):
    m, disc = _all_bcs_disc(cpu_device)
    iso_name, adi_name = m.markers[2].name, m.markers[3].name
    iso_nodes, adi_nodes = m.boundary_nodes([iso_name]), m.boundary_nodes([adi_name])
    assert set(disc.wall_nodes) == set(iso_nodes) | set(adi_nodes)
    # the initial state satisfies the wall conditions
    U = disc.freestream_state()
    Un = U.numpy()
    R = disc.residual(U).numpy()
    np.testing.assert_allclose(R[disc.wall_nodes, 1:4], 0.0, atol=1e-15)
    np.testing.assert_allclose(R[iso_nodes, 4], 0.0, atol=1e-15)
    only_adi = np.setdiff1d(adi_nodes, iso_nodes)  # isothermal wins at shared nodes
    np.testing.assert_allclose(Un[only_adi, 1:4], Un[only_adi, :1] * [0.3, 0.0, -0.1], rtol=1e-15)
    T = GAMMA * (GAMMA - 1) * (Un[iso_nodes, 4] / Un[iso_nodes, 0] - 0.5 * np.sum(
        (Un[iso_nodes, 1:4] / Un[iso_nodes, :1]) ** 2, 1))
    np.testing.assert_allclose(T, 1.2, rtol=1e-14)
    # replaced rows of a perturbed state
    Up = _smooth_state(m.coords)
    R = disc.residual(wp.array(Up, dtype=vec6d, device=cpu_device)).numpy()
    w = only_adi
    np.testing.assert_allclose(R[w, 1:4], Up[w, 1:4] - Up[w, :1] * [0.3, 0.0, -0.1], rtol=1e-13)
    np.testing.assert_allclose(R[iso_nodes, 4], Up[iso_nodes, 4] - Up[iso_nodes, 0] * 1.2 / (GAMMA * (GAMMA - 1)),
                               rtol=1e-13)
    # pseudo-time mask
    mask = disc.pseudo_time_mask.numpy()
    assert np.all(mask[disc.wall_nodes, 1:4] == 0) and np.all(mask[iso_nodes, 4] == 0)
    assert np.all(mask[only_adi, 4] == 1) and np.all(mask[:, 0] == 1) and np.all(mask[:, 5] == 1)
    interior = np.setdiff1d(np.arange(m.n_nodes), disc.wall_nodes)
    assert np.all(mask[interior] == 1)


def test_cgns_mapping_and_validation(cpu_device):
    m = box_mesh("hex", 2)
    for i, bc in enumerate(["BCWallViscous", "BCWallViscousIsothermal", "BCWall", "BCSymmetryPlane", "BCFarfield",
                            "BCFarfield"]):
        m.markers[i] = Marker(m.markers[i].name, bc)
    disc = NavierStokesDiscretization(m, FS, GAS, device=cpu_device)
    kinds = [disc.bc_kinds[mk.name] for mk in m.markers]
    assert kinds[:4] == [BCKind.NO_SLIP_ADIABATIC, BCKind.NO_SLIP_ISOTHERMAL, BCKind.NO_SLIP_ADIABATIC,
                         BCKind.SLIP_WALL]
    with pytest.raises(ValueError, match="Navier-Stokes"):
        EulerDiscretization(m, FS, {m.markers[0].name: "no_slip_adiabatic"}, device=cpu_device)
    with pytest.raises(ValueError, match="unknown markers"):
        NavierStokesDiscretization(m, FS, GAS, wall_velocity={"nope": (1, 0, 0)}, device=cpu_device)
    with pytest.raises(ValueError, match="unknown markers"):
        NavierStokesDiscretization(m, FS, GAS, wall_temperature={"nope": 1.0}, device=cpu_device)
    with pytest.raises(ValueError, match="positive"):
        NavierStokesDiscretization(m, FS, GAS, wall_temperature=-1.0, device=cpu_device)
    with pytest.raises(ValueError, match="Mach"):
        NavierStokesDiscretization(m, FreeStream(mach=0.0), GAS, device=cpu_device)


def test_viscous_time_scale(cpu_device):
    """At low Reynolds numbers the viscous diffusivity shrinks the local time step and tau."""
    m = box_mesh("hex", 3)
    bcs = {mk.name: "farfield" for mk in m.markers}
    eu = EulerDiscretization(m, FS, bcs, device=cpu_device)
    U = eu.freestream_state()
    ce = eu.coefficients(U)
    for re, expect_ratio in ((1e8, 1.0), (0.1, None)):
        ns = NavierStokesDiscretization(m, FS, ViscousGas(reynolds=re), bcs, device=cpu_device)
        cn = ns.coefficients(U)
        ratio = cn.dt[CellType.HEX].numpy() / ce.dt[CellType.HEX].numpy()
        if expect_ratio is not None:
            np.testing.assert_allclose(ratio, 1.0, rtol=1e-6)
        else:
            # uniform hexes, h = 1/3: |d phi_k / dx_j| = 1/(4h) at the centroid
            c_mu = FS.mach / re
            k = max(4 / 3, GAMMA / 0.72)
            g = 0.75
            s_v = 8 * 3 * g**2
            s_inv = 1.0 / ce.dt[CellType.HEX].numpy()
            np.testing.assert_allclose(1.0 / cn.dt[CellType.HEX].numpy(), s_inv + c_mu * k * s_v, rtol=1e-12)


# ----------------------------------------------------------------------------
# warp.fem cross-check: compressible Stokes stiffness of a fluid at rest
# ----------------------------------------------------------------------------
@fem.integrand
def _stokes_form(s: fem.Sample, u: fem.Field, v: fem.Field, nu: wp.float64):
    return nu * (wp.float64(2.0) * wp.ddot(fem.D(u, s), fem.D(v, s))
                 - wp.float64(2.0) / wp.float64(3.0) * fem.div(u, s) * fem.div(v, s))


@pytest.mark.parametrize("kind", ["tet", "hex"])
def test_rest_jacobian_matches_warp_fem_stokes(kind, device):
    ct = CellType.TET if kind == "tet" else CellType.HEX
    m = box_mesh(kind, (3, 2, 2), lengths=(1.5, 1.0, 0.8), perturb=0.2, seed=5)
    rho, p = 1.3, 0.9 / GAMMA
    rest = FreeStream(mach=0.5)
    bcs = {mk.name: "slip_wall" for mk in m.markers}  # no viscous boundary term
    ns = NavierStokesDiscretization(m, rest, GAS, bcs, GALERKIN, device=device)
    eu = EulerDiscretization(m, rest, bcs, GALERKIN, device=device)
    U = wp.array(np.tile(primitive_to_conservative(rho, [0.0, 0.0, 0.0], p), (m.n_nodes, 1)), dtype=vec6d,
                 device=device)
    Je = _dense_jacobian(eu.jacobian(U), m.n_nodes)
    Jv = _dense_jacobian(ns.jacobian(U), m.n_nodes) - Je
    n = m.n_nodes
    mom = (6 * np.arange(n)[:, None] + 1 + np.arange(3)).ravel()
    ours = Jv[np.ix_(mom, mom)]
    mu = GAS.viscosity(GAMMA * p / rho)
    c_mu, _ = GAS.coefficients(rest.mach)
    with wp.ScopedDevice(device):
        geo = fem.Tetmesh(wp.array(m.cells[ct], dtype=int), wp.array(m.coords, dtype=wp.vec3d)) if kind == "tet" \
            else fem.Hexmesh(wp.array(m.cells[ct], dtype=int), wp.array(m.coords, dtype=wp.vec3d))
        space = fem.make_polynomial_space(geo, degree=1, dtype=wp.vec3d)
        A = fem.integrate(_stokes_form, fields={"u": fem.make_trial(space), "v": fem.make_test(space)},
                          values={"nu": wp.float64(c_mu * mu / rho)},
                          quadrature=fem.RegularQuadrature(fem.Cells(geo), order=2), output_dtype=wp.float64)
    nnz = A.nnz_sync()
    ref = sps.bsr_matrix((A.values.numpy()[:nnz], A.columns.numpy()[:nnz], A.offsets.numpy()[:A.nrow + 1]),
                         shape=(3 * A.nrow, 3 * A.ncol)).toarray()
    assert ref.shape == ours.shape
    np.testing.assert_allclose(ours, ref, rtol=0.0, atol=1e-12 * np.abs(ref).max())
    # no viscous mass flux (a GPU adds the cells in any order: round-off of the inviscid entries is left)
    assert np.abs(Jv[0::6]).max() <= (0.0 if device.is_cpu else 1e-14 * np.abs(Je[0::6]).max())


def test_constant_viscous_flux_is_consistent(cpu_device):
    """Constant density, linear momentum and constant viscosity on tetrahedra: the stress is
    constant, so the far-field boundary term cancels the volume term exactly in the momentum rows."""
    m = box_mesh("tet", 3, perturb=0.2, seed=7)
    gas = ViscousGas(reynolds=2.0, viscosity_law="constant")
    bcs = {mk.name: "farfield" for mk in m.markers}
    ns = NavierStokesDiscretization(m, FS, gas, bcs, GALERKIN, device=cpu_device)
    eu = EulerDiscretization(m, FS, bcs, GALERKIN, device=cpu_device)
    x = m.coords
    vel = np.stack([0.2 + 0.3 * x[:, 1] - 0.1 * x[:, 2], 0.1 * x[:, 0], 0.05 + 0.2 * x[:, 0] + 0.1 * x[:, 1]], 1)
    U0 = primitive_to_conservative(np.full(len(x), 1.1), vel, 1.0 / GAMMA)
    U = wp.array(U0, dtype=vec6d, device=cpu_device)
    Re = eu.residual(U).numpy()
    Rv = ns.residual(U).numpy() - Re
    assert np.abs(Rv[:, 0]).max() <= (0.0 if cpu_device.is_cpu else 1e-14 * np.abs(Re[:, 0]).max())
    assert np.abs(Rv[:, 1:4]).max() < 1e-14
    # without the boundary term the boundary nodes would see the stress
    no_bt = NavierStokesDiscretization(m, FS, gas, {mk.name: "slip_wall" for mk in m.markers}, GALERKIN,
                                       device=cpu_device)
    eu2 = EulerDiscretization(m, FS, {mk.name: "slip_wall" for mk in m.markers}, GALERKIN, device=cpu_device)
    Rw = no_bt.residual(U).numpy() - eu2.residual(U).numpy()
    assert np.abs(Rw[:, 1:4]).max() > 1e-3


@pytest.mark.parametrize("kind,ratio", [("hex", 0.7), ("prism", 0.9), ("tet", 0.85), ("mixed", 0.75)])
def test_reconstructed_viscous_divergence_converges(kind, ratio, cpu_device):
    """The strong-residual term converges to the exact divergence of F^v in every cell, boundary cells included.

    (Slowly on tetrahedra and prisms, whose P1 gradients have no superconvergent points.)"""
    from rans_warp.mesh.geometry import quadrature_points
    from rans_warp.verification.euler_mms import EulerManufacturedSolution
    from rans_warp.verification.ns_mms import NavierStokesManufacturedSolution

    ms = NavierStokesManufacturedSolution(amplitude=0.3)
    errs = []
    for n in (4, 8):
        m = box_mesh(kind, n)
        disc = NavierStokesDiscretization(m, FreeStream(mach=ms.mach), ms.gas,
                                          {mk.name: "dirichlet" for mk in m.markers}, device=cpu_device)
        co = disc.coefficients(wp.array(ms.state(m.coords), dtype=vec6d, device=cpu_device))
        err = 0.0
        for ct in disc.dmesh.cells:
            xq = quadrature_points(disc.dmesh, ct, disc.settings.degree).numpy().reshape(-1, 3)
            exact = EulerManufacturedSolution.source(ms, xq) - ms.source(xq)  # d_j F^v_j
            Dh = co.strong_source[ct].numpy().reshape(-1, 6)
            err = max(err, np.abs(Dh - exact)[:, :5].max() / np.abs(exact[:, 1:5]).max())
        errs.append(err)
    assert errs[1] < ratio * errs[0], errs
    off = NavierStokesDiscretization(m, FreeStream(mach=ms.mach), ms.gas, {mk.name: "dirichlet" for mk in m.markers},
                                     viscous_strong_residual=False, device=cpu_device)
    assert off.coefficients(off.freestream_state()).strong_source is None


def test_dirichlet_conditions(cpu_device):
    m = box_mesh("hex", 3)
    bcs = {mk.name: "farfield" for mk in m.markers}
    bcs["xmin"] = "dirichlet"
    bcs["ymin"] = "no_slip_adiabatic"
    disc = NavierStokesDiscretization(m, FS, GAS, bcs, device=cpu_device)
    Ub = _smooth_state(m.coords)
    disc.set_boundary_state(Ub)
    d_nodes, w_nodes = m.boundary_nodes(["xmin"]), m.boundary_nodes(["ymin"])
    only_d = np.setdiff1d(d_nodes, w_nodes)  # no-slip wins at shared nodes
    assert disc.dirichlet_markers == ["xmin"] and disc.wall_markers == ["ymin"]
    assert set(disc.strong_nodes) == set(d_nodes) | set(w_nodes) and set(disc.wall_nodes) == set(w_nodes)
    U0 = disc.freestream_state().numpy()
    np.testing.assert_allclose(U0[only_d], Ub[only_d], rtol=1e-15)
    np.testing.assert_allclose(U0[w_nodes, 1:4], 0.0)
    U = _smooth_state(m.coords + 0.1)
    R = disc.residual(wp.array(U, dtype=vec6d, device=cpu_device)).numpy()
    np.testing.assert_allclose(R[only_d], U[only_d] - Ub[only_d], rtol=1e-14)
    mask = disc.pseudo_time_mask.numpy()
    assert np.all(mask[only_d] == 0) and np.all(mask[w_nodes, 0] == 1)
    # the Jacobian rows are the identity
    J = _dense_jacobian(disc.jacobian(wp.array(U, dtype=vec6d, device=cpu_device)), m.n_nodes)
    for i in only_d[:3]:
        np.testing.assert_array_equal(J[6 * i:6 * i + 6], np.eye(6 * m.n_nodes)[6 * i:6 * i + 6])


def test_initial_state_keeps_wall_pressure(cpu_device):
    """The impulsive start keeps the free-stream pressure at adiabatic walls; isothermal walls get T_w."""
    m = box_mesh("hex", 3)
    bcs = {mk.name: "farfield" for mk in m.markers}
    bcs.update(ymin="no_slip_adiabatic", ymax="no_slip_isothermal")
    disc = NavierStokesDiscretization(m, FS, GAS, bcs, wall_temperature={"ymax": 1.3}, device=cpu_device)
    U = disc.freestream_state().numpy()
    p = (GAMMA - 1.0) * (U[:, 4] - 0.5 * np.sum(U[:, 1:4] ** 2, axis=1) / U[:, 0])
    a, iso = m.boundary_nodes(["ymin"]), np.setdiff1d(m.boundary_nodes(["ymax"]), m.boundary_nodes(["ymin"]))
    np.testing.assert_allclose(U[a, 1:4], 0.0)
    np.testing.assert_allclose(p[a], 1.0 / GAMMA, rtol=1e-14)
    np.testing.assert_allclose(GAMMA * p[iso] / U[iso, 0], 1.3, rtol=1e-14)
    R = disc.residual(wp.array(U, dtype=vec6d, device=cpu_device)).numpy()
    np.testing.assert_allclose(R[a, 1:4], 0.0, atol=1e-15)  # the strong wall rows are satisfied


def test_jacobian_with_dirichlet_matches_finite_differences(cpu_device):
    m = box_mesh("mixed", 2, perturb=0.2, seed=4)
    kinds = ["dirichlet", "pressure_outlet", "no_slip_adiabatic", "farfield", "slip_wall", "no_slip_isothermal"]
    disc = NavierStokesDiscretization(m, FS, GAS, {mk.name: k for mk, k in zip(m.markers, kinds)},
                                      wall_velocity={m.markers[5].name: (0.0, 0.2, 0.1)}, device=cpu_device)
    disc.set_boundary_state(_smooth_state(m.coords + 0.3))
    U0 = _smooth_state(m.coords)
    U = wp.array(U0, dtype=vec6d, device=cpu_device)
    coeffs = disc.coefficients(U)
    J = _dense_jacobian(disc.jacobian(U, coeffs), m.n_nodes)
    Jfd = _fd_jacobian(disc, U0, coeffs)
    assert np.abs(J - Jfd).max() < 1e-7 * np.abs(Jfd).max()


@pytest.mark.parametrize("variables", ["conservative", "primitive"])
def test_wall_forces_on_couette_flow(variables, cpu_device):
    """Residual-based wall traction: shear c_mu mu U_w / H on both walls, pressure p A."""
    from rans_warp.solver.ptc import PTCSettings, solve_ptc
    from rans_warp.verification.ns_mms import CouetteFlow

    flow = CouetteFlow(wall_velocity=0.4, t_lower=1.0, t_upper=1.0)
    gas = ViscousGas(reynolds=20.0, viscosity_law="constant")
    m = box_mesh("hex", (4, 8, 1), lengths=(0.5, 1.0, 0.25))
    bcs = {"xmin": "dirichlet", "xmax": "dirichlet", "ymin": "no_slip_isothermal", "ymax": "no_slip_isothermal",
           "zmin": "slip_wall", "zmax": "slip_wall"}
    disc = NavierStokesDiscretization(m, FreeStream(mach=0.5), gas, bcs, EulerSettings(variables=variables),
                                      wall_velocity={"ymax": (0.4, 0.0, 0.0)}, device=cpu_device)
    disc.set_boundary_state(flow.state(m.coords))
    res = solve_ptc(disc, disc.freestream_state(), PTCSettings(rel_tol=1e-11, linear_tol=1e-8))
    assert res.converged
    pressure, viscous, area = disc.wall_forces(res.U)
    x = m.coords[disc.wall_nodes]
    lower, inner = x[:, 1] == 0.0, (x[:, 0] > 0.0) & (x[:, 0] < 0.5)  # away from the Dirichlet ends
    c_mu, _ = gas.coefficients(0.5)
    tau = c_mu * 0.4  # mu = 1
    shear = viscous[:, 0] / area
    np.testing.assert_allclose(shear[lower & inner], tau, rtol=2e-3)  # the fluid drags the lower wall forward
    np.testing.assert_allclose(shear[~lower & inner], -tau, rtol=2e-3)
    # the wall-normal part holds the discretization error of the normal momentum balance
    assert np.abs(viscous[inner][:, 1:]).max() < 2e-2 * tau * area.max()
    # pressure pushes each wall out of the fluid
    # conservative unknowns: the wall pressure is exact; primitive unknowns: it is an unknown of the continuity
    # equation, with an O(h^2) error (the temperature is quadratic)
    rtol = 1e-6 if variables == "conservative" else 1e-4
    np.testing.assert_allclose(pressure[lower, 1] / area[lower], -flow.pressure, rtol=rtol)
    np.testing.assert_allclose(pressure[~lower, 1] / area[~lower], flow.pressure, rtol=rtol)
    assert np.isclose(area.sum(), 2 * 0.5 * 0.25)


def test_primitive_jacobian_matches_finite_differences(cpu_device):
    from rans_warp.physics.variables import primitive_from_conservative

    m = box_mesh("mixed", 2, perturb=0.2, seed=4)
    kinds = ["dirichlet", "pressure_outlet", "no_slip_adiabatic", "farfield", "slip_wall", "no_slip_isothermal"]
    disc = NavierStokesDiscretization(m, FS, GAS, {mk.name: k for mk, k in zip(m.markers, kinds)},
                                      EulerSettings(variables="primitive"), wall_temperature=1.2,
                                      wall_velocity={m.markers[5].name: (0.0, 0.2, 0.1)}, device=cpu_device)
    disc.set_boundary_state(_smooth_state(m.coords + 0.3))
    disc.set_source(lambda x: np.stack([np.sin(x[:, 0] + k) for k in range(6)], 1))
    X0 = primitive_from_conservative(_smooth_state(m.coords))
    X = wp.array(X0, dtype=vec6d, device=cpu_device)
    coeffs = disc.coefficients(X)
    J = _dense_jacobian(disc.jacobian(X, coeffs), m.n_nodes)
    Jfd = _fd_jacobian(disc, X0, coeffs)
    assert np.abs(J - Jfd).max() < 1e-7 * np.abs(Jfd).max()


def test_primitive_strong_wall_conditions(cpu_device):
    from rans_warp.physics.variables import primitive_from_conservative

    m = box_mesh("mixed", 2, perturb=0.2, seed=4)
    kinds = ["dirichlet", "pressure_outlet", "no_slip_adiabatic", "farfield", "slip_wall", "no_slip_isothermal"]
    bcs = {mk.name: k for mk, k in zip(m.markers, kinds)}
    disc = NavierStokesDiscretization(m, FS, GAS, bcs, EulerSettings(variables="primitive"), wall_temperature=1.2,
                                      wall_velocity={m.markers[2].name: (0.3, 0.0, -0.1)}, device=cpu_device)
    Ub = _smooth_state(m.coords + 0.3)
    disc.set_boundary_state(Ub)
    iso = m.boundary_nodes([m.markers[5].name])
    adi = np.setdiff1d(m.boundary_nodes([m.markers[2].name]), iso)
    dirichlet = np.setdiff1d(m.boundary_nodes([m.markers[0].name]), disc.wall_nodes)
    # the initial state: walls at rest or moving, isothermal walls at T_w, free-stream pressure everywhere
    X = disc.freestream_state()
    Xn = X.numpy()
    np.testing.assert_allclose(Xn[adi, 1:4], np.tile([0.3, 0.0, -0.1], (len(adi), 1)), rtol=1e-15)
    np.testing.assert_allclose(Xn[iso, 4], 1.2, rtol=1e-14)
    other = np.setdiff1d(np.arange(m.n_nodes), dirichlet)
    np.testing.assert_allclose(Xn[other, 0], 1 / GAMMA, rtol=1e-14)
    np.testing.assert_allclose(Xn[dirichlet], primitive_from_conservative(Ub[dirichlet]), rtol=1e-13)
    R = disc.residual(X).numpy()
    np.testing.assert_allclose(R[disc.wall_nodes, 1:4], 0.0, atol=1e-15)
    np.testing.assert_allclose(R[iso, 4], 0.0, atol=1e-14)
    # replaced rows are linear in the unknowns
    Xp = primitive_from_conservative(_smooth_state(m.coords))
    R = disc.residual(wp.array(Xp, dtype=vec6d, device=cpu_device)).numpy()
    np.testing.assert_allclose(R[adi, 1:4], Xp[adi, 1:4] - [0.3, 0.0, -0.1], rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(R[iso, 4], Xp[iso, 4] - 1.2, rtol=1e-13)
    np.testing.assert_allclose(R[dirichlet], Xp[dirichlet] - primitive_from_conservative(Ub[dirichlet]),
                               rtol=1e-12, atol=1e-14)
    # pressure and (adiabatic) temperature stay free
    assert np.all(disc.pseudo_time_mask.numpy()[disc.wall_nodes, 0] == 1)
    assert np.all(disc.pseudo_time_mask.numpy()[adi, 4] == 1)

