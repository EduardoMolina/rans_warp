"""Wall function of the SA model as a boundary condition (``BCKind.WALL_FUNCTION``).

* the terms equal the law of the wall evaluated in NumPy, times the nodal areas;
* the assembled Jacobian equals finite differences for every cell type and both sets of unknowns;
* only :math:`\\tilde\\nu = 0` is a strong condition, and no-slip walls win at shared nodes;
* a converged flow: the wall reactions are the modeled friction, on one and several partitions.

Reverse mode, the exact Jacobian and the mesh derivatives are covered by the ``rans-wall-function`` cases of
``test_linearization.py`` and ``test_mesh_derivatives.py``, total gradients by ``tests/solver/test_adjoint.py``.
"""

import numpy as np
import pytest

from rans_warp.discretization.distributed import DistributedDiscretization, global_wall_distance, rans_factory
from rans_warp.discretization.euler import BCKind, EulerDiscretization, EulerSettings
from rans_warp.discretization.navier_stokes import NavierStokesDiscretization
from rans_warp.discretization.rans import RANSDiscretization
from rans_warp.discretization.unsteady import mass_matrix, unsteady_residual
from rans_warp.mesh.elements import FaceType
from rans_warp.mesh.generators import box_mesh, flat_plate_mesh
from rans_warp.mesh.partition import partition_mesh
from rans_warp.mesh.reference import reference_face
from rans_warp.physics.gas import FreeStream, primitive_to_conservative
from rans_warp.physics.sa_neg import SAModel
from rans_warp.physics.viscous import ViscousGas
from rans_warp.physics.wall_function import sa_y_plus_numpy
from rans_warp.solver.ptc import PTCSettings, solve_ptc

from test_euler import _dense_jacobian, _fd_jacobian

FS = FreeStream(mach=0.7, alpha=5.0, beta=3.0)
GAS = ViscousGas(reynolds=2.0e4)
VARIABLES = ["conservative", "primitive"]
NO_SHOCK = dict(shock_capturing=False)
WALL_VELOCITY = {"zmin": (0.2, -0.1, 0.0)}


def _state(x):
    rho = 1 + 0.2 * np.sin(3 * x[:, 0])
    vel = np.stack([0.7 + 0.4 * x[:, 1] ** 2, 0.1 * np.cos(2 * x[:, 2]), -0.3 * x[:, 0] * x[:, 1]], 1)
    return primitive_to_conservative(rho, vel, (1 + 0.3 * x[:, 2] ** 2) / 1.4, 4.0 + 3.0 * np.sin(2 * x[:, 0]))


def _box(kind, device, variables="conservative", second="wall_function"):
    """Box with the walls ymin and zmin, which share an edge; zmin moves. Both have a wall function by default."""
    m = box_mesh(kind, 2, perturb=0.2, seed=3)
    bcs = {"xmin": "farfield", "xmax": "supersonic_outflow", "ymin": "wall_function", "ymax": "slip_wall", "zmin": second,
           "cap" if kind == "mixed" else "zmax": "pressure_outlet"}
    return RANSDiscretization(m, FS, GAS, SAModel(), bcs, EulerSettings(variables=variables, **NO_SHOCK),
                              wall_velocity=WALL_VELOCITY, device=device)


@pytest.mark.parametrize("variables", VARIABLES)
@pytest.mark.parametrize("kind", ["tet", "hex", "prism", "pyramid", "mixed"])
def test_jacobian_matches_finite_differences(kind, variables, device):
    disc = _box(kind, device, variables)
    X = disc.solver_state(_state(disc.mesh.coords))
    coeffs = disc.coefficients(X)
    J = _dense_jacobian(disc.jacobian(X, coeffs), disc.mesh.n_nodes)
    Jfd = _fd_jacobian(disc, X.numpy(), coeffs, h=1e-6)
    scale = np.abs(Jfd).max()
    assert np.abs(J - Jfd).max() < 1e-7 * scale
    # the friction alone, row by row: it is small next to the convective blocks
    model, disc._wall_functions = disc._wall_functions, None
    J0 = _dense_jacobian(disc.jacobian(X, coeffs), disc.mesh.n_nodes)
    F0 = _fd_jacobian(disc, X.numpy(), coeffs, h=1e-6)
    disc._wall_functions = model
    D, Dfd = J - J0, Jfd - F0
    for r in range(1, 5):
        assert np.abs(Dfd[r::6]).max() > 0.0
        assert np.abs(D[r::6] - Dfd[r::6]).max() < 1e-5 * np.abs(Dfd[r::6]).max() + 1e-9 * scale


@pytest.mark.parametrize("variables", VARIABLES)
def test_friction_is_the_law_of_the_wall(variables, device):
    """Uniform flow along an unperturbed wall: the terms of the residual against the NumPy reference."""
    n, u, w, T, nut = 4, np.array([0.5, 0.0, 0.2]), np.array([0.1, 0.0, 0.0]), 1.1, 5.0
    m = box_mesh("hex", n)
    names = [mk.name for mk in m.markers]
    bcs = {k: "wall_function" if k == "ymin" else "farfield" for k in names}
    gas = ViscousGas(reynolds=1.0e5, sutherland_temperature=110.4, reference_temperature=300.0)
    disc = RANSDiscretization(m, FS, gas, SAModel(), bcs, EulerSettings(variables=variables, **NO_SHOCK),
                              wall_velocity={"ymin": w}, device=device)
    p = 1.05 / 1.4
    U = primitive_to_conservative(np.full(m.n_nodes, 1.4 * p / T), np.tile(u, (m.n_nodes, 1)), np.full(m.n_nodes, p),
                                  np.full(m.n_nodes, nut))
    X = disc.solver_state(U)
    d = disc.residual(X).numpy() - disc.residual(X, strong=False).numpy()

    ut = u - w
    s, h = np.linalg.norm(ut), 1.0 / n
    Tw = T + 0.5 * 0.4 * 0.9 * s**2  # recovery factor Pr_t
    S = gas.sutherland_temperature / gas.reference_temperature
    mu = disc.c_mu * Tw**1.5 * (1 + S) / (Tw + S)
    z = np.sqrt(1 - T / Tw)
    us, rho_w = s * np.arcsin(z) / z, 1.4 * p / Tw
    yp = sa_y_plus_numpy(rho_w * us * h / mu)
    u_tau = yp * mu / (rho_w * h)
    tau = rho_w * u_tau**2 * ut / s
    assert 100.0 < yp < 2000.0

    _, _, area = disc.wall_forces(X)
    assert area.sum() == pytest.approx(1.0)
    nodes = disc.wall_function_nodes
    np.testing.assert_array_equal(nodes, m.boundary_nodes(["ymin"]))
    np.testing.assert_allclose(d[nodes, 1:4], area[:, None] * tau, rtol=1e-11, atol=1e-16)
    np.testing.assert_allclose(d[nodes, 4], area * (tau @ w), rtol=1e-11)
    np.testing.assert_array_equal(d[nodes, 0], 0.0)
    np.testing.assert_allclose(disc.wall_y_plus(X), yp, rtol=1e-12)
    d[nodes] = 0.0
    np.testing.assert_array_equal(d, 0.0)


def _surface_mass(m, faces):
    """Mass matrix of the shape functions on some quadrilaterals."""
    ref, M = reference_face(FaceType.QUAD, 2), np.zeros((m.n_nodes, m.n_nodes))
    for f in faces:
        ds, dt = (np.einsum("qa,ai->qi", ref.dN[:, :, c], m.coords[f]) for c in (0, 1))
        w = ref.weights * np.linalg.norm(np.cross(ds, dt), axis=1)
        M[np.ix_(f, f)] += np.einsum("q,qa,qb->ab", w, ref.N, ref.N)
    return M


def test_viscous_sublayer_limit(cpu_device):
    """In the sublayer the friction is the surface integral of mu u / h, interpolated from node to node.

    The velocities off the wall are random: an average over the face would hide their variation along the wall.
    """
    m = box_mesh("hex", 4)
    bcs = {mk.name: "wall_function" if mk.name == "ymin" else "farfield" for mk in m.markers}
    disc = RANSDiscretization(m, FreeStream(mach=0.01), ViscousGas(reynolds=1.0), SAModel(), bcs, device=cpu_device)
    x = m.coords
    u = np.random.default_rng(3).uniform(-0.01, 0.01, (m.n_nodes, 3)) * [1.0, 0.0, 1.0]
    X = disc.solver_state(primitive_to_conservative(np.ones(m.n_nodes), u, np.full(m.n_nodes, 1 / 1.4), np.zeros(m.n_nodes)))
    d = (disc.residual(X).numpy() - disc.residual(X, strong=False).numpy())[:, 1:4]
    wall = disc.wall_function_nodes
    above = np.array([np.argmin(np.linalg.norm(x - x[i] - [0.0, 0.25, 0.0], axis=1)) for i in wall])
    tau = np.zeros((m.n_nodes, 3))
    tau[wall] = disc.c_mu * u[above] / 0.25
    mass = _surface_mass(m, m.faces[FaceType.QUAD][m.face_markers[FaceType.QUAD] == m.marker_index("ymin")])
    np.testing.assert_allclose(d[wall], (mass @ tau)[wall], rtol=0, atol=2e-4 * np.abs(mass @ tau).max())
    y = np.sqrt(np.linalg.norm(u[above], axis=1) * 0.25 / disc.c_mu)  # y+ = sqrt(Re_h)
    np.testing.assert_allclose(disc.wall_y_plus(X), y, rtol=2e-4)
    assert 0.0 < y.min() and y.max() < 1.0


def test_wall_conditions(cpu_device):
    """The velocity of wall-function nodes is an unknown; no-slip walls win at shared nodes."""
    disc = _box("mixed", cpu_device, second="no_slip_adiabatic")
    m = disc.mesh
    modeled, fixed = m.boundary_nodes(["ymin"]), m.boundary_nodes(["zmin"])
    assert len(np.intersect1d(modeled, fixed)) > 0
    np.testing.assert_array_equal(disc.wall_function_nodes, np.setdiff1d(modeled, fixed))
    np.testing.assert_array_equal(disc.wall_nodes, np.union1d(modeled, fixed))
    assert disc.wall_markers == ["ymin", "zmin"]
    assert np.all(disc.wall_distance[disc.wall_nodes] == 0.0)
    mask = disc.pseudo_time_mask.numpy()
    np.testing.assert_array_equal(mask[disc.wall_function_nodes], np.tile([1, 1, 1, 1, 1, 0], (len(disc.wall_function_nodes), 1)))
    U = disc.freestream_state().numpy()
    np.testing.assert_allclose(U[disc.wall_function_nodes, :5], np.tile(disc.U_inf[:5], (len(disc.wall_function_nodes), 1)))
    assert np.all(U[disc.wall_nodes, 5] == 0.0)
    R = disc.residual(disc.solver_state(_state(m.coords))).numpy()
    np.testing.assert_allclose(R[modeled, 5], _state(m.coords)[modeled, 5])
    # without faces of a wall function nothing is added
    plain = RANSDiscretization(m, FS, GAS, bcs={mk.name: "farfield" for mk in m.markers}, device=cpu_device)
    assert plain._wall_functions is None and len(plain.wall_function_nodes) == 0
    assert len(plain.wall_y_plus(plain.freestream_state())) == 0


def test_reduced_wall_energy_skips_wall_functions(cpu_device):
    """``wall_energy = "diffusive"`` drops the convection of energy along no-slip walls only: here the fluid slips."""
    m = box_mesh("mixed", 2, perturb=0.2, seed=3)
    bcs = {mk.name: "wall_function" if mk.name == "ymin" else "farfield" for mk in m.markers}
    R = []
    for energy in ("full", "diffusive"):
        st = EulerSettings(wall_energy=energy, variables="primitive", viscous_strong_residual=False, sc_method="pressure")
        disc = RANSDiscretization(m, FS, GAS, bcs=bcs, settings=st, device=cpu_device)
        R.append(disc.residual(disc.solver_state(_state(m.coords))).numpy())
    np.testing.assert_array_equal(*R)


def test_rejections(cpu_device):
    m = box_mesh("hex", 2)
    bcs = {mk.name: "wall_function" if mk.name == "ymin" else "farfield" for mk in m.markers}
    with pytest.raises(ValueError, match="RANS"):
        EulerDiscretization(m, FS, bcs, device=cpu_device)
    with pytest.raises(ValueError, match="RANS"):
        NavierStokesDiscretization(m, FS, GAS, bcs, device=cpu_device)
    disc = RANSDiscretization(m, FS, GAS, bcs=bcs, device=cpu_device)
    assert disc.bc_kinds["ymin"] is BCKind.WALL_FUNCTION
    for evaluate in (unsteady_residual, mass_matrix):  # time integration and the frequency domain
        with pytest.raises(ValueError, match="wall function"):
            evaluate(disc, disc.freestream_state())


def test_partitions(cpu_device):
    """Residual, Jacobian, wall distance, forces and y+ of partitions equal the serial ones."""
    serial = _box("mixed", cpu_device, "primitive")
    m = serial.mesh
    kw = dict(freestream=FS, gas=GAS, turbulence=SAModel(), bcs=serial.bc_kinds, settings=serial.settings,
              wall_velocity=WALL_VELOCITY)
    np.testing.assert_array_equal(global_wall_distance(m, serial.bc_kinds, cpu_device), serial.wall_distance)
    disc = DistributedDiscretization(partition_mesh(m, 3, overlap=3), rans_factory(m, **kw), [cpu_device])
    np.testing.assert_array_equal(disc.wall_function_nodes, serial.wall_function_nodes)
    U = _state(m.coords)
    Xs, Xd = serial.solver_state(U), disc.solver_state(U)
    Rs, Rd = serial.residual(Xs).numpy(), disc.residual(Xd).numpy()
    np.testing.assert_allclose(Rd, Rs, rtol=0, atol=1e-13 * np.abs(Rs).max())
    np.testing.assert_allclose(disc.wall_y_plus(Xd), serial.wall_y_plus(Xs), rtol=1e-13)
    for a, b in zip(disc.wall_forces(Xd), serial.wall_forces(Xs)):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-13 * np.abs(b).max())
    v = np.random.default_rng(2).normal(size=(m.n_nodes, 6))
    ref = _dense_jacobian(serial.jacobian(Xs), m.n_nodes) @ v.ravel()
    x, y, z = disc.from_global(v), disc.from_global(np.zeros_like(v)), disc.from_global(np.zeros_like(v))
    disc.jacobian(Xd).matvec(x, y, z, 1.0, 0.0)
    np.testing.assert_allclose(z.numpy().ravel(), ref, rtol=0, atol=1e-12 * np.abs(ref).max())


@pytest.mark.parametrize("variables", VARIABLES)
def test_converged_plate(variables, cpu_device):
    """Newton's method converges to round-off, and the wall reactions are then the modeled friction."""
    m = flat_plate_mesh("hex", (4, 8, 15), length=2.0, upstream=0.33, height=1.0, beta_x=2.0, first_spacing=5e-4)
    disc = RANSDiscretization(m, FreeStream(mach=0.2), ViscousGas(reynolds=5.0e6),
                              bcs={"plate": "wall_function", "outflow": "pressure_outlet", "top": "pressure_outlet"},
                              settings=EulerSettings(variables=variables, **NO_SHOCK), device=cpu_device)
    st = PTCSettings(rel_tol=1e-10, max_iterations=120, preconditioner="iluk", cfl_growth_min=1.2, linear_tol=1e-4,
                     jfnk=False, turbulence_scale=1000.0)
    res = solve_ptc(disc, disc.freestream_state(), st)
    assert res.converged
    weak = disc.residual(res.U, strong=False).numpy()[disc.wall_function_nodes, 1:4]
    friction = disc.residual(res.U).numpy()[disc.wall_function_nodes, 1:4] - weak
    _, viscous, area = disc.wall_forces(res.U)
    np.testing.assert_allclose(viscous, friction, rtol=0, atol=1e-7 * np.abs(friction).max())
    cf = viscous[:, 0] / area / (0.5 * 0.2**2)
    y = disc.wall_y_plus(res.U)
    x = m.coords[disc.wall_function_nodes, 0]
    print(f"{variables}: {len(res.history)} steps, y+ {y.min():.0f}-{y.max():.0f}, cf(1.0) {np.interp(1.0, x[:9], cf[:9]):.5f}")
    assert 50.0 < np.median(y) < 200.0
    assert np.all(cf > 0.0)
