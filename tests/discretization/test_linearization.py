"""Derivative tests of the exact transposed linearization (milestone M11).

Reverse mode through a Warp kernel can be silently wrong (developer guide,
*Warp usage*), so every residual kernel is covered here:

* with frozen coefficients, :math:`J^T w` equals the transpose of the
  assembled (hand-derived) Jacobian to round-off, entry by entry;
* with the coefficients differentiated, :math:`w \\cdot J v` from
  :math:`J^T w` equals finite differences of the full residual, for every
  stabilization, shock-capturing, viscous and turbulence option;
* the assembled exact Jacobian equals the reverse-mode products entry by entry,
  serial and partitioned.
"""

import numpy as np
import pytest
import warp as wp
import warp.sparse as wps

from rans_warp.discretization.distributed import DistributedDiscretization, rans_factory
from rans_warp.discretization.euler import EulerDiscretization, EulerSettings
from rans_warp.discretization.linearization import ResidualTape, exact_jacobian
from rans_warp.discretization.navier_stokes import NavierStokesDiscretization
from rans_warp.discretization.rans import RANSDiscretization
from rans_warp.mesh.generators import box_mesh
from rans_warp.mesh.partition import partition_mesh
from rans_warp.physics.gas import FreeStream, primitive_to_conservative
from rans_warp.physics.sa_neg import SAModel
from rans_warp.physics.viscous import ViscousGas
from rans_warp.types import vec6d

FS = FreeStream(mach=0.7, alpha=5.0, beta=3.0)
GAS = ViscousGas(reynolds=5.0)
GAS_WALL_FUNCTION = ViscousGas(reynolds=2.0e4)  # y+ of about 100 on the grids below
EULER_BCS = ["farfield", "supersonic_outflow", "supersonic_inflow", "slip_wall", "slip_wall", "pressure_outlet"]
WALL_BCS = ["farfield", "supersonic_outflow", "no_slip_isothermal", "no_slip_adiabatic", "slip_wall",
            "pressure_outlet"]
WALL_FUNCTION_BCS = [k.replace("no_slip_adiabatic", "wall_function") for k in WALL_BCS]

# name: (equations, SA model, settings); nut_offset 0.5 gives both signs of the SA variable
CASES = {
    "euler": ("euler", None, dict(shock_capturing=False)),
    "euler-galerkin": ("euler", None, dict(shock_capturing=False, stabilization="galerkin")),
    "euler-yzbeta": ("euler", None, dict(sc_method="yzbeta")),
    "euler-larsson": ("euler", None, dict(sc_method="larsson")),
    "euler-pressure-primitive": ("euler", None, dict(sc_method="pressure", variables="primitive")),
    "ns": ("ns", None, dict(shock_capturing=False)),
    "ns-primitive-dirichlet": ("ns-dirichlet", None, dict(shock_capturing=False, variables="primitive")),
    "rans-conservative": ("rans", SAModel(), dict(shock_capturing=False)),
    "rans-pressure-primitive": ("rans", SAModel(), dict(sc_method="pressure", variables="primitive",
                                                        viscous_strong_residual=False)),
    "rans-rc-qcr2000": ("rans", SAModel(rc=True, qcr2000=True), dict(shock_capturing=False, variables="primitive",
                                                                     viscous_strong_residual=False)),
    "ns-yzbeta": ("ns", None, dict(sc_method="yzbeta", viscous_strong_residual=False)),
    "rans-larsson": ("rans", SAModel(ft2=False), dict(sc_method="larsson", viscous_strong_residual=False)),
    "ns-diffusive-wall": ("ns", None, dict(sc_method="pressure", viscous_strong_residual=False, wall_energy="diffusive")),
    "rans-diffusive-wall": ("rans", SAModel(), dict(sc_method="pressure", variables="primitive",
                                                    viscous_strong_residual=False, wall_energy="diffusive")),
    "rans-wall-function": ("rans-wall-function", SAModel(), dict(shock_capturing=False)),
    "rans-wall-function-primitive": ("rans-wall-function", SAModel(), dict(sc_method="pressure", variables="primitive",
                                                                           viscous_strong_residual=False)),
    "rans-everything": ("rans", SAModel(rc=True, qcr2000=True), dict(sc_method="pressure", variables="primitive")),
}


def _state(x):
    """Smooth state with gradients in every direction, compression in x and both signs of nu_tilde."""
    rho = 1 + 0.2 * np.sin(3 * x[:, 0] + 0.7 * x[:, 1] - 0.4 * x[:, 2])
    vel = np.stack([0.9 - 0.5 * x[:, 0] + 0.2 * x[:, 1] ** 2, 0.1 * np.cos(2 * x[:, 2]) + 0.05 * x[:, 0],
                    -0.2 * x[:, 0] * x[:, 1]], 1)
    p = (1 + 0.8 * x[:, 0] + 0.3 * x[:, 2] ** 2 + 0.1 * x[:, 1]) / 1.4
    nut = 0.5 + 8.0 * (x[:, 1] - 0.4) + 3.0 * np.sin(2 * x[:, 0])
    return primitive_to_conservative(rho, vel, p, nut)


def _disc(name, device, mesh=None):
    eq, model, st = CASES[name]
    m = mesh or box_mesh("mixed", 2, perturb=0.2, seed=3)
    settings = EulerSettings(**st)
    kinds = EULER_BCS if eq == "euler" else WALL_BCS
    if eq == "ns-dirichlet":
        kinds = ["dirichlet", *WALL_BCS[1:]]
    if eq == "rans-wall-function":
        kinds = WALL_FUNCTION_BCS
    bcs = {mk.name: k for mk, k in zip(m.markers, kinds)}
    if eq == "euler":
        return EulerDiscretization(m, FS, bcs, settings, device)
    walls = dict(wall_temperature=1.2, wall_velocity={m.markers[3].name: (0.3, 0.0, -0.1)}, device=device)
    if eq.startswith("rans"):
        return RANSDiscretization(m, FS, GAS if eq == "rans" else GAS_WALL_FUNCTION, model, bcs, settings, **walls)
    return NavierStokesDiscretization(m, FS, GAS, bcs, settings, **walls)


def _directions(disc, X0, coeffs):
    """Random direction v, central difference J v and a random w scaled so that every equation counts."""
    rng = np.random.default_rng(4)
    v = rng.normal(size=X0.shape) * np.abs(X0).mean(axis=0)
    h = 1e-5
    Rp, Rm = (disc.residual(wp.array(X0 + s * h * v, dtype=vec6d, device=disc.device), coeffs).numpy()
              for s in (1, -1))
    Jv = (Rp - Rm) / (2 * h)
    w = rng.normal(size=X0.shape) / np.sqrt(np.mean(Jv**2, axis=0) + 1e-30)
    if np.abs(Jv[:, 5]).max() < 1e-12:  # laminar: passive sixth equation
        w[:, 5] = 0.0
    return v, Jv, w


@pytest.mark.parametrize("name", CASES)
def test_transposed_products(name, device):
    disc = _disc(name, device)
    X = disc.solver_state(_state(disc.mesh.coords))
    X0 = X.numpy()
    coeffs = disc.coefficients(X)
    if disc.settings.shock_capturing:  # the case must exercise the shock-capturing term
        assert sum(int((nu.numpy() > 0).sum()) for nu in coeffs.nu.values()) > 0

    # frozen coefficients: the transpose of the assembled Jacobian, entry by entry
    A = disc.jacobian(X, coeffs)
    v, _, w = _directions(disc, X0, coeffs)
    ww = wp.array(w, dtype=vec6d, device=device)
    ref = wps.bsr_mv(A, ww, transpose=True).numpy()
    got = ResidualTape(disc, X, frozen=True).vjp(ww).numpy()
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-11 * np.abs(ref).max())

    # coefficients differentiated: finite differences of the full residual
    v, Jv, w = _directions(disc, X0, None)
    tape = ResidualTape(disc, X)
    R = disc.residual(X).numpy()
    # on a GPU two evaluations differ by round-off: the contributions of the cells are added in any order
    np.testing.assert_allclose(tape.residual.numpy(), R, rtol=0, atol=0 if device.is_cpu else 1e-13 * np.abs(R).max())
    g = tape.vjp(wp.array(w, dtype=vec6d, device=device)).numpy()
    scale = np.linalg.norm(w) * np.linalg.norm(Jv * (w != 0)) / np.sqrt(w.size)
    lhs, rhs = np.sum(g * v), np.sum(w * Jv)
    print(f"{name}: J^T w . v = {lhs:.12e}, w . J v (FD) = {rhs:.12e}, difference/scale {abs(lhs - rhs) / scale:.1e}")
    assert abs(lhs - rhs) < 1e-7 * scale
    # differentiating the coefficients matters (except without stabilization and shock capturing)
    if disc.settings.stabilization == "supg":
        assert np.abs(g - wps.bsr_mv(A, wp.array(w, dtype=vec6d, device=device), transpose=True).numpy()).max() > (
            1e-4 * np.abs(g).max())


#: cases whose coefficients depend on the nodes of the cell only
LOCAL_CASES = [n for n, (eq, model, st) in CASES.items()
               if eq == "euler" or (not st.get("viscous_strong_residual", True) and not (model and model.rc))]


def test_local_cases():
    assert set(CASES) - set(LOCAL_CASES) == {"ns", "ns-primitive-dirichlet", "rans-conservative", "rans-rc-qcr2000",
                                             "rans-wall-function", "rans-everything"}


def _column_scaled_error(A, tape, seed=0):
    """Largest difference of J^T w between matrix and tape, one residual equation at a time, relative per unknown."""
    n = tape.residual.shape[0]
    rng, err = np.random.default_rng(seed), 0.0
    for r in range(6):
        w = np.zeros((n, 6))
        w[:, r] = rng.normal(size=n)
        ww = wp.array(w, dtype=vec6d, device=tape.residual.device)
        ref, got = tape.vjp(ww).numpy(), wps.bsr_mv(A, ww, transpose=True).numpy()
        err = max(err, (np.abs(got - ref).max(axis=0) / (np.abs(ref).max(axis=0) + 1e-300)).max())
    return err


@pytest.mark.parametrize("name", LOCAL_CASES)
def test_exact_jacobian(name, device):
    disc = _disc(name, device)
    X = disc.solver_state(_state(disc.mesh.coords))
    tape = ResidualTape(disc, X)
    A = exact_jacobian(disc, X)
    err, frozen = _column_scaled_error(A, tape), _column_scaled_error(disc.jacobian(X), tape)
    print(f"{name}: exact Jacobian {err:.1e}, frozen Jacobian {frozen:.1e} (relative to J^T w)")
    assert err < 1e-12
    if disc.settings.stabilization == "supg":
        assert frozen > 1e-2
    # overwriting an existing matrix gives the same values
    B = exact_jacobian(disc, X, disc.coefficients(X), out=disc.jacobian(X))
    np.testing.assert_allclose(B.values.numpy(), A.values.numpy(), rtol=0, atol=1e-13 * np.abs(A.values.numpy()).max())


@pytest.mark.parametrize("name", ["euler-pressure-primitive", "rans-pressure-primitive", "rans-diffusive-wall",
                                  "rans-wall-function-primitive"])
def test_exact_jacobian_partitioned(name, cpu_device):
    """Partitioned products J v equal the serial ones, with one cell layer of overlap."""
    serial = _disc(name, cpu_device)
    m = serial.mesh
    eq, model, st = CASES[name]
    bcs = serial.bc_kinds
    if eq == "euler":
        def factory(part, dev):
            return EulerDiscretization(part.mesh, FS, bcs, EulerSettings(**st), dev)
    else:
        factory = rans_factory(m, freestream=FS, gas=serial.gas, turbulence=model, bcs=bcs, settings=EulerSettings(**st),
                               wall_temperature=1.2, wall_velocity={m.markers[3].name: (0.3, 0.0, -0.1)})
    disc = DistributedDiscretization(partition_mesh(m, 3, overlap=1), factory, [cpu_device] * 3)
    U, v = _state(m.coords), np.random.default_rng(2).normal(size=(m.n_nodes, 6))
    ref = wps.bsr_mv(exact_jacobian(serial, serial.solver_state(U)), wp.array(v, dtype=vec6d, device=cpu_device)).numpy()
    x = disc.from_global(v)
    y = disc.from_global(np.zeros_like(v))
    z = disc.from_global(np.zeros_like(v))
    exact_jacobian(disc, disc.solver_state(U)).matvec(x, y, z, 1.0, 0.0)
    np.testing.assert_allclose(z.numpy(), ref, rtol=0, atol=1e-12 * np.abs(ref).max())


@pytest.mark.parametrize("name, match", [("ns", "viscous_strong_residual"), ("rans-rc-qcr2000", "RC")])
def test_exact_jacobian_rejects_wide_stencils(name, match, cpu_device):
    disc = _disc(name, cpu_device)
    with pytest.raises(ValueError, match=match):
        exact_jacobian(disc, disc.freestream_state())


def test_products_are_repeatable_and_linear(cpu_device):
    disc = _disc("euler-pressure-primitive", cpu_device)
    X = disc.solver_state(_state(disc.mesh.coords))
    tape = ResidualTape(disc, X)
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(2, disc.mesh.n_nodes, 6))
    arr = lambda z: wp.array(z, dtype=vec6d, device=cpu_device)  # noqa: E731
    wa = arr(a)
    ga = tape.vjp(wa).numpy()
    np.testing.assert_array_equal(wa.numpy(), a)
    gb = tape.vjp(arr(b)).numpy()
    np.testing.assert_allclose(tape.vjp(arr(2 * a - b)).numpy(), 2 * ga - gb, atol=1e-12 * np.abs(ga).max())
    out = tape.vjp(wa, out=wa)  # in place
    assert out is wa
    # bitwise on the CPU; a GPU adds the contributions of the cells in any order
    np.testing.assert_allclose(out.numpy(), ga, rtol=0.0, atol=0.0 if cpu_device.is_cpu else 1e-12 * np.abs(ga).max())
    # recording leaves no gradient arrays behind in later evaluations
    assert not disc.residual(X).requires_grad
    assert not any(t.requires_grad for t in disc.coefficients(X).tau.values())


def test_rejects_other_discretizations():
    with pytest.raises(TypeError, match="single-device"):
        ResidualTape(object(), None)
    with pytest.raises(TypeError, match="flow discretization"):
        exact_jacobian(object(), None)


def test_mesh_vjp_needs_the_geometry(cpu_device):
    disc = _disc("euler", cpu_device)
    X = disc.freestream_state()
    with pytest.raises(ValueError, match="geometry=True"):
        ResidualTape(disc, X).mesh_vjp(X)
