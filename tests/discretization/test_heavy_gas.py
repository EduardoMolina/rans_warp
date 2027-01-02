"""The discretizations in R-134a (ratio of specific heats 1.113): derivatives, moving meshes, partitions, and two gases in one process.

Most checks are those of :mod:`test_linearization`, :mod:`test_euler`, :mod:`test_navier_stokes`, :mod:`test_rans` and
:mod:`test_unsteady`, with another free stream. The comparisons are against finite differences, exact invariances or NumPy, so a
kernel that kept the constants of air fails them.
"""

import importlib.util
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import warp as wp
import warp.sparse as wps

from rans_warp.discretization.distributed import DistributedDiscretization, rans_factory
from rans_warp.discretization.euler import EulerSettings
from rans_warp.discretization.linearization import ResidualTape, exact_jacobian
from rans_warp.discretization.rans import RANSDiscretization
from rans_warp.discretization.unsteady import mass_matrix, residual_velocity_product, unsteady_residual
from rans_warp.mesh.generators import box_mesh
from rans_warp.mesh.partition import partition_mesh
from rans_warp.physics.gas import FLUIDS, GAMMA, kernel_gamma, primitive_to_conservative, use_gamma
from rans_warp.types import vec6d

R134A = FLUIDS["r134a"]


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _in_r134a(base):
    """The cases of test_linearization with the free stream, the viscosity and the state of R-134a."""
    base.FS = replace(base.FS, gamma=R134A.gamma)
    base.GAS = replace(base.GAS, prandtl=R134A.prandtl, sutherland_temperature=R134A.sutherland_temperature)
    base.primitive_to_conservative = lambda rho, vel, p, nut: primitive_to_conservative(rho, vel, 1.4 / R134A.gamma * p, nut, R134A.gamma)


air = _load("linearization_in_air", "test_linearization.py")
heavy = _load("linearization_in_r134a", "test_linearization.py")
_in_r134a(heavy)
moving = _load("unsteady_in_r134a", "test_unsteady.py")
_in_r134a(moving.base)

NAMES = ["euler-yzbeta", "euler-larsson", "euler-pressure-primitive", "ns", "ns-primitive-dirichlet", "rans-conservative",
         "rans-pressure-primitive", "rans-diffusive-wall", "rans-everything"]


@pytest.mark.parametrize("name", NAMES)
def test_transposed_products(name, device):
    """Assembled Jacobian, reverse mode and finite differences of the residual agree."""
    heavy.test_transposed_products(name, device)
    assert kernel_gamma() == R134A.gamma


@pytest.mark.parametrize("name", [n for n in NAMES if n in heavy.LOCAL_CASES])
def test_exact_jacobian(name, device):
    heavy.test_exact_jacobian(name, device)


@pytest.mark.parametrize("name", ["euler-pressure-primitive", "rans-pressure-primitive", "rans-everything"])
def test_moving_meshes(name, device):
    """Uniform flow on a deforming mesh, Galilean invariance, and the mass matrix."""
    moving.test_uniform_flow(name, device)
    moving.test_mass_matrix(name, device)


@pytest.mark.parametrize("name", ["euler-pressure-primitive", "rans-pressure-primitive"])
def test_moving_observer(name, device):
    moving.test_moving_observer(name, device)


def test_freestream_is_a_solution(device):
    """Zero residual of the uniform flow, and the strong conditions of an isothermal wall, with the energy of this gas."""
    m = box_mesh("mixed", 3, perturb=0.25, seed=5)
    settings = EulerSettings(sc_method="pressure", variables="primitive", viscous_strong_residual=False)
    disc = RANSDiscretization(m, heavy.FS, heavy.GAS, heavy.SAModel(), {mk.name: "farfield" for mk in m.markers}, settings, device=device)
    X = disc.freestream_state()
    np.testing.assert_allclose(X.numpy()[:, 0], 1.0 / R134A.gamma, rtol=1e-14)
    assert np.abs(disc.residual(X).numpy()).max() < 1e-14
    wall = heavy._disc("rans-conservative", device)
    U = wall.freestream_state().numpy()
    i = wall.wall_nodes[wall._strong_rows[wall.wall_nodes, 4] != 0]
    e = U[i, 4] / U[i, 0] - 0.5 * np.sum((U[i, 1:4] / U[i, :1])**2, axis=1)
    np.testing.assert_allclose(e, 1.2 / (R134A.gamma * (R134A.gamma - 1.0)), rtol=1e-12)


def test_partitioned(cpu_device):
    moving.test_partitioned(cpu_device)
    eq, model, st = heavy.CASES["rans-pressure-primitive"]
    m = box_mesh("mixed", 4, perturb=0.2, seed=3)
    kw = dict(freestream=heavy.FS, gas=heavy.GAS, turbulence=model, settings=EulerSettings(**st),
              bcs={mk.name: k for mk, k in zip(m.markers, heavy.WALL_BCS)}, wall_temperature=1.2)
    serial = RANSDiscretization(m, device=cpu_device, **kw)
    dist = DistributedDiscretization(partition_mesh(m, 3, overlap=2), rans_factory(m, cpu_device, **kw), [cpu_device])
    U = heavy._state(m.coords)
    R = serial.residual(serial.solver_state(U)).numpy()
    np.testing.assert_allclose(dist.residual(dist.solver_state(U)).numpy(), R, rtol=0, atol=1e-12 * np.abs(R).max())


def _operations(disc, U):
    """Everything a discretization computes with the gas; the gas of the kernels is chosen by the caller before each call."""
    X = disc.solver_state(U)
    w = wp.array(np.random.default_rng(3).normal(size=U.shape), dtype=vec6d, device=disc.device)
    v = np.random.default_rng(4).normal(size=(len(U), 3))
    c = disc.coefficients(X)
    tape = ResidualTape(disc, X)
    mapped = ResidualTape(disc, X, geometry=True)
    matvec = lambda A: wps.bsr_mv(A, w).numpy()  # noqa: E731
    ops = {
        "coefficients": lambda: np.concatenate([t.numpy().ravel() for t in disc.coefficients(X).tau.values()]),
        "residual": lambda: disc.residual(X).numpy(),
        "frozen residual": lambda: disc.residual(X, c).numpy(),
        "jacobian": lambda: matvec(disc.jacobian(X, c)),
        "exact jacobian": lambda: matvec(exact_jacobian(disc, X, c)),
        "tape": lambda: ResidualTape(disc, X).vjp(w).numpy(),
        "vjp": lambda: tape.vjp(w).numpy(),
        "mesh vjp": lambda: mapped.mesh_vjp(w)[0].numpy(),
        "unsteady residual": lambda: unsteady_residual(disc, X, w, v).numpy(),
        "velocity product": lambda: residual_velocity_product(disc, X, v),
        "mass matrix": lambda: matvec(mass_matrix(disc, X)),
    }
    if disc.time_matrix(X) is not None:
        ops["time matrix"] = lambda: disc.time_matrix(X).numpy()
    if isinstance(disc, RANSDiscretization):
        ops["eddy viscosity"] = lambda: disc.eddy_viscosity(X)
        ops["wall forces"] = lambda: np.concatenate([np.ravel(f) for f in disc.wall_forces(X)])
    return ops


@pytest.mark.parametrize("name", ["euler-pressure-primitive", "rans-pressure-primitive"])
def test_two_gases_in_one_process(name, cpu_device):
    """Each discretization selects its own gas: results do not depend on the kernels that were loaded before the call."""
    discs = {g: b._disc(name, cpu_device) for g, b in ((GAMMA, air), (R134A.gamma, heavy))}
    for g, base in ((GAMMA, air), (R134A.gamma, heavy)):
        other = R134A.gamma if g == GAMMA else GAMMA
        ops = _operations(discs[g], base._state(discs[g].mesh.coords))
        for key, op in ops.items():
            use_gamma(g)
            ref = op()
            use_gamma(other)
            np.testing.assert_array_equal(op(), ref, err_msg=f"{key}, gamma {g}")
            assert np.abs(ref).max() > 0
