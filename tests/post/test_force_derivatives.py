"""Derivatives of the force coefficients with respect to the flow state (M11) and the node positions (M13)."""

from dataclasses import replace

import numpy as np
import pytest
import warp as wp

from rans_warp.discretization.distributed import DistributedDiscretization, rans_factory, required_overlap
from rans_warp.discretization.euler import EulerDiscretization, EulerSettings
from rans_warp.discretization.navier_stokes import NavierStokesDiscretization
from rans_warp.discretization.rans import RANSDiscretization
from rans_warp.mesh.generators import box_mesh, map_mesh
from rans_warp.mesh.partition import partition_mesh
from rans_warp.physics.gas import FreeStream, primitive_to_conservative
from rans_warp.physics.sa_neg import SAModel
from rans_warp.physics.viscous import ViscousGas
from rans_warp.post.forces import (
    COEFFICIENTS, ReferenceValues, force_coefficients, force_derivatives, force_mesh_derivatives,
)
from rans_warp.types import vec6d

FS = FreeStream(mach=0.7, alpha=5.0, beta=3.0)
GAS = ViscousGas(reynolds=5.0)
GAS_WALL_FUNCTION = ViscousGas(reynolds=2.0e4)
REF = ReferenceValues(area=0.7, length=0.4, moment_center=(0.25, 0.1, -0.2))
KINDS = ["farfield", "supersonic_outflow", "no_slip_isothermal", "no_slip_adiabatic", "slip_wall", "pressure_outlet"]

# name: (SA model, settings); "euler" has no no-slip walls, "ns" no SA model
CASES = {
    "euler-conservative": (None, dict(sc_method="pressure")),
    "euler-primitive": (None, dict(shock_capturing=False, variables="primitive")),
    "ns-conservative": (None, dict(sc_method="yzbeta")),
    "ns-primitive": (None, dict(shock_capturing=False, variables="primitive", viscous_strong_residual=False)),
    "rans-pressure-primitive": (SAModel(), dict(sc_method="pressure", variables="primitive",
                                                viscous_strong_residual=False)),
    "rans-larsson": (SAModel(ft2=False), dict(sc_method="larsson", viscous_strong_residual=False)),
    "rans-wall-function": (SAModel(), dict(sc_method="pressure", variables="primitive", viscous_strong_residual=False)),
    "rans-everything": (SAModel(rc=True, qcr2000=True), dict(sc_method="pressure", variables="primitive")),
}


def _state(x):
    """Smooth state with gradients in every direction and both signs of nu_tilde."""
    rho = 1 + 0.2 * np.sin(3 * x[:, 0] + 0.7 * x[:, 1] - 0.4 * x[:, 2])
    vel = np.stack([0.9 - 0.5 * x[:, 0] + 0.2 * x[:, 1] ** 2, 0.1 * np.cos(2 * x[:, 2]) + 0.05 * x[:, 0],
                    -0.2 * x[:, 0] * x[:, 1]], 1)
    p = (1 + 0.8 * x[:, 0] + 0.3 * x[:, 2] ** 2 + 0.1 * x[:, 1]) / 1.4
    return primitive_to_conservative(rho, vel, p, 0.5 + 8.0 * (x[:, 1] - 0.4) + 3.0 * np.sin(2 * x[:, 0]))


def _setup(name, mesh=None):
    m = mesh or box_mesh("mixed", 2, perturb=0.2, seed=3)
    kinds = [k.replace("no_slip_isothermal", "slip_wall").replace("no_slip_adiabatic", "slip_wall")
             for k in KINDS] if name.startswith("euler") else KINDS
    if name == "rans-wall-function":
        kinds = [k.replace("no_slip_adiabatic", "wall_function") for k in KINDS]
    return m, {mk.name: k for mk, k in zip(m.markers, kinds)}


def _disc(name, device, mesh=None):
    m, bcs = _setup(name, mesh)
    model, st = CASES[name]
    if name.startswith("euler"):
        return EulerDiscretization(m, FS, bcs, EulerSettings(**st), device)
    walls = dict(wall_temperature=1.2, wall_velocity={m.markers[3].name: (0.3, 0.0, -0.1)}, device=device)
    if model is None:
        return NavierStokesDiscretization(m, FS, GAS, bcs, EulerSettings(**st), **walls)
    return RANSDiscretization(m, FS, GAS_WALL_FUNCTION if name == "rans-wall-function" else GAS, model, bcs,
                              EulerSettings(**st), **walls)


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("markers", ["default", "one wall and one other"])
def test_finite_differences(name, markers, device):
    """Every coefficient, one random direction per unknown."""
    disc = _disc(name, device)
    mk = None if markers == "default" else [disc.mesh.markers[3].name, disc.mesh.markers[5].name]
    X = disc.solver_state(_state(disc.mesh.coords))
    X0, before = X.numpy(), X.numpy().copy()
    g = force_derivatives(disc, X, REF, mk, COEFFICIENTS)
    np.testing.assert_array_equal(X.numpy(), before)
    assert set(g) == set(COEFFICIENTS)
    rng, h, worst = np.random.default_rng(1), 1e-5, 0.0
    for c in range(6):
        v = np.zeros_like(X0)
        v[:, c] = rng.normal(size=len(v)) * np.abs(X0[:, c]).mean()
        cp, cm = (force_coefficients(disc, wp.array(X0 + s * h * v, dtype=vec6d, device=device), REF, mk).as_dict()
                  for s in (1, -1))
        fd = {k: (cp[k] - cm[k]) / (2 * h) for k in COEFFICIENTS}
        for k in COEFFICIENTS:
            # many derivatives are exactly zero (pressure forces and primitive velocities, for example):
            # the differences then hold their round-off, about 1e-16 / h
            err = max(abs(np.sum(g[k] * v) - fd[k]) - 5e-10, 0.0)
            worst = max(worst, err / (np.linalg.norm(g[k] * v) + 1e-300))
    print(f"{name}, {markers}: {worst:.1e}")
    assert worst < 1e-7
    for k in ("CL", "CD"):
        np.testing.assert_allclose(g[k], g[k + "_pressure"] + g[k + "_viscous"], rtol=0, atol=1e-13 * np.abs(g[k]).max())
        # the viscous part is there, and only with viscous walls
        assert (np.abs(g[k + "_viscous"]).max() > 1e-3 * np.abs(g[k]).max()) == (not name.startswith("euler"))


@pytest.mark.parametrize("name", ["rans-pressure-primitive", "rans-everything"])
@pytest.mark.parametrize("n_parts", [1, 4])
def test_partitioned(name, n_parts, cpu_device):
    serial = _disc(name, cpu_device)
    m, bcs = _setup(name)
    model, st = CASES[name]
    U = _state(m.coords)
    ref = force_derivatives(serial, serial.solver_state(U), REF, coefficients=COEFFICIENTS)
    factory = rans_factory(m, freestream=FS, gas=GAS, turbulence=model, bcs=bcs, settings=EulerSettings(**st),
                           wall_temperature=1.2, wall_velocity={m.markers[3].name: (0.3, 0.0, -0.1)})
    overlap = required_overlap(True, st.get("viscous_strong_residual", True))
    disc = DistributedDiscretization(partition_mesh(m, n_parts, overlap=overlap), factory, [cpu_device])
    got = force_derivatives(disc, disc.solver_state(U), REF, coefficients=COEFFICIENTS)
    for k in COEFFICIENTS:
        np.testing.assert_allclose(got[k], ref[k], rtol=0, atol=1e-12 * np.abs(ref[k]).max())


def test_arguments(cpu_device):
    disc = _disc("ns-primitive", cpu_device)
    X = disc.solver_state(_state(disc.mesh.coords))
    assert set(force_derivatives(disc, X)) == {"CL", "CD", "CM"}
    with pytest.raises(ValueError, match="unknown coefficients"):
        force_derivatives(disc, X, coefficients=["CL", "CN"])
    with pytest.raises(ValueError, match="not in the mesh"):
        force_derivatives(disc, X, markers=["wing"])


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("markers", ["default", "one wall and one other"])
def test_node_positions(name, markers, device):
    """Partial derivatives in the node positions at a fixed state, against discretizations of moved meshes."""
    # stretched: no node is equally far from two walls, where the wall distance has a kink
    mesh = map_mesh(box_mesh("mixed", 2, perturb=0.2, seed=3), lambda x: x * [1.13, 1.0, 1.0])
    disc = _disc(name, device, mesh)
    mk = None if markers == "default" else [mesh.markers[3].name, mesh.markers[5].name]
    U = _state(mesh.coords)
    g = force_mesh_derivatives(disc, disc.solver_state(U), REF, mk, COEFFICIENTS)
    dx, h = 0.1 * np.random.default_rng(1).normal(size=mesh.coords.shape), 1e-6
    C = []
    for s in (h, -h):
        d = _disc(name, device, replace(mesh, coords=mesh.coords + s * dx))
        C.append(force_coefficients(d, d.solver_state(U), REF, mk).as_dict())
    err = {k: abs(np.sum(g[k] * dx) - (C[0][k] - C[1][k]) / (2 * h)) for k in COEFFICIENTS}
    worst = max(max(err[k] - 5e-9, 0.0) / (np.linalg.norm(g[k] * dx) + 1e-300) for k in COEFFICIENTS)
    print(f"{name}, {markers}: {worst:.1e}")
    assert worst < 1e-7
    for k in ("CL", "CD"):
        np.testing.assert_allclose(g[k], g[k + "_pressure"] + g[k + "_viscous"], rtol=0, atol=1e-13 * np.abs(g[k]).max())
