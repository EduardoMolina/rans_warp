"""Tests of the force and moment integration (milestone M6)."""

import numpy as np
import pytest
import warp as wp

from rans_warp.discretization.euler import EulerDiscretization
from rans_warp.mesh.generators import box_mesh
from rans_warp.physics.gas import GAMMA, FreeStream, primitive_to_conservative
from rans_warp.post.forces import ReferenceValues, force_coefficients, pressure_nodal_forces
from rans_warp.types import vec6d


@pytest.mark.parametrize("kind", ["hex", "tet", "prism"])
def test_pressure_force_on_planes(kind):
    m = box_mesh(kind, 3, lengths=(2.0, 1.0, 0.5))
    x = m.coords
    p = 1.0 + 0.3 * x[:, 0] + 0.2 * x[:, 1]  # linear: integrated exactly
    P = pressure_nodal_forces(m, p, 1.0, ["zmin"])
    # zmin: outward normal -z, area 2, mean of (p - 1) over [0,2]x[0,1] = 0.3 + 0.1
    np.testing.assert_allclose(P.sum(axis=0), [0.0, 0.0, -2.0 * 0.4], atol=1e-14)
    # a uniform excess pressure on the closed box gives no net force
    P = pressure_nodal_forces(m, np.full(m.n_nodes, 3.0), 1.0, [mk.name for mk in m.markers])
    np.testing.assert_allclose(P.sum(axis=0), 0.0, atol=1e-13)


def test_coefficients_axes_and_moment():
    m = box_mesh("hex", 2)
    alpha = 10.0
    fs = FreeStream(mach=0.5, alpha=alpha)
    disc = EulerDiscretization(m, fs, {mk.name: ("slip_wall" if mk.name == "zmin" else "farfield")
                                       for mk in m.markers})
    dp = 0.05
    U = primitive_to_conservative(np.ones(m.n_nodes), np.tile(fs.velocity, (m.n_nodes, 1)),
                                  np.full(m.n_nodes, 1.0 / GAMMA - dp))  # suction on the lower wall
    ref = ReferenceValues(area=2.0, length=0.5, moment_center=(0.25, 0.5, 0.0))
    c = force_coefficients(disc, wp.array(U, dtype=vec6d), ref)
    q = 0.5 * 0.5**2
    F = np.array([0.0, 0.0, dp * 1.0])  # (p - p_inf) n A = (-dp)(-z)(1)
    a = np.radians(alpha)
    assert c.CL == pytest.approx(F[2] * np.cos(a) / (q * 2.0))
    assert c.CD == pytest.approx(F[2] * np.sin(a) / (q * 2.0))
    assert c.CD_viscous == 0.0 and c.CY == pytest.approx(0.0, abs=1e-14)
    # the resultant acts at the center (0.5, 0.5, 0); arm 0.25 in x: M_y = z F_x - x F_z = -0.25 dp
    assert c.CM == pytest.approx(-0.25 * dp / (q * 2.0 * 0.5))
    with pytest.raises(ValueError):
        ReferenceValues(area=0.0)


def test_force_markers_skip_symmetry_planes():
    """Viscous runs integrate over the no-slip walls by default, not over slip walls (symmetry planes)."""
    from rans_warp.discretization.navier_stokes import NavierStokesDiscretization
    from rans_warp.physics.viscous import ViscousGas

    m = box_mesh("hex", 2)
    fs = FreeStream(mach=0.5)
    # a closed box of slip walls with one no-slip wall: the uniform static state is exact
    disc = NavierStokesDiscretization(m, fs, ViscousGas(reynolds=10.0),
                                      {mk.name: "no_slip_adiabatic" if mk.name == "zmin" else "slip_wall"
                                       for mk in m.markers})
    dp = 0.05
    U = primitive_to_conservative(np.ones(m.n_nodes), np.zeros((m.n_nodes, 3)),
                                  np.full(m.n_nodes, 1.0 / GAMMA - dp))
    U = wp.array(U, dtype=vec6d)
    q = 0.5 * 0.5**2
    c = force_coefficients(disc, U)  # zmin only: no side force from the ymin plane
    assert c.CL == pytest.approx(dp / q) and c.CY == pytest.approx(0.0, abs=1e-14)
    both = force_coefficients(disc, U, ReferenceValues(markers=["zmin", "ymin"]))
    assert both.CL == pytest.approx(dp / q) and abs(both.CY) == pytest.approx(dp / q)
    with pytest.raises(ValueError, match="not in the mesh"):
        force_coefficients(disc, U, ReferenceValues(markers=["wing"]))
    with pytest.raises(ValueError):
        ReferenceValues(markers="zmin")


@pytest.mark.parametrize("variables", ["conservative", "primitive"])
@pytest.mark.parametrize("n_parts", [1, 3])
def test_forces_from_the_surface_nodes(variables, n_parts, device):
    """The coefficients use the nodes of the force markers only; the integral over all nodes gives the same."""
    from rans_warp.discretization.distributed import DistributedDiscretization
    from rans_warp.discretization.euler import EulerSettings
    from rans_warp.discretization.navier_stokes import NavierStokesDiscretization
    from rans_warp.mesh.partition import partition_mesh
    from rans_warp.physics.viscous import ViscousGas

    m = box_mesh("mixed", (5, 4, 4), perturb=0.1)
    fs = FreeStream(mach=0.4, alpha=7.0)
    bcs = {mk.name: "no_slip_adiabatic" if mk.name in ("zmin", "ymin") else "farfield" for mk in m.markers}

    def build(mesh, dev):
        return NavierStokesDiscretization(mesh, fs, ViscousGas(reynolds=50.0), bcs, EulerSettings(variables=variables), device=dev)

    serial = build(m, device)
    disc = serial if n_parts == 1 else DistributedDiscretization(
        partition_mesh(m, n_parts), lambda part, dev: build(part.mesh, dev), [device])
    x = m.coords
    U = primitive_to_conservative(1.0 + 0.1 * np.sin(x[:, 0] + x[:, 1]), np.stack([0.3 * x[:, 2], 0.1 * x[:, 0], 0.05 * x[:, 1]], 1),
                                  1.0 / GAMMA + 0.05 * np.cos(x[:, 0] - x[:, 2]))
    ref = ReferenceValues(area=0.7, length=0.3, moment_center=(0.2, 0.1, 0.3), markers=["zmin"])
    c = force_coefficients(disc, disc.solver_state(U), ref)
    assert force_coefficients(disc, disc.solver_state(U), ref).as_dict() == c.as_dict()  # the surface is kept
    p = (GAMMA - 1.0) * (U[:, 4] - 0.5 * np.sum(U[:, 1:4] ** 2, axis=1) / U[:, 0])
    Fp = pressure_nodal_forces(m, p, fs.pressure, ["zmin"], serial.settings.degree)
    _, visc, _ = serial.wall_forces(serial.solver_state(U))
    Fv = np.zeros_like(Fp)
    Fv[serial.wall_nodes] = visc
    Fv[np.setdiff1d(np.arange(m.n_nodes), m.boundary_nodes(["zmin"]))] = 0.0  # ymin is a wall too, but not asked for
    F = Fp + Fv
    assert np.abs(Fv).sum() > 1e-4
    np.testing.assert_allclose(c.force, F.sum(axis=0), rtol=1e-11, atol=1e-14)
    np.testing.assert_allclose(c.moment, np.cross(x - np.array([0.2, 0.1, 0.3]), F).sum(axis=0), rtol=1e-11, atol=1e-14)


def test_nodal_sampler(device):
    """Only the asked rows come to the host, in the order they were asked for."""
    from types import SimpleNamespace

    X = np.random.default_rng(0).normal(size=(50, 6))
    nodes = np.array([3, 49, 0, 17])
    sample = EulerDiscretization.nodal_sampler(SimpleNamespace(device=device), nodes)
    np.testing.assert_array_equal(sample(wp.array(X, dtype=vec6d, device=device)), X[nodes])
