"""Tests of the implicit residual smoothing term (IRS)."""

import numpy as np
import pytest
import warp as wp
import warp.sparse as wps

from rans_warp.discretization.euler import EulerDiscretization, EulerSettings
from rans_warp.discretization.smoothing import ResidualSmoothing, element_length, element_stiffness
from rans_warp.mesh.generators import box_mesh
from rans_warp.mesh.mesh import CellType
from rans_warp.physics.gas import FreeStream
from rans_warp.solver.ptc import PTCSettings, solve_ptc
from rans_warp.types import mat66d, vec6d
from rans_warp.verification.euler_mms import euler_mms


@pytest.mark.parametrize("kind", ["tet", "pyramid", "prism", "hex"])
def test_element_stiffness_of_linear_fields(kind):
    """f^T K f = int |grad f|^2 = |g|^2 V for a linear f = g.x; constants are in the null space."""
    m = box_mesh(kind, 2, perturb=0.1, seed=3)
    g = np.array([0.3, -1.2, 0.7])
    for ct, conn in m.cells.items():
        K = element_stiffness(m.coords, conn, ct)
        np.testing.assert_allclose(K, np.transpose(K, (0, 2, 1)), atol=1e-14)
        np.testing.assert_allclose(K.sum(axis=2), 0.0, atol=1e-12)
        f = m.coords[conn] @ g
        e = np.einsum("ma,mab,mb->m", f, K, f)
        vol = np.einsum("ma,mab,mb->m", m.coords[conn][:, :, 0], K, m.coords[conn][:, :, 0])  # |e_x|^2 V
        np.testing.assert_allclose(e, g @ g * vol, rtol=1e-10)
        assert np.all(vol > 0)


def test_element_length():
    tet = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    np.testing.assert_allclose(element_length(tet, np.array([[0, 1, 2, 3]]), CellType.TET), [1 / np.sqrt(6)])
    m = box_mesh("hex", 1)  # one unit cube in the generator's node order
    h = element_length(m.coords * 2.0, m.cells[CellType.HEX], CellType.HEX)
    np.testing.assert_allclose(h, [2.0 * np.sqrt(2.0 / 3.0)])  # sum |grad N|^2 = 1.5 / 2^2


def _disc(device, variables="conservative"):
    m = box_mesh("mixed", 3, perturb=0.15, seed=3)
    ms = euler_mms()
    disc = EulerDiscretization(m, FreeStream(mach=0.5), {mk.name: "farfield" for mk in m.markers},
                               EulerSettings(shock_capturing=False, variables=variables), device=device)
    disc.set_boundary_state(ms.state(m.coords))
    disc.set_source(ms.source)
    return disc


@pytest.mark.parametrize("variables", ["conservative", "primitive"])
def test_matrix_matches_product(variables, cpu_device):
    disc = _disc(cpu_device, variables)
    n = disc.mesh.n_nodes
    rng = np.random.default_rng(0)
    U = disc.freestream_state()
    co = disc.coefficients(U)
    Tm = disc.time_matrix(U) if variables == "primitive" else None
    mask = wp.array((rng.uniform(size=(n, 6)) > 0.2).astype(float), dtype=vec6d, device=cpu_device)
    irs = ResidualSmoothing(disc, 3.0)
    A = disc.pattern.make_matrix(mat66d)
    A.values.zero_()
    irs.add_matrix(A, co.dt, 25.0, mask, Tm)
    x = wp.array(rng.normal(size=(n, 6)), dtype=vec6d, device=cpu_device)
    y = wps.bsr_mv(A, x, wp.zeros_like(x))
    z = wp.zeros_like(x)
    irs.apply(x, co.dt, 25.0, z, mask, Tm)
    np.testing.assert_allclose(z.numpy(), y.numpy(), rtol=1e-12, atol=1e-12 * np.abs(y.numpy()).max())
    assert np.abs(y.numpy()).max() > 0
    np.testing.assert_array_equal(y.numpy()[mask.numpy() == 0.0], 0.0)  # masked rows untouched
    # positive semi-definite in conservative unknowns, and it vanishes as CFL -> infinity
    if Tm is None:
        assert float(np.sum(x.numpy() * y.numpy())) > 0
    z2 = wp.zeros_like(x)
    irs.apply(x, co.dt, 2.5e6, z2, mask, Tm)
    np.testing.assert_allclose(z2.numpy(), 1e-5 * y.numpy(), rtol=1e-10, atol=1e-20)
    with pytest.raises(ValueError, match="coefficient"):
        ResidualSmoothing(disc, -1.0)


@pytest.mark.parametrize("controller", ["ser", "ahrabi"])
def test_irs_keeps_the_solution(controller, cpu_device):
    disc = _disc(cpu_device, "primitive")
    base = dict(controller=controller, rel_tol=1e-10, max_iterations=80, cfl_initial=1.0, cfl_beta=2.0)
    a = solve_ptc(disc, disc.freestream_state(), PTCSettings(**base))
    b = solve_ptc(disc, disc.freestream_state(), PTCSettings(**base, irs_coefficient=5.0))
    c = solve_ptc(disc, disc.freestream_state(), PTCSettings(**base, irs_coefficient=5.0, jfnk_below=np.inf))
    assert a.converged and b.converged and c.converged
    np.testing.assert_allclose(b.U.numpy(), a.U.numpy(), atol=1e-8)
    np.testing.assert_allclose(c.U.numpy(), a.U.numpy(), atol=1e-8)
