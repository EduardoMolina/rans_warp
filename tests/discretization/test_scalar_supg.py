"""Tests of the scalar SUPG prototype (milestone M2).

* the assembled matrix equals the one warp.fem builds from the same
  integrand on pure tetrahedral and hexahedral meshes;
* linear fields are reproduced exactly (patch test) on every cell type;
* SUPG removes the Galerkin oscillations of an unresolved boundary layer.
"""

import numpy as np
import pytest
import warp as wp
import warp.fem as fem

from rans_warp.discretization.scalar_supg import AdvectionDiffusion, ScalarSUPG
from rans_warp.linalg.bsr_tools import csr_to_scipy
from rans_warp.mesh.elements import CellType
from rans_warp.mesh.generators import box_mesh

KINDS = ["tet", "hex", "prism", "pyramid", "mixed"]
VELOCITY = (1.0, 0.6, 0.3)


@fem.integrand
def _supg_form(
    s: fem.Sample,
    u: fem.Field,
    v: fem.Field,
    adv: wp.vec3d,
    kappa: wp.float64,
    tau: wp.array(dtype=wp.float64),
):
    gu = fem.grad(u, s)
    gv = fem.grad(v, s)
    adv_u = wp.dot(adv, gu)
    return v(s) * adv_u + kappa * wp.dot(gv, gu) + tau[s.element_index] * wp.dot(adv, gv) * adv_u


@fem.integrand
def _supg_rhs(s: fem.Sample, domain: fem.Domain, v: fem.Field, adv: wp.vec3d, tau: wp.array(dtype=wp.float64)):
    x = fem.position(domain, s)
    f = wp.sin(x[0]) + x[1] * x[2]
    return (v(s) + tau[s.element_index] * wp.dot(adv, fem.grad(v, s))) * f


def _source(x):
    return np.sin(x[:, 0]) + x[:, 1] * x[:, 2]


def _warp_fem_geometry(mesh, ct, device):
    pos = wp.array(mesh.coords, dtype=wp.vec3d, device=device)
    idx = wp.array(mesh.cells[ct], dtype=int, device=device)
    return fem.Tetmesh(idx, pos) if ct == CellType.TET else fem.Hexmesh(idx, pos)


@pytest.mark.parametrize("kind", ["tet", "hex"])
def test_matrix_and_rhs_match_warp_fem(kind, device):
    ct = CellType.TET if kind == "tet" else CellType.HEX
    m = box_mesh(kind, (3, 3, 2), lengths=(1.5, 1.0, 0.8), perturb=0.2, seed=5)
    problem = AdvectionDiffusion(velocity=VELOCITY, diffusivity=0.07)
    solver = ScalarSUPG(m, problem, device)
    tau = solver.tau()
    ours = csr_to_scipy(solver.assemble_matrix(tau)).toarray()
    rhs = solver.assemble_rhs(solver.source_at_quadrature(_source), tau).numpy()

    with wp.ScopedDevice(device):
        geo = _warp_fem_geometry(m, ct, device)
        space = fem.make_polynomial_space(geo, degree=1, dtype=wp.float64)
        trial, test = fem.make_trial(space), fem.make_test(space)
        # 2x2x2 Gauss on hexes is the rule we use; on tets both rules integrate the
        # (polynomial) integrands exactly
        quad = fem.RegularQuadrature(fem.Cells(geo), order=2)
        values = {"adv": wp.vec3d(*VELOCITY), "kappa": wp.float64(0.07), "tau": tau[ct]}
        A_fem = fem.integrate(_supg_form, fields={"u": trial, "v": test}, values=values, quadrature=quad,
                              output_dtype=wp.float64)
        b_fem = fem.integrate(_supg_rhs, fields={"v": test}, values={"adv": values["adv"], "tau": tau[ct]},
                              quadrature=fem.RegularQuadrature(fem.Cells(geo), order=4), output_dtype=wp.float64)
    A_ref = csr_to_scipy(A_fem).toarray()
    scale = np.abs(A_ref).max()
    np.testing.assert_allclose(ours, A_ref, rtol=0.0, atol=1e-13 * scale)
    # the source is not polynomial: both quadratures converge to the same value
    np.testing.assert_allclose(rhs, b_fem.numpy(), rtol=0.0, atol=5e-3 * np.abs(b_fem.numpy()).max())


def test_tau_one_dimensional_limit(cpu_device):
    # uniform hexes, a = (1,0,0), no diffusion: tau = h / (2|a|)
    m = box_mesh("hex", 4)
    solver = ScalarSUPG(m, AdvectionDiffusion(velocity=(2.0, 0.0, 0.0)), cpu_device)
    tau = solver.tau()[CellType.HEX].numpy()
    np.testing.assert_allclose(tau, 0.25 / (2.0 * 2.0), rtol=1e-14)


def test_galerkin_tau_is_zero(cpu_device):
    solver = ScalarSUPG(box_mesh("mixed", 2), AdvectionDiffusion(stabilization="galerkin"), cpu_device)
    for t in solver.tau().values():
        assert not np.any(t.numpy())


@pytest.mark.parametrize("stabilization", ["supg", "galerkin"])
@pytest.mark.parametrize("kind", KINDS)
def test_linear_patch_test(kind, stabilization, cpu_device):
    m = box_mesh(kind, 3, perturb=0.2, seed=1)
    problem = AdvectionDiffusion(velocity=VELOCITY, diffusivity=0.05, stabilization=stabilization)
    grad = np.array([1.0, -2.0, 0.5])

    def exact(x):
        return 0.3 + x @ grad

    u, info = ScalarSUPG(m, problem, cpu_device).solve(exact, lambda x: np.full(len(x), grad @ VELOCITY))
    assert info.converged
    np.testing.assert_allclose(u, exact(m.coords), atol=1e-11)


@pytest.mark.parametrize("kind", KINDS)
def test_matrix_rows_sum_to_zero(kind, cpu_device):
    # constants are in the kernel of every term (before boundary conditions)
    m = box_mesh(kind, 3, perturb=0.2, seed=3)
    A = csr_to_scipy(ScalarSUPG(m, AdvectionDiffusion(velocity=VELOCITY, diffusivity=0.1), cpu_device).assemble_matrix())
    np.testing.assert_allclose(A @ np.ones(m.n_nodes), 0.0, atol=1e-14 * abs(A).max())


def test_pure_diffusion_matrix_is_symmetric_positive(cpu_device):
    m = box_mesh("mixed", 3, perturb=0.2, seed=4)
    A = csr_to_scipy(ScalarSUPG(m, AdvectionDiffusion(velocity=(0, 0, 0), diffusivity=1.0), cpu_device).assemble_matrix())
    A = A.toarray()
    np.testing.assert_allclose(A, A.T, atol=1e-14)
    eig = np.linalg.eigvalsh(A)
    assert eig[0] > -1e-12  # positive semi-definite, kernel = constants
    assert eig[1] > 1e-6


def _boundary_layer(x, kappa):
    # exact solution of u' = kappa u'' on (0, 1), u(0) = 0, u(1) = 1, overflow-free
    e = np.exp(-1.0 / kappa)
    return (np.exp((x[:, 0] - 1.0) / kappa) - e) / (1.0 - e)


def test_supg_removes_boundary_layer_oscillations(cpu_device):
    kappa = 1e-3  # cell Peclet number h|a| / (2 kappa) = 62.5 on the 8^3 mesh
    m = box_mesh("hex", 8)
    sols = {}
    for stab in ("galerkin", "supg"):
        problem = AdvectionDiffusion(velocity=(1.0, 0.0, 0.0), diffusivity=kappa, stabilization=stab)
        u, info = ScalarSUPG(m, problem, cpu_device).solve(lambda x: _boundary_layer(x, kappa))
        assert info.converged
        sols[stab] = u
    interior = (m.coords[:, 0] > 1e-12) & (m.coords[:, 0] < 1 - 1e-12)
    # Galerkin: the well-known node-to-node oscillations, of order one
    assert np.ptp(sols["galerkin"][interior]) > 0.5
    # SUPG: monotone and close to the (almost zero) exact upstream solution
    assert np.all(sols["supg"] > -1e-3)
    assert np.all(sols["supg"] < 1 + 1e-12)
    assert np.abs(sols["supg"][interior & (m.coords[:, 0] < 0.8)]).max() < 1e-3


def test_problem_validation():
    with pytest.raises(ValueError, match="stabilization"):
        AdvectionDiffusion(stabilization="gls")
    with pytest.raises(ValueError, match="non-negative"):
        AdvectionDiffusion(diffusivity=-1.0)


def test_solve_with_subset_of_markers(cpu_device):
    # Dirichlet on the inflow faces only; pure diffusion problem with u = x on all
    # faces gives u = x, a Neumann (natural) zero flux is consistent on y/z faces
    m = box_mesh("hex", 3)
    problem = AdvectionDiffusion(velocity=(0.0, 0.0, 0.0), diffusivity=1.0)
    u, info = ScalarSUPG(m, problem, cpu_device).solve(lambda x: x[:, 0], markers=["xmin", "xmax"])
    assert info.converged
    np.testing.assert_allclose(u, m.coords[:, 0], atol=1e-12)
