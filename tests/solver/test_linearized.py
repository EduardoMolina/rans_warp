"""Tests of the linear solves with the Jacobian and its transpose, without time term (milestone M11)."""

import numpy as np
import pytest
import warp as wp

from rans_warp.discretization.distributed import DistributedDiscretization, rans_factory
from rans_warp.discretization.euler import EulerSettings
from rans_warp.discretization.linearization import ResidualTape, exact_jacobian
from rans_warp.discretization.rans import RANSDiscretization
from rans_warp.mesh.generators import flat_plate_mesh
from rans_warp.mesh.ordering import rcm_order, renumber_nodes
from rans_warp.mesh.partition import partition_mesh
from rans_warp.physics.gas import FreeStream
from rans_warp.physics.viscous import ViscousGas
from rans_warp.solver.linearized import LinearizedSettings, LinearizedSolver
from rans_warp.solver.ptc import PTCSettings, solve_ptc
from rans_warp.types import vec6d

CASE = dict(freestream=FreeStream(mach=0.2), gas=ViscousGas(reynolds=5e6, reference_temperature=300.0),
            bcs={"outflow": "pressure_outlet", "top": "pressure_outlet"})
SETTINGS = dict(variables="primitive", sc_method="pressure", viscous_strong_residual=False)
SCALE = 1000.0


def _mesh():
    m = flat_plate_mesh("hex", (4, 10, 14), length=2.0, upstream=0.33, height=1.0, beta_x=2.0, first_spacing=5e-5)
    return renumber_nodes(m, rcm_order(m))


def _disc(mesh, device, **st):
    return RANSDiscretization(mesh, CASE["freestream"], CASE["gas"], None, CASE["bcs"],
                              EulerSettings(**{**SETTINGS, **st}), device=device)


@pytest.fixture(scope="module")
def plate(cpu_device):
    """Turbulent plate, its state after a residual drop of 1e-4 (away from the free stream) and right-hand sides."""
    mesh = _mesh()
    disc = _disc(mesh, cpu_device)
    st = PTCSettings(rel_tol=1e-4, max_iterations=80, preconditioner="iluk", cfl_initial=10.0, cfl_growth_min=1.2,
                     cfl_floor_above=1e-7, linear_tol=1e-3, linear_restart=80, turbulence_scale=SCALE, jfnk=False)
    r = solve_ptc(disc, disc.freestream_state(), st)
    assert r.converged
    rng = np.random.default_rng(0)
    A = exact_jacobian(disc, r.U)
    x = rng.normal(size=(mesh.n_nodes, 6)) * np.abs(r.U.numpy()).mean(axis=0)
    b = _mv(A, x)
    c = _tape_vjp(disc, r.U, rng.normal(size=x.shape) / np.abs(b).max(axis=0))
    return mesh, r.U.numpy(), b, c


def _mv(A, x):
    import warp.sparse as wps

    return wps.bsr_mv(A, wp.array(x, dtype=vec6d, device=A.device)).numpy()


def _tape_vjp(disc, U, w):
    return ResidualTape(disc, U).vjp(wp.array(w, dtype=vec6d, device=disc.device)).numpy()


def _norm(r, transposed):
    """Norm in which the solver measures residuals."""
    s = np.ones(6)
    s[5] = SCALE if transposed else 1.0 / SCALE
    return np.linalg.norm(r * s)


def test_solves(plate, device):
    """Both systems to 1e-10, checked with independent products; and the duality c.x = b.y."""
    mesh, U, b, c = plate
    disc = _disc(mesh, device)
    X, wb, wc = (wp.array(a, dtype=vec6d, device=device) for a in (U, b, c))
    s = LinearizedSolver(disc, X, LinearizedSettings(linear_tol=1e-10, turbulence_scale=SCALE))
    assert s.exact_matrix
    x, rx = s.solve(wb)
    y, ry = s.solve_transpose(wc)
    print("iterations", rx.iterations, ry.iterations)
    assert rx.converged and ry.converged
    np.testing.assert_array_equal(wb.numpy(), b)  # right-hand sides untouched
    assert _norm(b - _mv(exact_jacobian(disc, X), x.numpy()), False) < 2e-10 * _norm(b, False)
    assert _norm(c - _tape_vjp(disc, X, y.numpy()), True) < 2e-10 * _norm(c, True)
    d1, d2 = np.sum(c * x.numpy()), np.sum(b * y.numpy())
    assert abs(d1 - d2) < 1e-7 * abs(d1)
    # the solution as initial guess: nothing left to do
    assert s.solve(wb, x)[1].iterations == 0
    assert s.solve_transpose(wc, y)[1].iterations == 0


def test_fill_is_needed(plate, cpu_device):
    """ILU(1) takes fewer iterations than ILU(0); on finer grids ILU(0) stalls (docs/verification)."""
    mesh, U, b, _ = plate
    disc = _disc(mesh, cpu_device)
    X, wb = (wp.array(a, dtype=vec6d, device=cpu_device) for a in (U, b))
    its = []
    for k in (0, 1):
        _, r = LinearizedSolver(disc, X, LinearizedSettings(ilu_fill=k, turbulence_scale=SCALE,
                                                            linear_maxiter=400)).solve(wb)
        its.append(r.iterations if r.converged else 400)
    print("iterations with k = 0, 1:", its)
    assert its[1] < 0.75 * its[0]


@pytest.mark.parametrize("n_parts", [1, 3])
def test_partitioned(plate, cpu_device, n_parts):
    mesh, U, b, c = plate
    # tight: the error of single components is up to 1e5 times the residual (conditioning)
    st = LinearizedSettings(linear_tol=1e-12, turbulence_scale=SCALE)
    sdisc, X = _disc(mesh, cpu_device), wp.array(U, dtype=vec6d, device=cpu_device)
    serial = LinearizedSolver(sdisc, X, st)
    products = {"solve": lambda x: _mv(exact_jacobian(sdisc, X), x), "solve_transpose": lambda y: _tape_vjp(sdisc, X, y)}
    kw = dict(freestream=CASE["freestream"], gas=CASE["gas"], bcs=CASE["bcs"], settings=EulerSettings(**SETTINGS))
    disc = DistributedDiscretization(partition_mesh(mesh, n_parts, overlap=2), rans_factory(mesh, cpu_device, **kw),
                                     [cpu_device])
    part = LinearizedSolver(disc, disc.from_global(U), st)
    for name, rhs in (("solve", b), ("solve_transpose", c)):
        x0, r0 = getattr(serial, name)(wp.array(rhs, dtype=vec6d, device=cpu_device))
        x, r = getattr(part, name)(disc.from_global(rhs))
        print(n_parts, "partitions,", name, "iterations", r.iterations, "serial", r0.iterations)
        assert r.converged
        tr = name == "solve_transpose"
        x, x0 = x.numpy(), x0.numpy()
        assert _norm(rhs - products[name](x), tr) < 1e-11 * _norm(rhs, tr)  # serial products
        assert np.all(np.abs(x - x0).max(axis=0) < 1e-4 * np.abs(x0).max(axis=0))
        if n_parts == 1:
            assert r.iterations == r0.iterations


def test_transpose_needs_two_layers(plate, cpu_device):
    mesh, U, _, c = plate
    kw = dict(freestream=CASE["freestream"], gas=CASE["gas"], bcs=CASE["bcs"], settings=EulerSettings(**SETTINGS))
    disc = DistributedDiscretization(partition_mesh(mesh, 2, overlap=1), rans_factory(mesh, cpu_device, **kw),
                                     [cpu_device])
    with pytest.raises(ValueError, match="overlap >= 2"):
        LinearizedSolver(disc, disc.from_global(U)).solve_transpose(disc.from_global(c))


def test_wide_stencil(plate, cpu_device):
    """With the reconstructed viscous flux: transposed solves by reverse mode, no forward solves."""
    mesh, U, b, c = plate
    disc = _disc(mesh, cpu_device, viscous_strong_residual=True)
    X = wp.array(U, dtype=vec6d, device=cpu_device)
    s = LinearizedSolver(disc, X, LinearizedSettings(linear_tol=1e-9, turbulence_scale=SCALE))
    assert not s.exact_matrix
    y, r = s.solve_transpose(wp.array(c, dtype=vec6d, device=cpu_device))
    print("iterations", r.iterations)
    assert r.converged
    assert _norm(c - _tape_vjp(disc, X, y.numpy()), True) < 2e-9 * _norm(c, True)
    with pytest.raises(ValueError, match="viscous_strong_residual"):
        s.solve(wp.array(b, dtype=vec6d, device=cpu_device))


def test_settings_are_checked():
    for bad in (dict(preconditioner="nope"), dict(turbulence_scale=0.0), dict(ilu_fill=-1), dict(ilu_ordering="nope")):
        with pytest.raises(ValueError):
            LinearizedSettings(**bad)
    with pytest.raises(ValueError, match="ilu_fill"):
        PTCSettings(ilu_fill=-1)
