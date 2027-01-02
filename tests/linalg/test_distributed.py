"""Tests of the partitioned (multi-device) code paths (milestone M7).

On the CPU every partition maps to the same device ("simulated ranks"); the
``multigpu`` tests place partitions on different GPUs.

* partitioners: every node owned once, balanced RCB, overlap layers, exchange lists;
* halo exchange restores halo values from their owners;
* partitioned residual and Jacobian-vector product equal the serial ones
  (Euler with one cell layer, Navier-Stokes and RANS with three);
* distributed FGMRES without preconditioner follows the serial iterations, and
  additive Schwarz with ILU(0) solves the system; with one partition it is
  the serial ILU(0).
"""

import numpy as np
import pytest
import warp as wp

from rans_warp.discretization.distributed import (
    DistributedDiscretization,
    global_wall_distance,
    rans_factory,
    required_overlap,
)
from rans_warp.discretization.euler import EulerDiscretization, EulerSettings
from rans_warp.discretization.navier_stokes import NavierStokesDiscretization
from rans_warp.discretization.rans import RANSDiscretization
from rans_warp.linalg.distributed import AdditiveSchwarz, DistributedLayout, distributed_fgmres, prefix_pattern
from rans_warp.linalg.krylov import fgmres
from rans_warp.linalg.precond import Preconditioner
from rans_warp.mesh.generators import box_mesh
from rans_warp.mesh.partition import partition_mesh, rcb_partition
from rans_warp.physics.gas import FreeStream, primitive_to_conservative
from rans_warp.physics.sa_neg import SAModel
from rans_warp.physics.viscous import ViscousGas
from rans_warp.types import vec6d

FS = FreeStream(mach=0.7, alpha=5.0, beta=3.0)
GAS = ViscousGas(reynolds=5.0)
VISCOUS_BCS = ["farfield", "supersonic_outflow", "no_slip_isothermal", "no_slip_adiabatic", "slip_wall",
               "pressure_outlet"]
EULER_BCS = ["farfield", "supersonic_outflow", "slip_wall", "slip_wall", "slip_wall", "farfield"]


def _state(x):
    rho = 1 + 0.2 * np.sin(3 * x[:, 0])
    vel = np.stack([0.7 + 0.4 * x[:, 1] ** 2, 0.1 * np.cos(2 * x[:, 2]), -0.3 * x[:, 0] * x[:, 1]], 1)
    p = (1 + 0.3 * x[:, 2] ** 2) / 1.4
    nut = 4.0 + 8.0 * (x[:, 1] - 0.4) + 3.0 * np.sin(2 * x[:, 0])
    return primitive_to_conservative(rho, vel, p, nut)


@pytest.fixture(scope="module")
def mesh():
    return box_mesh("mixed", 5, perturb=0.2, seed=3)


def _factories(mesh, kind, device):
    """Serial discretization and partition factory of one kind."""
    if kind == "euler":
        bcs = {mk.name: k for mk, k in zip(mesh.markers, EULER_BCS)}
        st = EulerSettings(shock_capturing=True)

        def make(m, dev):
            return EulerDiscretization(m, FS, bcs, st, device=dev)
    else:
        bcs = {mk.name: k for mk, k in zip(mesh.markers, VISCOUS_BCS)}
        if kind.startswith("rans"):
            # "rans-rc-qcr": the RC velocity Hessian (two-ring fits) and the QCR2000 stress
            sa = SAModel(rc=True, qcr2000=True) if kind == "rans-rc-qcr" else None
            serial = RANSDiscretization(mesh, FS, GAS, sa, bcs=bcs, wall_temperature=1.2, device=device)
            return serial, rans_factory(mesh, freestream=FS, gas=GAS, turbulence=sa, bcs=bcs, wall_temperature=1.2)

        def make(m, dev):
            return NavierStokesDiscretization(m, FS, GAS, bcs, wall_temperature=1.2, device=dev)
    return make(mesh, device), lambda part, dev: make(part.mesh, dev)


# ----------------------------------------------------------------------------
# partitioning
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("n_parts", [1, 2, 3, 5, 8])
def test_rcb_balance(n_parts):
    rng = np.random.default_rng(0)
    x = rng.random((1000, 3)) * [3.0, 1.0, 0.5]
    part = rcb_partition(x, n_parts)
    counts = np.bincount(part, minlength=n_parts)
    assert counts.sum() == 1000 and len(counts) == n_parts
    assert counts.max() - counts.min() <= 3


@pytest.mark.parametrize("n_parts", [2, 3, 7, 8])
def test_rcb_is_that_of_a_full_sort(n_parts):
    """Each cut takes the smallest coordinates, and among equal ones the lowest node numbers."""
    coords = np.random.default_rng(3).integers(0, 5, (400, 3)).astype(float)  # many equal coordinates
    expected = np.empty(len(coords), dtype=np.int32)

    def split(idx, k, first):
        if k == 1:
            expected[idx] = first
            return
        x = coords[idx]
        order = np.lexsort((idx, x[:, int(np.argmax(np.ptp(x, axis=0)))]))
        n_left = int(round(len(idx) * (k // 2) / k))
        split(idx[order[:n_left]], k // 2, first)
        split(idx[order[n_left:]], k - k // 2, first + k // 2)

    split(np.arange(len(coords)), n_parts, 0)
    np.testing.assert_array_equal(rcb_partition(coords, n_parts), expected)


@pytest.mark.parametrize("overlap", [1, 3])
def test_partition_structure(mesh, overlap):
    pm = partition_mesh(mesh, 4, overlap=overlap)
    owned = np.concatenate([p.global_nodes[: p.n_owned] for p in pm.parts])
    assert np.array_equal(np.sort(owned), np.arange(mesh.n_nodes))  # every node owned exactly once
    # node -> number of global cells around it
    count = np.zeros(mesh.n_nodes, dtype=int)
    for conn in mesh.cells.values():
        np.add.at(count, conn.ravel(), 1)
    for p in pm.parts:
        assert np.all(pm.owner[p.global_nodes[: p.n_owned]] == p.index)
        assert np.all(pm.owner[p.global_nodes[p.n_owned:]] != p.index)
        # nodes of level < overlap see all their cells
        local = np.zeros(p.n_local, dtype=int)
        for conn in p.mesh.cells.values():
            np.add.at(local, conn.ravel(), 1)
        full = p.n_up_to_level(overlap - 1)
        assert np.array_equal(local[:full], count[p.global_nodes[:full]])
        assert np.all(local[full:] <= count[p.global_nodes[full:]])
        assert p.mesh.n_nodes == p.n_local
        # local cells are the global cells
        for ct, conn in p.mesh.cells.items():
            assert np.array_equal(p.global_nodes[conn], mesh.cells[ct][p.global_cells[ct]])
        # exchange lists: same global nodes on both sides, sender owns them
        for q, ridx in p.recv.items():
            sidx = pm.parts[q].send[p.index]
            assert np.array_equal(p.global_nodes[ridx], pm.parts[q].global_nodes[sidx])
            assert np.all(sidx < pm.parts[q].n_owned)
        assert sum(len(r) for r in p.recv.values()) == p.n_halo
    # boundary faces of the local meshes are global boundary faces
    total = sum(p.mesh.n_boundary_faces for p in pm.parts)
    assert total >= mesh.n_boundary_faces
    assert [mk.name for mk in pm.parts[0].mesh.markers] == [mk.name for mk in mesh.markers]
    g = pm.gather(pm.scatter(mesh.coords))
    assert np.array_equal(g, mesh.coords)


def test_partition_rejects_bad_input(mesh):
    with pytest.raises(ValueError):
        partition_mesh(mesh, 2, overlap=0)
    with pytest.raises(ValueError):
        partition_mesh(mesh, 2, method="nope")
    with pytest.raises(ValueError):
        partition_mesh(mesh, 3, owner=np.zeros(mesh.n_nodes, dtype=np.int32))


def test_metis_partition(mesh):
    pytest.importorskip("pymetis")
    pm = partition_mesh(mesh, 3, overlap=1, method="metis")
    assert sorted(p.n_owned for p in pm.parts)[0] > 0


def test_halo_exchange(mesh, cpu_device):
    pm = partition_mesh(mesh, 4, overlap=2)
    layout = DistributedLayout(pm, [cpu_device])
    g = np.arange(mesh.n_nodes * 6, dtype=np.float64).reshape(-1, 6)
    v = layout.from_global(g)
    for p, a in zip(pm.parts, v.parts):  # spoil the halos
        h = a.numpy()
        h[p.n_owned:] = -1.0
        a.assign(h)
    v.exchange()
    for p, a in zip(pm.parts, v.parts):
        assert np.array_equal(a.numpy(), g[p.global_nodes])
    s = layout.from_global(np.arange(mesh.n_nodes, dtype=np.float64), dtype=wp.float64)
    for a in s.parts:
        a.zero_()
    for p, a in zip(pm.parts, s.parts):
        a.assign(np.where(np.arange(p.n_local) < p.n_owned, p.global_nodes, -1).astype(np.float64))
    s.exchange()
    for p, a in zip(pm.parts, s.parts):
        assert np.array_equal(a.numpy(), p.global_nodes.astype(np.float64))
    # global inner product over owned values only
    assert layout.inner(v, v) == pytest.approx(float(np.sum(g * g)), rel=1e-14)


# ----------------------------------------------------------------------------
# discretization
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["euler", "ns", "rans", "rans-rc-qcr"])
def test_residual_and_jacobian_match_serial(mesh, kind, cpu_device):
    serial, factory = _factories(mesh, kind, cpu_device)
    need = required_overlap(kind != "euler")
    pm = partition_mesh(mesh, 4, overlap=need)
    dd = DistributedDiscretization(pm, factory, [cpu_device])
    U0 = _state(mesh.coords)
    U = wp.array(U0, dtype=vec6d, device=cpu_device)
    R = serial.residual(U).numpy()
    X = dd.from_global(U0)
    Rd = dd.residual(X)
    scale = np.abs(R).max()
    assert np.abs(Rd.numpy() - R).max() <= 1e-13 * scale
    # halos hold the owners' residual
    for p, a in zip(pm.parts, Rd.parts):
        assert np.abs(a.numpy() - R[p.global_nodes]).max() <= 1e-13 * scale
    # Jacobian-vector product
    v0 = np.random.default_rng(1).standard_normal(U0.shape)
    J = serial.jacobian(U)
    y = wp.zeros_like(U)
    from warp.sparse import bsr_mv

    bsr_mv(J, wp.array(v0, dtype=vec6d, device=cpu_device), y)
    Jd = dd.jacobian(X)
    v = dd.from_global(v0)
    yd = dd.layout.zeros()
    Jd.matvec(v, yd, yd, 1.0, 0.0)
    ys = y.numpy()
    assert np.abs(yd.numpy() - ys).max() <= 1e-12 * np.abs(ys).max()


def test_wall_distance_and_overlap_check(mesh, cpu_device):
    bcs = {mk.name: k for mk, k in zip(mesh.markers, VISCOUS_BCS)}
    serial = RANSDiscretization(mesh, FS, GAS, bcs=bcs, device=cpu_device)
    assert np.allclose(global_wall_distance(mesh, bcs, cpu_device), serial.wall_distance)
    pm = partition_mesh(mesh, 2, overlap=1)
    with pytest.raises(ValueError, match="overlap"):
        DistributedDiscretization(pm, lambda part, dev: NavierStokesDiscretization(part.mesh, FS, GAS, bcs,
                                                                                   device=dev), [cpu_device])


def test_freestream_state_matches_serial(mesh, cpu_device):
    serial, factory = _factories(mesh, "ns", cpu_device)
    dd = DistributedDiscretization(partition_mesh(mesh, 3, overlap=3), factory, [cpu_device])
    assert np.array_equal(dd.freestream_state().numpy(), serial.freestream_state().numpy())


# ----------------------------------------------------------------------------
# linear solvers
# ----------------------------------------------------------------------------
def _system(mesh, device, n_parts, overlap=1):
    """A well-conditioned Euler Jacobian with a pseudo-time diagonal, serial and distributed."""
    serial, factory = _factories(mesh, "euler", device)
    pm = partition_mesh(mesh, n_parts, overlap=overlap)
    dd = DistributedDiscretization(pm, factory, [device])
    U0 = _state(mesh.coords)
    A = serial.jacobian(wp.array(U0, dtype=vec6d, device=device))
    Ad = dd.jacobian(dd.from_global(U0))
    # J + V/dt: the same diagonal shift on both sides
    vol = serial.volumes.numpy()
    shift = 20.0 * vol

    def add_diag(M, d, pattern):
        diag = pattern.diagonal_blocks().numpy()
        vals = M.values.numpy()
        vals[diag] += d[:, None, None] * np.eye(6)
        M.values.assign(vals)

    add_diag(A, shift, serial.pattern)
    for p, M, pat in zip(pm.parts, Ad.mats, dd.patterns):
        add_diag(M, shift[p.global_nodes], pat)
    b0 = np.random.default_rng(2).standard_normal((mesh.n_nodes, 6))
    return serial, dd, A, Ad, b0


@pytest.mark.parametrize("n_parts", [1, 3])
def test_fgmres_unpreconditioned_matches_serial(mesh, cpu_device, n_parts):
    serial, dd, A, Ad, b0 = _system(mesh, cpu_device, n_parts)
    b = wp.array(b0, dtype=vec6d, device=cpu_device)
    x = wp.zeros_like(b)
    r1 = fgmres(A, b, x, tol=1e-8, restart=20, maxiter=200)
    bd = dd.from_global(b0)
    xd = dd.layout.zeros()
    r2 = distributed_fgmres(Ad, bd, xd, tol=1e-8, restart=20, maxiter=200)
    assert r1.converged and r2.converged
    assert r2.iterations == r1.iterations
    assert np.abs(xd.numpy() - x.numpy()).max() <= 1e-9 * np.abs(x.numpy()).max()
    # the solution is consistent
    for p, a in zip(dd.pmesh.parts, xd.parts):
        assert np.array_equal(a.numpy(), xd.numpy()[p.global_nodes])


def test_schwarz_one_partition_is_serial_ilu(mesh, cpu_device):
    serial, dd, A, Ad, b0 = _system(mesh, cpu_device, 1)
    b = wp.array(b0, dtype=vec6d, device=cpu_device)
    x = wp.zeros_like(b)
    M = Preconditioner("ilu0", serial.pattern).update(A)
    r1 = fgmres(A, b, x, M=M, tol=1e-10, restart=20, maxiter=100)
    Md = AdditiveSchwarz("ilu0", dd.patterns, dd.layout).update(Ad)
    xd = dd.layout.zeros()
    r2 = distributed_fgmres(Ad, dd.from_global(b0), xd, M=Md, tol=1e-10, restart=20, maxiter=100)
    assert r2.iterations == r1.iterations
    assert np.abs(xd.numpy() - x.numpy()).max() <= 1e-12 * np.abs(x.numpy()).max()


@pytest.mark.parametrize("kind,overlap", [("ilu0", 0), ("ilu0", 1), ("block_jacobi_direct", 0), ("ilub", 1),
                                          ("line_gs", 0)])
def test_schwarz_solves(mesh, cpu_device, kind, overlap):
    serial, dd, A, Ad, b0 = _system(mesh, cpu_device, 4, overlap=2)
    xs = wp.zeros(mesh.n_nodes, dtype=vec6d, device=cpu_device)
    fgmres(A, wp.array(b0, dtype=vec6d, device=cpu_device), xs, tol=1e-12, restart=60, maxiter=600)
    Md = AdditiveSchwarz(kind, dd.patterns, dd.layout, overlap=overlap).update(Ad)
    xd = dd.layout.zeros()
    r = distributed_fgmres(Ad, dd.from_global(b0), xd, M=Md, tol=1e-10, restart=30, maxiter=300)
    assert r.converged
    assert np.abs(xd.numpy() - xs.numpy()).max() <= 1e-7 * np.abs(xs.numpy()).max()
    xu = dd.layout.zeros()
    ru = distributed_fgmres(Ad, dd.from_global(b0), xu, tol=1e-10, restart=30, maxiter=300)
    assert r.iterations < ru.iterations  # the preconditioner helps


def test_schwarz_dual_cfl_matrix_is_refreshed(mesh, cpu_device):
    # the storage of the staged second matrix is kept between updates; its values must follow the matrix
    serial, dd, A, Ad, b0 = _system(mesh, cpu_device, 3, overlap=2)
    P = _system(mesh, cpu_device, 3, overlap=2)[3]
    kept = AdditiveSchwarz("ilub", dd.patterns, dd.layout)
    b, out = dd.from_global(b0), []

    def apply(pre):
        z = dd.layout.zeros()
        pre.update(Ad, pre.stage(P)).matvec(b, z, z, 1.0, 0.0)
        out.append(z.numpy())

    apply(kept)
    for M in P.mats:
        M.values.assign(1.5 * M.values.numpy())
    apply(kept)
    apply(AdditiveSchwarz("ilub", dd.patterns, dd.layout))
    np.testing.assert_array_equal(out[1], out[2])
    assert np.abs(out[1] - out[0]).max() > 1e-3 * np.abs(out[0]).max()


def test_schwarz_overlap_reduces_iterations(mesh, cpu_device):
    serial, dd, A, Ad, b0 = _system(mesh, cpu_device, 4, overlap=2)
    its = []
    for k in (0, 2):
        Md = AdditiveSchwarz("ilu0", dd.patterns, dd.layout, overlap=k).update(Ad)
        xd = dd.layout.zeros()
        its.append(distributed_fgmres(Ad, dd.from_global(b0), xd, M=Md, tol=1e-10, restart=30, maxiter=300).iterations)
    assert its[1] <= its[0]


def test_prefix_pattern(mesh, cpu_device):
    serial, _ = _factories(mesh, "euler", cpu_device)
    pat = serial.pattern
    n = mesh.n_nodes // 2
    sub, blocks = prefix_pattern(pat, n)
    off, cols = pat.offsets.numpy(), pat.columns.numpy()
    soff, scols, sb = sub.offsets.numpy(), sub.columns.numpy(), blocks.numpy()
    for i in range(n):
        ref = [(c, k) for k, c in enumerate(cols[off[i]:off[i + 1]], start=off[i]) if c < n]
        got = list(zip(scols[soff[i]:soff[i + 1]], sb[soff[i]:soff[i + 1]]))
        assert got == ref


# ----------------------------------------------------------------------------
# several GPUs
# ----------------------------------------------------------------------------
@pytest.mark.multigpu
@pytest.mark.parametrize("kind", ["euler", "rans"])
def test_multigpu_matches_serial(mesh, kind):
    devices = wp.get_cuda_devices()
    serial, factory = _factories(mesh, kind, "cpu")
    pm = partition_mesh(mesh, 2 * len(devices), overlap=required_overlap(kind != "euler"))
    dd = DistributedDiscretization(pm, factory, devices)
    assert len({str(d) for d in dd.layout.devices}) == len(devices)
    U0 = _state(mesh.coords)
    R = serial.residual(wp.array(U0, dtype=vec6d, device="cpu")).numpy()
    Rd = dd.residual(dd.from_global(U0)).numpy()
    assert np.abs(Rd - R).max() <= 1e-12 * np.abs(R).max()
    serial_e, dde, A, Ad, b0 = _system(mesh, "cpu", 1)
    pm = partition_mesh(mesh, len(devices), overlap=1)
    dd = DistributedDiscretization(pm, lambda part, dev: _factories(part.mesh, "euler", dev)[0], devices)
    Ad = dd.jacobian(dd.from_global(U0))
    Md = AdditiveSchwarz("ilu0", dd.patterns, dd.layout, overlap=1).update(Ad)
    xd = dd.layout.zeros()
    r = distributed_fgmres(Ad, dd.from_global(b0), xd, M=Md, tol=1e-8, restart=30, maxiter=300)
    assert r.converged
