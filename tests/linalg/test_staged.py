"""Matrices built in the storage of the factors (:mod:`rans_warp.linalg.precond.staged`).

* staging a matrix, changing it and factoring it gives bitwise the operator of
  the same matrix built separately, for every kind, serial and additive Schwarz;
* the kinds that factor in place allocate no matrix for it;
* a staged matrix is factored once, and only the last one.
"""

import numpy as np
import pytest
import warp as wp

from rans_warp.discretization.distributed import DistributedDiscretization
from rans_warp.discretization.euler import EulerDiscretization
from rans_warp.linalg.distributed import AdditiveSchwarz
from rans_warp.linalg.precond import KINDS, Preconditioner
from rans_warp.mesh.connectivity import SparsityPattern
from rans_warp.mesh.generators import box_mesh
from rans_warp.mesh.partition import partition_mesh
from rans_warp.physics.gas import FreeStream
from rans_warp.types import mat66d, vec6d

IN_PLACE = ("ilu0", "iluk", "ilub")


@pytest.fixture(scope="module")
def mesh():
    return box_mesh("mixed", 4, perturb=0.2, seed=3)


def _euler(mesh, device):
    return EulerDiscretization(mesh, FreeStream(mach=0.5, alpha=3.0), {m.name: "farfield" for m in mesh.markers},
                               device=device)


def _state(mesh):
    U = np.tile(np.asarray(FreeStream(mach=0.5, alpha=3.0).state), (mesh.n_nodes, 1))
    U[:, 0] *= 1.0 + 0.05 * np.sin(5.0 * mesh.coords[:, 0])
    return U


def _count_matrices(monkeypatch):
    made = []
    make = SparsityPattern.make_matrix

    def counted(self, block_type):
        made.append(self.n_rows)
        return make(self, block_type)

    monkeypatch.setattr(SparsityPattern, "make_matrix", counted)
    return made


def _same_pattern(pattern, values):
    M = pattern.make_matrix(mat66d)
    M.values.assign(values)
    return M


def _shift_diagonal(values, diag, shift):
    """Add ``shift`` to the diagonal blocks of a (staged) matrix through its diagonal index."""
    v = values.numpy()
    v[diag.numpy()] += shift * np.eye(6)
    values.assign(v)


def _apply(op, b):
    z = wp.zeros_like(b)
    op.matvec(b, z, z, 1.0, 0.0)
    return z.numpy()


@pytest.mark.parametrize("kind", [k for k in KINDS if k != "none"])
def test_staged_matrix_is_the_separate_matrix(mesh, device, kind):
    disc = _euler(mesh, device)
    U = wp.array(_state(mesh), dtype=vec6d, device=device)
    J = disc.jacobian(U)
    pat = disc.pattern
    rng = np.random.default_rng(1)
    b = wp.array(rng.normal(size=(mesh.n_nodes, 6)), dtype=vec6d, device=device)
    B = _same_pattern(pat, 1e-3 * rng.normal(size=(pat.nnz, 6, 6)))
    new = lambda: Preconditioner(kind, pat, coords=mesh.coords, ilub_sweeps=1)  # noqa: E731

    pre = new()
    for shift in (3.0, 5.0):  # the second one overwrites the factors of the first
        P = _same_pattern(pat, J.values.numpy())
        P.values.assign(P.values.numpy() + 0.5 * B.values.numpy())
        _shift_diagonal(P.values, pat.diagonal_blocks(), shift)
        S = pre.stage(J)
        assert S.n_rows == mesh.n_nodes
        S.add(B, 0.5)
        _shift_diagonal(S.values, S.diag, shift)
        # one ILUB sweep does not use the system matrix
        np.testing.assert_array_equal(_apply(pre.update(J, S), b), _apply(new().update(P), b))


@pytest.mark.parametrize("overlap", [0, 1])
@pytest.mark.parametrize("kind", [k for k in KINDS if k != "none"])
def test_staged_subdomain_matrices(mesh, cpu_device, kind, overlap):
    dd = DistributedDiscretization(partition_mesh(mesh, 3, overlap=2), lambda p, dev: _euler(p.mesh, dev), [cpu_device])
    U = dd.from_global(_state(mesh))
    J, P = dd.jacobian(U), dd.jacobian(U)
    for M, Mj, pat in zip(P.mats, J.mats, dd.patterns):
        wp.copy(M.values, Mj.values)  # two assemblies differ by round-off on a GPU
        _shift_diagonal(M.values, pat.diagonal_blocks(), 4.0)
    b = dd.from_global(np.random.default_rng(1).normal(size=(mesh.n_nodes, 6)))
    new = lambda: AdditiveSchwarz(kind, dd.patterns, dd.layout, overlap=overlap, ilub_sweeps=1)  # noqa: E731

    def apply(op):
        z = dd.layout.zeros()
        op.matvec(b, z, z, 1.0, 0.0)
        return z.numpy()

    pre = new()
    ref = apply(new().update(P))
    for _ in range(2):
        S = pre.stage(J)
        assert list(S.n_rows) == pre.sizes
        for M in S.mats:
            _shift_diagonal(M.values, M.diag, 4.0)
        np.testing.assert_array_equal(apply(pre.update(J, S)), ref)


@pytest.mark.parametrize("kind", IN_PLACE)
def test_factoring_in_place_makes_no_matrix(mesh, cpu_device, monkeypatch, kind):
    disc = _euler(mesh, cpu_device)
    J = disc.jacobian(wp.array(_state(mesh), dtype=vec6d, device=cpu_device))
    dd = DistributedDiscretization(partition_mesh(mesh, 3, overlap=2), lambda p, dev: _euler(p.mesh, dev), [cpu_device])
    Jd = dd.jacobian(dd.from_global(_state(mesh)))
    made = _count_matrices(monkeypatch)
    pre = Preconditioner(kind, disc.pattern)
    schwarz = AdditiveSchwarz(kind, dd.patterns, dd.layout, overlap=1)
    for _ in range(2):
        pre.update(J)
        pre.update(J, pre.stage(J))
    assert made == []
    for _ in range(2):
        schwarz.update(Jd)
        schwarz.update(Jd, schwarz.stage(Jd))
    # ILUB iterates on the subdomain matrix: one restricted copy per partition, allocated once
    assert made == (schwarz.sizes if kind == "ilub" else [])


def test_ilub_keeps_a_staged_system_matrix(mesh, cpu_device):
    disc = _euler(mesh, cpu_device)
    J = disc.jacobian(wp.array(_state(mesh), dtype=vec6d, device=cpu_device))
    P = _same_pattern(disc.pattern, J.values.numpy())
    _shift_diagonal(P.values, disc.pattern.diagonal_blocks(), 4.0)
    b = wp.array(np.random.default_rng(1).normal(size=(mesh.n_nodes, 6)), dtype=vec6d, device=cpu_device)
    pre = Preconditioner("ilub", disc.pattern, ilub_sweeps=4)
    S = pre.stage(J, system=True)
    _shift_diagonal(S.values, S.diag, 4.0)
    got = _apply(pre.update(J, S), b)
    np.testing.assert_array_equal(got, _apply(Preconditioner("ilub", disc.pattern, ilub_sweeps=4).update(P), b))


def test_staged_matrix_is_factored_once(mesh, cpu_device):
    disc = _euler(mesh, cpu_device)
    J = disc.jacobian(wp.array(_state(mesh), dtype=vec6d, device=cpu_device))
    pre = Preconditioner("ilu0", disc.pattern)
    S = pre.stage(J)
    pre.update(J, S)
    with pytest.raises(ValueError, match="only once"):  # it holds the factors now
        pre.update(J, S)
    old = pre.stage(J)
    pre.stage(J)
    with pytest.raises(ValueError, match="last call"):
        pre.update(J, old)
    with pytest.raises(ValueError, match="in place"):
        Preconditioner("ilu0_iterative", disc.pattern).ilu.load(J)
    none = Preconditioner("none", disc.pattern)
    assert none.stage(J) is None and none.update(J) is None
