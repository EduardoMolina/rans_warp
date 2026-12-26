"""Which preconditioners are fixed linear maps (:func:`rans_warp.linalg.krylov.mark_linear`).

GMRES stores one set of vectors instead of two for the marked ones, which is
right only if they are linear and do not change between applications:

* every kind but ``ilub`` is marked, serial and additive Schwarz, and is linear
  to round-off with bitwise repeatable applications;
* GMRES with one and with two sets of vectors takes the same iterations to the
  same solution and the same true residual;
* ``ilub`` is marked only without its stopping tests.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

from rans_warp.discretization.distributed import DistributedDiscretization
from rans_warp.discretization.euler import EulerDiscretization
from rans_warp.linalg.distributed import AdditiveSchwarz, distributed_fgmres
from rans_warp.linalg.krylov import fgmres, is_linear
from rans_warp.linalg.precond import KINDS, BlockILUSmoother, Preconditioner
from rans_warp.mesh.generators import box_mesh
from rans_warp.mesh.partition import partition_mesh
from rans_warp.physics.gas import FreeStream
from rans_warp.types import vec6d


@pytest.fixture(scope="module")
def mesh():
    return box_mesh("mixed", 4, perturb=0.2, seed=3)


def _system(mesh, device, parts):
    """An Euler Jacobian with a time term: matrix, vector maker, GMRES and preconditioner maker."""
    fs = FreeStream(mach=0.5, alpha=3.0)
    bcs = {m.name: "farfield" for m in mesh.markers}
    X = np.tile(np.asarray(fs.state), (mesh.n_nodes, 1))
    X[:, 0] *= 1.0 + 0.05 * np.sin(5.0 * mesh.coords[:, 0])

    def shifted(A, diag):
        v = A.values.numpy()
        v[diag.numpy()] += 0.05 * np.eye(6)
        A.values.assign(v)

    if parts == 1:
        disc = EulerDiscretization(mesh, fs, bcs, device=device)
        U = wp.array(X, dtype=vec6d, device=device)
        A = disc.jacobian(U, disc.coefficients(U))
        shifted(A, disc.pattern.diagonal_blocks())
        return (A, lambda b: wp.array(b, dtype=vec6d, device=device), fgmres,
                lambda kind: Preconditioner(kind, disc.pattern, coords=mesh.coords, ilub_sweeps=3))
    disc = DistributedDiscretization(partition_mesh(mesh, parts, overlap=2),
                                     lambda q, dev: EulerDiscretization(q.mesh, fs, bcs, device=dev), [device])
    U = disc.layout.from_global(X)
    A = disc.jacobian(U, disc.coefficients(U))
    for M, pattern in zip(A.mats, disc.patterns):
        shifted(M, pattern.diagonal_blocks())
    return (A, disc.layout.from_global, distributed_fgmres,
            lambda kind: AdditiveSchwarz(kind, disc.patterns, disc.layout, overlap=1, ilub_sweeps=3))


@pytest.mark.parametrize("parts", [1, 3])
@pytest.mark.parametrize("kind", [k for k in KINDS if k != "none"])
def test_marked_preconditioners_are_linear(mesh, device, kind, parts):
    A, vec, gmres, make = _system(mesh, device, parts)
    op = make(kind).update(A)
    assert is_linear(op) == (kind != "ilub")
    rng = np.random.default_rng(4)
    v, w, b = (rng.normal(size=(mesh.n_nodes, 6)) for _ in range(3))

    def apply(x):
        x, z = vec(x), vec(np.zeros_like(x))
        op.matvec(x, z, z, 1.0, 0.0)
        return z.numpy()

    if is_linear(op):
        mv, mw = apply(v), apply(w)
        np.testing.assert_array_equal(apply(v), mv)
        np.testing.assert_allclose(apply(1.7 * v - 0.3 * w), 1.7 * mv - 0.3 * mw, atol=1e-12 * np.abs(mv).max())
    xs, res = [], []
    for M in (SimpleNamespace(matvec=op.matvec), op):  # the first one does not say that it is linear
        x = vec(np.zeros_like(b))
        res.append(gmres(A, vec(b), x, M=M, tol=1e-8, restart=25, maxiter=400))
        xs.append(x.numpy())
    assert res[0].converged and res[1].converged and res[1].iterations == res[0].iterations
    assert res[1].residual == pytest.approx(res[0].residual, rel=1e-5)
    np.testing.assert_allclose(xs[1], xs[0], atol=1e-11 * np.abs(xs[0]).max())


def test_ilub_is_linear_without_stopping_tests(mesh, device):
    pattern = EulerDiscretization(mesh, FreeStream(mach=0.5), {m.name: "farfield" for m in mesh.markers},
                                  device=device).pattern
    for options, linear in (({}, False), ({"check_divergence": False}, True), ({"sweeps": 1}, True),
                            ({"check_divergence": False, "tol": 1e-2}, False)):
        smoother = BlockILUSmoother(pattern, **options)
        assert smoother.is_linear == linear and is_linear(smoother.as_operator()) == linear
