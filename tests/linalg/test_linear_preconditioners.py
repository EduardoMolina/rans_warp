r"""Which preconditioners are fixed linear maps (:func:`rans_warp.linalg.krylov.mark_linear`).

GMRES stores one set of vectors instead of two for the marked ones, which is
right only if they are linear and do not change between applications:

* every kind but ``ilub`` is marked, serial and additive Schwarz, and is linear
  to double-precision round-off with bitwise repeatable applications, also with
  factors stored in single precision;
* GMRES with one and with two sets of vectors takes the same iterations to the
  same solution and the same true residual;
* ``ilub`` is marked only without its stopping tests;
* where the preconditioner amplifies so much that :math:`M(Vy)` loses the accuracy
  of :math:`\sum_j y_j M v_j`, GMRES notices and gives the result of two sets.
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

from rans_warp.discretization.distributed import DistributedDiscretization
from rans_warp.discretization.euler import EulerDiscretization
from rans_warp.linalg import krylov
from rans_warp.linalg.distributed import AdditiveSchwarz, distributed_fgmres
from rans_warp.linalg.krylov import (
    LOCAL_SPACE,
    ComplexSpace,
    ComplexVector,
    fgmres,
    fgmres_core,
    is_linear,
    mark_linear,
)
from rans_warp.linalg.precond import (
    ILU_KINDS,
    KINDS,
    BlockILUSmoother,
    Preconditioner,
)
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
                lambda kind, **o: Preconditioner(kind, disc.pattern, coords=mesh.coords, ilub_sweeps=3, **o))
    disc = DistributedDiscretization(partition_mesh(mesh, parts, overlap=2),
                                     lambda q, dev: EulerDiscretization(q.mesh, fs, bcs, device=dev), [device])
    U = disc.layout.from_global(X)
    A = disc.jacobian(U, disc.coefficients(U))
    for M, pattern in zip(A.mats, disc.patterns):
        shifted(M, pattern.diagonal_blocks())
    return (A, disc.layout.from_global, distributed_fgmres,
            lambda kind, **o: AdditiveSchwarz(kind, disc.patterns, disc.layout, overlap=1, ilub_sweeps=3, **o))


@pytest.mark.parametrize("parts", [1, 3])
@pytest.mark.parametrize("kind,precision", [(k, "double") for k in KINDS if k != "none"] + [(k, "single") for k in ILU_KINDS])
def test_marked_preconditioners_are_linear(mesh, device, kind, precision, parts):
    A, vec, gmres, make = _system(mesh, device, parts)
    op = make(kind, ilu_precision=precision).update(A)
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


@pytest.mark.parametrize("amplification", [1.0, 1e13])
def test_amplifying_preconditioner(device, amplification):
    """One cycle with M = I + s p q^T: its residual is that of two sets, even where M (V y) is not accurate.

    q^T v is rounded to single precision, so that the error of M (V y) does not depend on the BLAS of the machine.
    """
    n, restart = 120, 30
    rng = np.random.default_rng(1)
    A = np.diag(np.linspace(1.0, 30.0, n)) + 0.3 * rng.normal(size=(n, n))
    p, q = (v / np.linalg.norm(v) for v in rng.normal(size=(2, n)))
    b = wp.array(rng.normal(size=(n // 6, 6)), dtype=vec6d, device=device)

    def operator(f):
        def matvec(x, y, z, alpha, beta):
            op.count += 1
            r = alpha * f(x.numpy().ravel()).reshape(-1, 6)
            z.assign(r if beta == 0.0 else r + beta * y.numpy())
        op = SimpleNamespace(matvec=matvec, count=0)
        return op

    res, count = [], []
    for mark in (lambda M: M, mark_linear):
        M = mark(operator(lambda v: v + amplification * p * float(np.float32(math.fsum(q * v)))))
        x = wp.zeros_like(b)
        res.append(fgmres_core(operator(lambda v: A @ v), b, x, M, 1e-9, 0.0, restart, restart, LOCAL_SPACE).residual)
        count.append(M.count)
    assert res[1] <= 1.02 * res[0]
    assert count == [restart, restart + 1 if amplification == 1.0 else 2 * restart + 1]


@pytest.mark.parametrize("parts,scalar", [(1, float), (3, float), (1, complex), (3, complex)])
def test_recomputed_update_is_that_of_two_sets(mesh, device, parts, scalar, monkeypatch):
    A, vec, _, make = _system(mesh, device, parts)
    M = make("ilu0").update(A)
    space = LOCAL_SPACE if parts == 1 else A.layout
    b = np.random.default_rng(5).normal(size=(2, mesh.n_nodes, 6))
    op = SimpleNamespace(matvec=krylov._as_operator(A).matvec if parts == 1 else A.matvec)
    if scalar is complex:
        space = ComplexSpace(space)

    def real_and_imaginary(f):
        def matvec(x, y, z, alpha, beta):
            f(x.re, y.re, z.re, alpha, beta)
            f(x.im, y.im, z.im, alpha, beta)
        return SimpleNamespace(matvec=matvec)

    monkeypatch.setattr(krylov, "ONE_SET_SLACK", 0.0)  # recompute the update of every cycle
    out = []
    for linear in (False, True):
        P = SimpleNamespace(matvec=M.matvec)
        x, rhs = vec(np.zeros_like(b[0])), vec(b[0])
        A_, x_, rhs_ = op, x, rhs
        if scalar is complex:
            P, A_ = real_and_imaginary(P.matvec), real_and_imaginary(op.matvec)
            x_, rhs_ = ComplexVector(x, vec(np.zeros_like(b[1]))), ComplexVector(rhs, vec(b[1]))
        r = fgmres_core(A_, rhs_, x_, mark_linear(P) if linear else P, 1e-14, 0.0, 3, 6, space)
        assert r.iterations == 6 and not r.converged
        out.append((r.residual, *(v.numpy() for v in ((x_.re, x_.im) if scalar is complex else (x_,)))))
    for two, one in zip(*out):
        np.testing.assert_array_equal(one, two)
