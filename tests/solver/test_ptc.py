"""Tests of the PTC Newton-Krylov solver on Euler manufactured solutions."""

import numpy as np
import pytest
import warp as wp

from rans_warp.discretization.euler import EulerDiscretization, EulerSettings
from rans_warp.mesh.generators import box_mesh
from rans_warp.physics.gas import FreeStream
from rans_warp.solver.ptc import PTCSettings, solve_ptc
from rans_warp.types import vec6d
from rans_warp.verification.euler_mms import euler_mms


def _mms_problem(kind, n, device, shock_capturing=False, variables="conservative"):
    ms = euler_mms()
    m = box_mesh(kind, n, perturb=0.15, seed=n)
    disc = EulerDiscretization(m, FreeStream(mach=0.5), {mk.name: "farfield" for mk in m.markers},
                               EulerSettings(shock_capturing=shock_capturing, variables=variables), device=device)
    disc.set_boundary_state(ms.state(m.coords))
    disc.set_source(ms.source)
    return disc, ms.state(m.coords)


def test_ptc_converges_quadratically(cpu_device):
    disc, _ = _mms_problem("mixed", 4, cpu_device)
    res = solve_ptc(disc, disc.freestream_state(), PTCSettings(linear_tol=1e-8, jfnk=False))
    assert res.converged
    r = np.array([res.initial_residual] + [h.residual for h in res.history])
    assert r[-1] <= 1e-10 * r[0]
    assert len(res.history) <= 12
    # superlinear (Newton) convergence: the contraction factors of the last steps above
    # the round-off floor decrease, down to below 1e-2
    above = np.nonzero(r[1:] > 1e-12 * r[0])[0]
    c = (r[1:] / r[:-1])[above[-3:]]
    assert np.all(np.diff(c) < 0) and c[-1] < 1e-2
    assert all(h.relaxation == 1.0 for h in res.history)
    assert res.history[-1].cfl > res.history[0].cfl  # SER grew the CFL number


def test_ptc_jfnk_matches_assembled(cpu_device):
    disc, _ = _mms_problem("tet", 3, cpu_device, shock_capturing=True)
    a = solve_ptc(disc, disc.freestream_state(), PTCSettings(linear_tol=1e-6, rel_tol=1e-9, jfnk=False))
    b = solve_ptc(disc, disc.freestream_state(), PTCSettings(linear_tol=1e-6, rel_tol=1e-9, jfnk_below=1.0))
    assert a.converged and b.converged
    np.testing.assert_allclose(a.U.numpy(), b.U.numpy(), atol=1e-8)
    # frozen shock-capturing coefficients make the assembled Newton linear; the exact
    # Jacobian-vector products restore fast convergence
    assert len(b.history) < len(a.history)
    # hybrid default: assembled Jacobian first, JFNK for the last orders
    c = solve_ptc(disc, disc.freestream_state(), PTCSettings(linear_tol=1e-6, rel_tol=1e-9))
    assert c.converged and len(c.history) < len(a.history)


def test_ptc_does_not_modify_input_and_reports(cpu_device):
    disc, _ = _mms_problem("hex", 2, cpu_device)
    U0 = disc.freestream_state()
    before = U0.numpy().copy()
    res = solve_ptc(disc, U0, PTCSettings(max_iterations=2, rel_tol=1e-30, abs_tol=0.0))
    np.testing.assert_array_equal(U0.numpy(), before)
    assert not res.converged and len(res.history) == 2
    assert res.residual == res.history[-1].residual
    assert res.history[0].linear.iterations > 0 and res.history[0].seconds >= 0.0


def test_ptc_already_converged(cpu_device):
    m = box_mesh("hex", 2)
    disc = EulerDiscretization(m, FreeStream(mach=0.3), {mk.name: "farfield" for mk in m.markers}, device=cpu_device)
    res = solve_ptc(disc, disc.freestream_state())
    assert res.converged and res.history == []


def test_ptc_limits_large_updates(cpu_device):
    """A strong initial transient: the update limiter keeps density and pressure positive."""
    disc, _ = _mms_problem("hex", 3, cpu_device)
    U0 = disc.freestream_state()
    Un = U0.numpy()
    Un[:, 0] *= 0.3  # far from the solution: strong expansion in the first steps
    Un[:, 4] *= 0.3
    res = solve_ptc(disc, wp.array(Un, dtype=vec6d, device=cpu_device),
                    PTCSettings(cfl_initial=1e4, max_change=0.1, max_iterations=60))
    assert res.converged
    limited = [h for h in res.history if h.relaxation < 1.0]
    assert limited
    # a limited step reduces the CFL number for the next one
    k = res.history.index(limited[0])
    assert res.history[k + 1].cfl < res.history[k].cfl


def test_next_cfl_rule():
    from rans_warp.solver.ptc import next_cfl

    st = PTCSettings(cfl_growth_max=10.0, cfl_growth_min=1.0, cfl_cut=0.1, cfl_linear_cut=0.5, cfl_min=0.1,
                     cfl_max=1e3, cfl_floor_above=1e-2)

    def nxt(cfl, r_old, r_new, omega=1.0, lin=True, settings=st):
        return next_cfl(settings, cfl, r_old, r_new, omega, lin, 1.0)

    assert nxt(10.0, 1.0, 0.5) == pytest.approx(20.0)  # SER growth
    assert nxt(10.0, 1.0, 1e-3) == pytest.approx(100.0)  # capped at g_max
    assert nxt(10.0, 1.0, 1.1) == pytest.approx(10.0)  # transient: held, not cut
    assert nxt(10.0, 1.0, 1.1, settings=PTCSettings(cfl_growth_min=1.5)) == pytest.approx(15.0)  # ramped
    assert nxt(10.0, 1.0, 1.25, settings=PTCSettings(cfl_growth_min=0.0)) == pytest.approx(8.0)  # plain SER
    assert nxt(10.0, 1e-3, 1.25e-3) == pytest.approx(8.0)  # near convergence: plain SER again
    assert nxt(10.0, 1.0, 0.5, omega=0.25) == pytest.approx(2.5)  # limited update
    assert nxt(10.0, 1.0, 0.5, lin=False) == pytest.approx(5.0)  # linear solve failed
    assert nxt(10.0, 1.0, 1.1, lin=False) == pytest.approx(5.0)  # not a clean step: no floor
    assert nxt(10.0, 1.0, None, omega=0.0) == pytest.approx(1.0)  # rejected
    assert nxt(0.5, 1.0, None, omega=0.0) == pytest.approx(0.1)  # clipped below
    assert nxt(900.0, 1.0, 1e-3) == pytest.approx(1e3)  # clipped above
    keep = PTCSettings(cfl_omega_keep=0.2, cfl_linear_cut=0.5, cfl_floor_above=1e-2)
    assert nxt(10.0, 1.0, 0.5, omega=0.5, settings=keep) == pytest.approx(10.0)  # limited but large: held
    assert nxt(10.0, 1.0, 1.1, omega=0.2, settings=keep) == pytest.approx(10.0)  # transient: held, not ramped
    assert nxt(10.0, 1e-3, 1.25e-3, omega=0.5, settings=keep) == pytest.approx(8.0)  # SER below 1 still applies
    assert nxt(10.0, 1.0, 0.5, omega=0.1, settings=keep) == pytest.approx(1.0)  # small relaxation: cut by omega
    assert nxt(10.0, 1.0, 0.5, omega=0.5, lin=False, settings=keep) == pytest.approx(5.0)  # linear cut wins


def test_ptc_settings_validate_line_search_options():
    with pytest.raises(ValueError, match="line_search_residual"):
        PTCSettings(line_search_residual="cubic")
    with pytest.raises(ValueError, match="cfl_omega_keep"):
        PTCSettings(cfl_omega_keep=1.5)


@pytest.mark.parametrize("variables", ["conservative", "primitive"])
def test_ptc_unsteady_line_search_and_cfl_keep(variables, cpu_device):
    """The pseudo-transient line search and the CFL hold reach the steady-residual solution."""
    disc, _ = _mms_problem("hex", 3, cpu_device, variables=variables)
    U0 = disc.freestream_state()
    Un = U0.numpy()
    Un[:, 0] *= 0.3 if variables == "conservative" else 1.0
    Un[:, 4] *= 0.3
    U0 = wp.array(Un, dtype=vec6d, device=cpu_device)
    base = dict(cfl_initial=1e4, max_change=0.1, max_iterations=60, rel_tol=1e-10)
    a = solve_ptc(disc, U0, PTCSettings(**base))
    b = solve_ptc(disc, U0, PTCSettings(**base, line_search_residual="unsteady", cfl_omega_keep=0.2))
    assert a.converged and b.converged
    np.testing.assert_allclose(b.U.numpy(), a.U.numpy(), atol=1e-8)
    # in the transient phase a step limited with relaxation >= cfl_omega_keep holds the CFL number
    r_prev = [b.initial_residual] + [h.residual for h in b.history]
    held = [(h, nxt) for h, nxt, r0 in zip(b.history[:-1], b.history[1:], r_prev)
            if 0.2 <= h.relaxation < 1.0 and h.linear.converged and r0 > 1e-2 * b.initial_residual]
    assert held and all(nxt.cfl == pytest.approx(h.cfl) for h, nxt in held)


def test_ptc_holds_cfl_on_clean_steps(cpu_device):
    """During the transient phase a clean step (full update, converged linear solve) never lowers the CFL."""
    disc, _ = _mms_problem("hex", 3, cpu_device)
    st = PTCSettings(cfl_initial=1.0, max_iterations=40, cfl_floor_above=0.0)
    res = solve_ptc(disc, disc.freestream_state(), st)
    assert res.converged
    clean = [(a, b) for a, b in zip(res.history[:-1], res.history[1:]) if a.relaxation == 1.0 and a.linear.converged]
    assert clean and all(b.cfl >= a.cfl for a, b in clean)


def test_jfnk_operator_ignores_y_when_beta_is_zero(cpu_device):
    """Krylov solvers call z = alpha*A x + beta*y with beta = 0 on uninitialized y."""
    from rans_warp.solver.backend import SerialBackend
    from rans_warp.solver.ptc import _jfnk_operator

    disc, Ue = _mms_problem("hex", 2, cpu_device)
    U = wp.array(Ue, dtype=vec6d, device=cpu_device)
    co = disc.coefficients(U)
    R = disc.residual(U, co)
    n = disc.mesh.n_nodes
    op = _jfnk_operator(disc, SerialBackend(disc, n), U, R, disc.nodal_time_scale(co), 10.0)
    x = wp.array(np.random.default_rng(0).normal(size=(n, 6)), dtype=vec6d, device=cpu_device)
    ref = wp.zeros_like(x)
    op.matvec(x, ref, ref, 1.0, 0.0)
    y = wp.array(np.full((n, 6), np.nan), dtype=vec6d, device=cpu_device)
    op.matvec(x, y, y, 1.0, 0.0)
    # on a GPU two residuals differ by round-off, which the finite difference divides by its small step
    np.testing.assert_allclose(y.numpy(), ref.numpy(), rtol=0, atol=0 if cpu_device.is_cpu else 1e-6 * np.abs(ref.numpy()).max())


@pytest.mark.parametrize("norm", ["state", "scaled"])
def test_jfnk_step_uses_the_chosen_norm(norm, cpu_device):
    """The perturbation is eps (1 + |U|) v/|v|, with the norms of the scaled unknowns for "scaled"."""
    from rans_warp.solver.backend import SerialBackend
    from rans_warp.solver.ptc import _jfnk_operator, _Scaling

    C, eps, w = 1000.0, 1e-6, np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1e-3])
    disc, Ue = _mms_problem("hex", 2, cpu_device)
    U0 = np.array(Ue)
    U0[:, 5] = 500.0  # dominates |U|
    U = wp.array(U0, dtype=vec6d, device=cpu_device)
    R = disc.residual(U, disc.coefficients(U))
    dts = disc.nodal_time_scale(disc.coefficients(U))
    n = disc.mesh.n_nodes
    bk = SerialBackend(disc, n)
    seen = []

    class Spy:
        def residual(self, Up, coeffs, out):
            seen.append(Up.numpy() - U0)
            return disc.residual(Up, coeffs, out=out)

    op = _jfnk_operator(Spy(), bk, U, R, dts, 10.0, scaling=_Scaling(C, bk, U), epsilon=eps, norm=norm)
    v = np.random.default_rng(1).normal(size=(n, 6))
    x = wp.array(v, dtype=vec6d, device=cpu_device)
    z = wp.zeros_like(x)
    op.matvec(x, z, z, 1.0, 0.0)
    size = 1.0 + np.linalg.norm(U0 * (w if norm == "scaled" else 1.0))
    got = np.linalg.norm(seen[0] * (w if norm == "scaled" else 1.0))
    assert got == pytest.approx(eps * size, rel=1e-6)
    with pytest.raises(ValueError, match="jfnk_norm"):
        PTCSettings(jfnk_norm="other")


@pytest.mark.parametrize("pc", ["ilu0", "ilu0_iterative", "block_jacobi_direct"])
def test_ptc_with_each_preconditioner(pc, cpu_device):
    disc, _ = _mms_problem("mixed", 3, cpu_device)
    res = solve_ptc(disc, disc.freestream_state(), PTCSettings(linear_tol=1e-6, preconditioner=pc))
    assert res.converged


def test_rejected_jfnk_step_is_retried_with_assembled_jacobian(cpu_device):
    """On this stretched case the first JFNK step is rejected by the line search.

    Before the retry it cost two CFL cuts and 18 steps instead of 9.
    """
    from rans_warp.mesh.generators import cluster_toward_wall

    m = cluster_toward_wall(box_mesh("prism", (8, 12, 8)), beta=3.0)
    disc = EulerDiscretization(m, FreeStream(mach=0.5, alpha=3.0),
                               {mk.name: ("slip_wall" if mk.name == "ymin" else "farfield") for mk in m.markers},
                               device=cpu_device)
    U0 = disc.freestream_state().numpy()
    U0[:, 0] *= 1.0 + 0.05 * np.sin(3 * m.coords[:, 0])
    res = solve_ptc(disc, wp.array(U0, dtype=vec6d, device=cpu_device),
                    PTCSettings(preconditioner="ilu0", rel_tol=1e-8, max_iterations=30))
    assert res.converged and len(res.history) <= 10
    assert all(h.relaxation > 0 for h in res.history)  # no rejected step
    assert res.history[6].operator == "assembled"  # step 7: JFNK rejected, retried with the assembled Jacobian
    assert any(h.operator == "jfnk" for h in res.history[7:])
    # the attempts record why: the JFNK update failed the (SER backtracking) line search
    jf, asm = res.history[6].attempts
    assert (jf.operator, jf.accepted, jf.reason) == ("jfnk", False, "line search")
    assert (asm.operator, asm.accepted, asm.reason) == ("assembled", True, "")
    assert len(jf.samples) == 1 + 1 + PTCSettings().max_backtracks  # omega = 0, then every halving
    assert jf.samples[0] == (0.0, res.history[5].residual)
    assert all(v > PTCSettings().ls_growth * jf.samples[0][1] for _, v in jf.samples[1:])
    assert res.history[6].rejections.startswith("jfnk: line search (lin ")
    assert all(h.rejections == "" for i, h in enumerate(res.history) if i != 6)


def test_ptc_primitive_variables(cpu_device):
    """Newton convergence with primitive unknowns; the pseudo-time term uses dU/dQ."""
    disc, Ue = _mms_problem("mixed", 4, cpu_device, variables="primitive")
    res = solve_ptc(disc, disc.freestream_state(), PTCSettings(linear_tol=1e-8, jfnk=False))
    assert res.converged and len(res.history) <= 12
    assert all(h.relaxation == 1.0 for h in res.history)
    ref, _ = _mms_problem("mixed", 4, cpu_device)
    U = solve_ptc(ref, ref.freestream_state(), PTCSettings(linear_tol=1e-8, jfnk=False)).U.numpy()
    # a different (second-order consistent) discrete solution, close to the conservative one
    d = np.abs(disc.conservative(res.U) - U)[:, :5].max()
    assert 0.0 < d < 0.05 * np.abs(U - Ue).max() + 1e-3


def test_ptc_primitive_limiter(cpu_device):
    """With primitive unknowns the limiter acts on p and T and keeps them positive."""
    disc, _ = _mms_problem("hex", 3, cpu_device, variables="primitive")
    X0 = disc.freestream_state().numpy()
    X0[:, 0] *= 0.3  # far from the solution: the same state as in test_ptc_limits_large_updates
    res = solve_ptc(disc, wp.array(X0, dtype=vec6d, device=cpu_device),
                    PTCSettings(cfl_initial=1e4, max_change=0.1, max_iterations=80))
    assert res.converged
    assert any(h.relaxation < 1.0 for h in res.history)


@pytest.mark.parametrize("jfnk", [False, True])
def test_turbulence_scaling_keeps_the_newton_step(jfnk, cpu_device):
    """D^{-1} J D dX = -D^{-1} R gives the same Newton update when solved accurately."""
    disc, _ = _mms_problem("mixed", 3, cpu_device)
    U0 = disc.freestream_state()
    # finite-difference Jacobian-vector products are accurate to about 1e-8
    st = dict(max_iterations=1, linear_tol=1e-6 if jfnk else 1e-12, linear_maxiter=500, rel_tol=1e-30, abs_tol=0.0,
              jfnk=jfnk, jfnk_below=10.0)
    a = solve_ptc(disc, U0, PTCSettings(**st))
    b = solve_ptc(disc, U0, PTCSettings(turbulence_scale=1000.0, **st))
    assert a.history[0].relaxation == b.history[0].relaxation > 0
    assert a.history[0].operator == b.history[0].operator == ("jfnk" if jfnk else "assembled")
    dA = a.U.numpy() - U0.numpy()
    dB = b.U.numpy() - U0.numpy()
    assert np.abs(dA[:, 5]).max() > 0
    np.testing.assert_allclose(dB, dA, atol=(1e-6 if jfnk else 1e-10) * np.abs(dA).max())
    # residuals are reported in the scaled norm
    R = disc.residual(U0).numpy()
    np.testing.assert_allclose(a.initial_residual, np.linalg.norm(R), rtol=1e-12)
    R[:, 5] /= 1000.0
    np.testing.assert_allclose(b.initial_residual, np.linalg.norm(R), rtol=1e-12)


def test_turbulence_scaling_converges_to_the_same_solution(cpu_device):
    disc, _ = _mms_problem("tet", 3, cpu_device)
    a = solve_ptc(disc, disc.freestream_state(), PTCSettings(rel_tol=1e-10))
    b = solve_ptc(disc, disc.freestream_state(), PTCSettings(rel_tol=1e-10, turbulence_scale=100.0))
    assert a.converged and b.converged
    np.testing.assert_allclose(b.U.numpy(), a.U.numpy(), atol=1e-8)
    with pytest.raises(ValueError, match="turbulence_scale"):
        PTCSettings(turbulence_scale=0.0)


# ----------------------------------------------------------------------------
# Controller of Ahrabi and Mavriplis (2020), dual CFL, ILUB
# ----------------------------------------------------------------------------
def test_next_cfl_ahrabi_rule():
    from rans_warp.solver.ptc import next_cfl_ahrabi

    st = PTCSettings(controller="ahrabi", cfl_beta=2.0, omega_min=0.1, cfl_min=0.1, cfl_max=1e6)
    assert next_cfl_ahrabi(st, 10.0, 1.0) == 20.0  # full step: ramp
    assert next_cfl_ahrabi(st, 10.0, 0.5) == 10.0  # omega_min <= omega < 1: hold
    assert next_cfl_ahrabi(st, 10.0, 0.1) == 10.0
    assert next_cfl_ahrabi(st, 10.0, 0.05) == pytest.approx(10.0 / 8.0)  # below omega_min: cut by beta^3
    assert next_cfl_ahrabi(st, 10.0, None) == pytest.approx(10.0 / 8.0)  # rejected linear solve
    assert next_cfl_ahrabi(st, 0.15, None) == 0.1 and next_cfl_ahrabi(st, 9e5, 1.0) == 1e6  # bounds


def test_cubic_minimum():
    from rans_warp.solver.ptc import cubic_minimum

    w = [0.0, 0.25, 0.5, 1.0]
    # exact cubic with an interior minimum
    f = lambda x: (x - 0.4) ** 2 * (2.0 - x) + 1.0  # noqa: E731
    wopt = cubic_minimum(w, [f(x) for x in w])
    xs = np.linspace(0, 1, 100001)
    assert wopt == pytest.approx(xs[np.argmin(f(xs))], abs=1e-4)
    assert cubic_minimum(w, [4.0, 3.0, 2.0, 1.0]) == 1.0  # monotone decrease: full step (the cubic dips at 0.97)
    assert 0.5 < cubic_minimum(w, [4.0, 3.0, 2.0, 2.5]) < 1.0  # interior minimum, from the cubic
    assert cubic_minimum(w, [1.0, 2.0, 3.0, 4.0]) == 0.0  # monotone increase: no step
    # non-finite samples (inadmissible states): best finite sample
    assert cubic_minimum(w, [1.0, 0.8, 0.9, np.inf]) == 0.25
    assert cubic_minimum([0.0, 0.1, 0.2, 0.4], [1.0, np.nan, np.inf, np.inf]) == 0.0


def test_ptc_settings_validate_ahrabi_options():
    with pytest.raises(ValueError, match="controller"):
        PTCSettings(controller="pid")
    with pytest.raises(ValueError, match="cfl_beta"):
        PTCSettings(cfl_beta=1.0)
    with pytest.raises(ValueError, match="omega_min"):
        PTCSettings(omega_min=0.0)
    with pytest.raises(ValueError, match="linear_accept_tol"):
        PTCSettings(linear_accept_tol=0.0)
    with pytest.raises(ValueError, match="cfl_cap"):
        PTCSettings(cfl_cap=-1.0)


@pytest.mark.parametrize("variables", ["conservative", "primitive"])
def test_ptc_ahrabi_controller_reaches_the_same_solution(variables, cpu_device):
    """The Ahrabi-Mavriplis controller converges to the SER solution from a strong transient."""
    disc, _ = _mms_problem("hex", 3, cpu_device, variables=variables)
    Un = disc.freestream_state().numpy()
    Un[:, 0] *= 0.3 if variables == "conservative" else 1.0
    Un[:, 4] *= 0.3
    U0 = wp.array(Un, dtype=vec6d, device=cpu_device)
    a = solve_ptc(disc, U0, PTCSettings(cfl_initial=1e4, max_change=0.1, max_iterations=80, rel_tol=1e-10))
    st = PTCSettings(controller="ahrabi", cfl_initial=1.0, cfl_beta=2.0, max_change=0.2, max_iterations=80,
                     rel_tol=1e-10)
    b = solve_ptc(disc, U0, st)
    assert a.converged and b.converged
    np.testing.assert_allclose(b.U.numpy(), a.U.numpy(), atol=1e-8)
    h = b.history
    for s, nxt in zip(h[:-1], h[1:]):
        if s.relaxation >= 1.0:
            assert nxt.cfl == pytest.approx(min(2.0 * s.cfl, st.cfl_max))
        elif s.relaxation >= st.omega_min:
            assert nxt.cfl == pytest.approx(s.cfl)
        else:
            assert nxt.cfl == pytest.approx(max(s.cfl / 8.0, st.cfl_min))
    assert any(s.limit < 1.0 for s in h)  # the rho/T limiter acted in the transient
    for s, prev in zip(h, [b.initial_residual] + [s.residual for s in h[:-1]]):
        a_ = s.attempts[-1]  # the cubic line search sampled 0, 1/4, 1/2 and 1 times the bound
        assert [w for w, _ in a_.samples[:4]] == pytest.approx([0.0, 0.25 * s.limit, 0.5 * s.limit, s.limit])
        assert a_.samples[0][1] == prev and a_.limit == s.limit
        if a_.accepted:
            assert a_.omega == s.relaxation >= st.omega_min
        else:  # omega_opt is kept for the report; the step itself took none of the update
            assert s.relaxation == 0.0 and a_.omega < st.omega_min
            assert a_.reason == ("limiter" if a_.limit < st.omega_min else "line search")
        assert len(a_.samples) in (4, 5, 6)  # plus omega_opt, plus the best sample if the cubic was poor
    assert all(0.0 <= s.relaxation <= s.limit + 1e-15 for s in h)
    for s in h:  # the node and variable that set the bound are reported
        if 0.0 < s.limit < 1.0:
            assert 0 <= s.limit_node < disc.mesh.n_nodes and s.limit_variable in ("rho", "T")
        elif s.limit == 1.0:
            assert s.limit_node == -1


def test_ptc_ahrabi_rejects_a_poor_linear_solve(cpu_device):
    """A linear residual above tol_a rejects the step and cuts the CFL number by beta^3."""
    disc, _ = _mms_problem("hex", 2, cpu_device)
    st = PTCSettings(controller="ahrabi", cfl_initial=1e3, cfl_beta=2.0, linear_maxiter=1, linear_restart=1,
                     linear_tol=1e-12, linear_accept_tol=1e-12, preconditioner="none", jfnk=False,
                     max_iterations=2, rel_tol=1e-30, abs_tol=0.0)
    res = solve_ptc(disc, disc.freestream_state(), st)
    assert all(h.relaxation == 0.0 for h in res.history)
    assert res.history[1].cfl == pytest.approx(1e3 / 8.0)
    for h in res.history:  # no line search after a rejected linear solve
        (a,) = h.attempts
        assert (a.operator, a.reason, a.samples) == ("assembled", "linear", [])
        assert a.linear_relative > 1e-12
        assert h.rejections == f"assembled: linear (lin {a.linear_relative:.1e}/1)"
    np.testing.assert_array_equal(res.U.numpy(), disc.freestream_state().numpy())


@pytest.mark.parametrize("pc", ["ilub", "ilu0"])
def test_ptc_dual_cfl_and_ilub(pc, cpu_device):
    """Dual CFL (capped preconditioner matrix) and ILUB converge to the same solution with JFNK throughout."""
    disc, _ = _mms_problem("mixed", 3, cpu_device, variables="primitive")
    ref = solve_ptc(disc, disc.freestream_state(), PTCSettings(linear_tol=1e-8, rel_tol=1e-10, jfnk=False))
    st = PTCSettings(controller="ahrabi", preconditioner=pc, cfl_initial=1.0, cfl_beta=4.0, cfl_cap=50.0,
                     ilub_sweeps=10, ilub_relaxation=0.6, jfnk_below=float("inf"), linear_restart=40,
                     linear_maxiter=40, rel_tol=1e-10, max_iterations=60)
    res = solve_ptc(disc, disc.freestream_state(), st)
    assert ref.converged and res.converged
    np.testing.assert_allclose(res.U.numpy(), ref.U.numpy(), atol=1e-8)
    assert any(h.cfl > 50.0 for h in res.history)  # the cap was active
    assert all(h.operator == "jfnk" for h in res.history)


def test_ptc_ahrabi_reports_a_limiter_rejection(cpu_device, capsys):
    """A limiter bound below omega_min rejects the step with reason "limiter" and names the node."""
    disc, _ = _mms_problem("hex", 3, cpu_device, variables="primitive")
    X0 = disc.freestream_state().numpy()
    X0[:, 4] *= 0.5  # a strong temperature transient: the first update changes T by far more than 1 %
    st = PTCSettings(controller="ahrabi", cfl_initial=1e4, max_change=0.01, omega_min=0.5, max_iterations=1,
                     rel_tol=1e-30, abs_tol=0.0, jfnk_below=float("inf"), verbose=True)
    res = solve_ptc(disc, wp.array(X0, dtype=vec6d, device=cpu_device), st)
    (h,) = res.history
    assert h.relaxation == 0.0 and h.operator == "assembled"
    assert [a.operator for a in h.attempts] == ["jfnk", "assembled"]  # JFNK rejected, then the retry
    for a in h.attempts:
        assert not a.accepted and a.reason == "limiter"
        assert 0.0 < a.limit < st.omega_min and a.omega < st.omega_min
        assert 0 <= a.limit_node < disc.mesh.n_nodes and a.limit_variable in ("rho", "T")
        assert len(a.samples) == 4 and a.samples[0] == (0.0, res.initial_residual)
    out = capsys.readouterr().out.splitlines()
    i = next(k for k, line in enumerate(out) if line.split()[:1] == ["1"])
    assert out[i + 1].split()[:2] == ["jfnk:", "limiter"]
    assert out[i + 2].split()[:2] == ["assembled:", "limiter"]
    assert "R(w) 0:" in out[i + 1] and f"@{h.attempts[0].limit_node} (" in out[i + 1]


def test_ptc_attempts_of_clean_steps_and_history_columns(cpu_device, tmp_path, capsys):
    """Accepted steps carry one attempt, print no attempt lines, and the CSV has the diagnostic columns."""
    import csv

    from rans_warp.solver.driver import write_history

    disc, _ = _mms_problem("hex", 2, cpu_device)
    res = solve_ptc(disc, disc.freestream_state(), PTCSettings(linear_tol=1e-8, jfnk=False, verbose=True))
    assert res.converged
    for h in res.history:
        (a,) = h.attempts
        assert (a.operator, a.accepted, a.reason, a.omega) == ("assembled", True, "", h.relaxation)
        assert a.linear is h.linear and a.linear_relative < 1e-8
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("set-up: matrices and preconditioner, ")
    assert not any(":" in line for line in lines[1:])
    with open(write_history(tmp_path / "h.csv", res)) as fh:
        rows = list(csv.DictReader(fh))
    assert {"operator", "limit", "rejections"} <= set(rows[0])
    assert [r["operator"] for r in rows[1:]] == ["assembled"] * len(res.history)
    assert all(r["rejections"] == "" for r in rows)


@pytest.mark.parametrize("controller", ["ser", "ahrabi"])
def test_ptc_restart_continues_bitwise(controller, cpu_device):
    """A run stopped after k steps and continued from its state and restart_state() repeats the
    uninterrupted run: same steps, CFL numbers, residuals and final state, bitwise on the CPU. On a GPU two
    runs differ by round-off, because the contributions of the cells are added in any order."""
    from rans_warp.solver.ptc import PTCRestart

    def same(a, b, rtol, atol=0.0):
        exact = cpu_device.is_cpu
        np.testing.assert_allclose(a, b, rtol=0.0 if exact else rtol, atol=0.0 if exact else atol)

    disc, _ = _mms_problem("mixed", 3, cpu_device, variables="primitive")
    kw = dict(rel_tol=1e-10, max_iterations=60)
    if controller == "ahrabi":  # dual CFL, ILUB and JFNK: the CFL number must carry over across the cap
        kw.update(controller="ahrabi", preconditioner="ilub", cfl_initial=1.0, cfl_beta=4.0, cfl_cap=50.0,
                  ilub_sweeps=10, ilub_relaxation=0.6, jfnk_below=float("inf"), linear_restart=40, linear_maxiter=40)
    else:
        kw.update(cfl_initial=5.0, jfnk_below=1e-4)  # the switch to JFNK refers to the first run's residual
    st = PTCSettings(**kw)
    full = solve_ptc(disc, disc.freestream_state(), st)
    assert full.converged and full.first_iteration == 0 and full.start_residual == full.initial_residual
    k = 5
    a = solve_ptc(disc, disc.freestream_state(), PTCSettings(**{**kw, "max_iterations": k}))
    assert not a.converged and a.iteration == k
    s = a.restart_state()
    assert isinstance(s, PTCRestart) and s.iteration == k
    same(s.initial_residual, full.initial_residual, 1e-10)
    same(s.cfl, full.history[k].cfl, 1e-4)
    U0 = wp.array(a.U.numpy(), dtype=vec6d, device=cpu_device)
    b = solve_ptc(disc, U0, st, restart=s)
    assert b.converged and b.first_iteration == k and b.initial_residual == a.initial_residual
    same(b.start_residual, a.residual, 1e-10)  # the same state
    same(a.residual, full.history[k - 1].residual, 1e-6)  # the states of two runs: JFNK magnifies the round-off
    assert [h.iteration for h in b.history] == [h.iteration for h in full.history[k:]]
    same([h.cfl for h in a.history + b.history], [h.cfl for h in full.history], 1e-4)
    same([h.residual for h in a.history + b.history], [h.residual for h in full.history], 1e-6, 1e-13)
    assert [h.operator for h in a.history + b.history] == [h.operator for h in full.history]
    same(b.U.numpy(), full.U.numpy(), 0.0, 1e-11)
    same(b.cfl, full.cfl, 1e-4)
    assert b.iteration == full.iteration


def test_ptc_restart_options_and_checkpoint(cpu_device):
    """restart.cfl None uses cfl_initial; rel_tol refers to the restart's initial residual; checkpoint
    sees every step with the next CFL number; max_iterations counts the steps of this run."""
    from rans_warp.solver.ptc import PTCRestart

    disc, _ = _mms_problem("hex", 2, cpu_device)
    st = PTCSettings(cfl_initial=7.0, max_iterations=3, rel_tol=1e-30, abs_tol=0.0, jfnk=False)
    seen = []

    def checkpoint(res):
        seen.append((res.iteration, res.cfl, res.U.numpy().copy()))

    res = solve_ptc(disc, disc.freestream_state(), st, restart=PTCRestart(10, None, 1.0), checkpoint=checkpoint)
    assert [h.iteration for h in res.history] == [11, 12, 13]
    assert res.history[0].cfl == 7.0
    assert [i for i, _, _ in seen] == [11, 12, 13]
    assert [c for _, c, _ in seen[:-1]] == [h.cfl for h in res.history[1:]] and seen[-1][1] == res.cfl
    np.testing.assert_array_equal(seen[-1][2], res.U.numpy())
    # a restart whose reference residual is large is already converged: no step
    big = solve_ptc(disc, disc.freestream_state(), PTCSettings(rel_tol=1e-3),
                    restart=PTCRestart(4, 9.0, 1e12 * res.initial_residual))
    assert big.converged and big.history == [] and big.iteration == 4 and big.cfl == 9.0
    assert big.residual == big.start_residual
    with pytest.raises(ValueError):
        PTCRestart(-1, None, 1.0)
    with pytest.raises(ValueError):
        PTCRestart(0, 0.0, 1.0)
    with pytest.raises(ValueError):
        PTCRestart(0, None, 0.0)
