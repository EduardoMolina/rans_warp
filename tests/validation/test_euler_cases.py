"""Validation of the Euler solver on cases with known answers (slow)."""

import numpy as np
import pytest
from scipy.optimize import brentq

from rans_warp.discretization.euler import EulerDiscretization, EulerSettings
from rans_warp.mesh.generators import bump_mesh, ramp_mesh
from rans_warp.physics.gas import FLUIDS, GAMMA, FreeStream, conservative_to_primitive, entropy
from rans_warp.solver.ptc import PTCSettings, solve_ptc
from rans_warp.verification.mms import observed_orders


def oblique_shock(mach: float, angle_deg: float, gamma: float = GAMMA):
    """Weak oblique-shock angle (degrees) and pressure ratio for a wedge."""
    th = np.radians(angle_deg)

    def f(b):
        return np.tan(th) - 2 / np.tan(b) * (mach**2 * np.sin(b) ** 2 - 1) / (mach**2 * (gamma + np.cos(2 * b)) + 2)

    beta = brentq(f, np.arcsin(1 / mach) + 1e-9, np.radians(64.0))
    mn = mach * np.sin(beta)
    return np.degrees(beta), 1 + 2 * gamma / (gamma + 1) * (mn**2 - 1)


def test_oblique_shock_relation():
    beta, p21 = oblique_shock(2.5, 10.0)
    assert beta == pytest.approx(31.85, abs=0.01)
    assert p21 == pytest.approx(1.8639, abs=1e-4)
    # in R-134a the conservation laws across the shock hold with its energy, and the pressure rises less
    g = FLUIDS["r134a"].gamma
    beta, p21 = oblique_shock(2.5, 10.0, g)
    b, th = np.radians([beta, 10.0])
    r21 = np.tan(b) / np.tan(b - th)  # density ratio from the mass flow and the tangential velocity
    un = 2.5 * np.sin(b)
    assert p21 / g + r21 * (un / r21) ** 2 == pytest.approx(1 / g + un**2)
    assert p21 / r21 / (g - 1) + 0.5 * (un / r21) ** 2 == pytest.approx(1 / (g - 1) + 0.5 * un**2)
    assert p21 < 1.8


@pytest.mark.slow
@pytest.mark.parametrize("kind, gamma", [("hex", GAMMA), ("tet", GAMMA), ("hex", FLUIDS["r134a"].gamma)])
def test_supersonic_wedge(kind, gamma, cpu_device):
    mach, angle = 2.5, 10.0
    beta, p21 = oblique_shock(mach, angle, gamma)
    m = ramp_mesh(kind, (40, 20), length=2.0, height=1.0, ramp_start=0.5, angle=angle)
    bcs = {"xmin": "supersonic_inflow", "xmax": "supersonic_outflow", "ymin": "slip_wall", "ymax": "farfield",
           "zmin": "slip_wall", "zmax": "slip_wall"}
    disc = EulerDiscretization(m, FreeStream(mach=mach, gamma=gamma), bcs, device=cpu_device)
    res = solve_ptc(disc, disc.freestream_state(), PTCSettings(cfl_initial=5.0, rel_tol=1e-8, max_iterations=150))
    assert res.converged
    _, _, p, _ = conservative_to_primitive(res.U.numpy(), gamma)
    x = m.coords
    ramp_y = (x[:, 0] - 0.5) * np.tan(np.radians(angle))
    behind = (x[:, 0] > 1.2) & (x[:, 0] < 1.9) & (x[:, 1] < ramp_y + 0.1)
    assert np.mean(p[behind] * gamma) == pytest.approx(p21, rel=2e-3)
    # continuous SUPG is not strictly upwind: the corner is felt a few cells upstream,
    # with a disturbance decaying about fivefold per cell
    dp = np.abs(p * gamma - 1.0)
    assert dp[x[:, 0] < 0.35 + 1e-9].max() < 2e-3  # three cells upstream
    assert dp[x[:, 0] < 0.2 + 1e-9].max() < 1e-4  # six cells upstream
    # shock position on the grid line at 60 % of the height: first crossing of (p1 + p2) / 2
    line = np.abs(x[:, 1] - (ramp_y.clip(0) + (1 - ramp_y.clip(0)) * 0.6)) < 1e-9
    o = np.argsort(x[line, 0])
    xs, ys, ps = x[line, 0][o], x[line, 1][o], p[line][o] * gamma
    i = int(np.argmax(ps > 0.5 * (1 + p21)))
    t = (0.5 * (1 + p21) - ps[i - 1]) / (ps[i] - ps[i - 1])
    x_shock, y_shock = xs[i - 1] + t * (xs[i] - xs[i - 1]), ys[i - 1] + t * (ys[i] - ys[i - 1])
    # exact shock: straight line from the corner (0.5, 0) at angle beta
    assert abs(x_shock - (0.5 + y_shock / np.tan(np.radians(beta)))) < 2 * (2.0 / 40)  # two cells


@pytest.mark.slow
def test_subsonic_bump_entropy_converges(cpu_device):
    hs, errs = [], []
    for nx, ny in ((24, 8), (48, 16)):
        m = bump_mesh("hex", (nx, ny), bump_height=0.05)
        bcs = {"xmin": "farfield", "xmax": "farfield", "ymin": "slip_wall", "ymax": "slip_wall",
               "zmin": "slip_wall", "zmax": "slip_wall"}
        disc = EulerDiscretization(m, FreeStream(mach=0.5), bcs, EulerSettings(shock_capturing=False),
                                   device=cpu_device)
        res = solve_ptc(disc, disc.freestream_state(), PTCSettings(rel_tol=1e-10, max_iterations=60))
        assert res.converged
        s = entropy(res.U.numpy()) * GAMMA - 1.0
        vol = disc.volumes.numpy()
        errs.append(np.sqrt(np.sum(vol * s**2) / vol.sum()))
        hs.append(1.0 / nx)
    assert observed_orders(hs, errs)[0] > 1.8


@pytest.mark.slow
def test_subsonic_bump_converges_with_shock_capturing(cpu_device):
    """Default (regularized) YZbeta on a shock-free flow: Newton converges.

    With the unregularized beta = 1 term this solve stalled near 1e-3.
    """
    m = bump_mesh("hex", (48, 16), bump_height=0.05)
    bcs = {"xmin": "farfield", "xmax": "farfield", "ymin": "slip_wall", "ymax": "slip_wall",
           "zmin": "slip_wall", "zmax": "slip_wall"}
    disc = EulerDiscretization(m, FreeStream(mach=0.5), bcs, device=cpu_device)
    res = solve_ptc(disc, disc.freestream_state(), PTCSettings(rel_tol=1e-10, max_iterations=40))
    assert res.converged
    assert len(res.history) <= 25
