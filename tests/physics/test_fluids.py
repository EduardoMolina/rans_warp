"""Gases other than air: their properties, and the selection of the ratio of specific heats of the kernels."""

import sys

import numpy as np
import pytest
import warp as wp

from rans_warp.physics import inviscid as inv
from rans_warp.physics import variables as var
from rans_warp.physics import viscous as vis
from rans_warp.physics.gas import (
    FLUIDS, GAMMA, FreeStream, conservative_to_primitive, entropy, find_fluid, kernel_constants, kernel_gamma, mach_number,
    primitive_to_conservative, sound_speed, use_gamma,
)
from rans_warp.physics.sa_neg import SAModel
from rans_warp.types import mat36d, mat66d, vec6d

R134A = FLUIDS["r134a"]


@wp.kernel
def _gamma_kernel(out: wp.array(dtype=wp.float64)):
    out[0] = inv.GAMMA
    out[1] = inv.GAMMA1


@wp.kernel
def _eval_kernel(U: wp.array(dtype=vec6d), Q: wp.array(dtype=vec6d), G: wp.array(dtype=mat36d), n: wp.array(dtype=wp.vec3d),
                 vp: vis.ViscousParams, F: wp.array(dtype=vec6d), A: wp.array(dtype=mat66d), absA: wp.array(dtype=mat66d),
                 c: wp.array(dtype=wp.float64), Uq: wp.array(dtype=vec6d), Qu: wp.array(dtype=vec6d), M: wp.array(dtype=mat66d),
                 Fv: wp.array(dtype=mat36d)):
    i = wp.tid()
    F[i] = inv.flux(U[i], n[i])
    A[i] = inv.flux_jacobian(U[i], n[i])
    absA[i] = inv.abs_jacobian(U[i], n[i], wp.float64(0.0))
    c[i] = inv.sound_speed(U[i])
    Uq[i] = var.cons_from_prim(Q[i])
    Qu[i] = var.prim_from_cons(U[i])
    M[i] = var.state_jacobian(Q[i], var.PRIMITIVE)
    Fv[i] = vis.viscous_flux(U[i], G[i], vp)


def _kernel_constants(device):
    out = wp.zeros(2, dtype=wp.float64, device=device)
    wp.launch(_gamma_kernel, dim=1, outputs=[out], device=device)
    return out.numpy()


def _flux(U, n, gamma):
    rho, vel, p, nut = conservative_to_primitive(U, gamma)
    th = np.sum(vel * n, axis=-1)
    F = U * th[:, None]
    F[:, 1:4] += p[:, None] * n
    F[:, 4] += p * th
    return F


def test_properties():
    """The two heavy gases against the speeds and the viscosities of the wind-tunnel tests they are from."""
    assert list(FLUIDS) == ["air", "r134a", "r12"]
    assert find_fluid("R-134a") == ("r134a", R134A) and find_fluid("Air")[1].gamma == GAMMA == 1.4
    with pytest.raises(ValueError, match="unknown fluid 'helium'.*r134a"):
        find_fluid("helium")
    # a^2 = gamma R T with the molar masses 102.03 of R-134a, 95 % pure with 5 % air, and 120.91 of R-12, at 85.692 F and 89.25 F
    for name, molar, kelvin, speed in (("r134a", 0.95 * 102.03 + 0.05 * 28.96, 302.979, 553.332), ("r12", 120.91, 304.956, 506.330)):
        assert np.sqrt(FLUIDS[name].gamma * 8314.46 / molar * kelvin) / 0.3048 == pytest.approx(speed, rel=2e-3)
    # viscosity of R-134a at the test temperature and at 0 C: 2.58e-7 and 2.332e-7 slug/(ft s)
    gas = vis.ViscousGas(reynolds=1.0, reference_temperature=302.979, sutherland_temperature=R134A.sutherland_temperature)
    assert 1.0 / gas.viscosity(273.0 / 302.979) == pytest.approx(2.58 / 2.332, rel=5e-3)


def test_freestream():
    fs = FreeStream(mach=0.74, alpha=2.0, gamma=R134A.gamma)
    U = fs.state
    assert fs.pressure == 1.0 / 1.113 and sound_speed(U, fs.gamma) == pytest.approx(1.0) and mach_number(U, fs.gamma) == pytest.approx(0.74)
    assert entropy(U, fs.gamma) == pytest.approx(1.0 / 1.113)
    for bad in (1.0, 0.5, float("nan")):
        with pytest.raises(ValueError, match="gamma"):
            FreeStream(mach=0.5, gamma=bad)


@pytest.mark.parametrize("name", FLUIDS)
def test_warp_functions(name, device):
    """Fluxes, conversions and the speed of sound of the kernels against NumPy with the same gas."""
    fluid = FLUIDS[name]
    g = fluid.gamma
    use_gamma(g)
    np.testing.assert_array_equal(_kernel_constants(device), [g, g - 1.0])
    rng = np.random.default_rng(1)
    m = 12
    n = rng.normal(size=(m, 3))
    Q = np.column_stack([rng.uniform(0.3, 1.5, m), rng.uniform(-1.0, 1.0, (m, 3)), rng.uniform(0.5, 2.0, m), rng.uniform(-1.0, 4.0, m)])
    U = var.conservative_from_primitive(Q, g)
    G = rng.normal(size=(m, 3, 6))
    gas = vis.ViscousGas(reynolds=50.0, prandtl=fluid.prandtl, sutherland_temperature=fluid.sutherland_temperature)
    sa = SAModel(qcr2000=True)
    types = (vec6d, mat66d, mat66d, wp.float64, vec6d, vec6d, mat66d, mat36d)
    out = [wp.empty(m, dtype=t, device=device) for t in types]
    wp.launch(_eval_kernel, dim=m, inputs=[wp.array(U, dtype=vec6d, device=device), wp.array(Q, dtype=vec6d, device=device),
                                           wp.array(G, dtype=mat36d, device=device), wp.array(n, dtype=wp.vec3d, device=device),
                                           vis.viscous_params(gas, 0.74, sa, g)], outputs=out, device=device)
    F, A, absA, c, Uq, Qu, M, Fv = (o.numpy() for o in out)
    np.testing.assert_allclose(F, _flux(U, n, g), rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(c, np.sqrt(g * Q[:, 0] / (g * Q[:, 0] / Q[:, 4])), rtol=1e-13)  # a^2 = gamma p / rho = T
    np.testing.assert_allclose(Uq, U, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(Qu, Q, rtol=1e-11, atol=1e-12)
    h = 1e-6
    for i in range(6):
        e = np.eye(6)[i] * h
        np.testing.assert_allclose(A[:, :, i], (_flux(U + e, n, g) - _flux(U - e, n, g)) / (2 * h), rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(M[:, :, i], (var.conservative_from_primitive(Q + e, g) - var.conservative_from_primitive(Q - e, g)) / (2 * h),
                                   rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(absA @ absA, A @ A, rtol=0, atol=1e-10 * np.abs(A @ A).max())
    np.testing.assert_allclose(Fv, vis.viscous_flux_numpy(U, G, gas, 0.74, sa, g), rtol=1e-11, atol=1e-13)


def test_selection(device):
    """Every module with the constants follows, going back restores the kernels of air, and a bad value changes nothing."""
    import rans_warp.discretization.rans  # noqa: F401 - with the modules it imports, all that use the constants in kernels
    import rans_warp.solver.ptc  # noqa: F401

    def holders():
        g, g1 = kernel_constants()
        return {name for name, m in list(sys.modules.items()) if name.startswith("rans_warp.")
                and (getattr(m, "GAMMA", None) is g or getattr(m, "GAMMA1", None) is g1)}

    air = holders()
    hashes = {name: wp.get_module(name).get_module_hash() for name in air if wp.get_module(name).kernels}
    assert {"rans_warp.physics.inviscid", "rans_warp.physics.viscous", "rans_warp.discretization.euler",
            "rans_warp.discretization.rans", "rans_warp.solver.ptc"} <= air and hashes
    np.testing.assert_array_equal(_kernel_constants(device), [GAMMA, GAMMA - 1.0])
    use_gamma(1.2)
    assert kernel_gamma() == 1.2 and holders() == air
    np.testing.assert_array_equal(_kernel_constants(device), [1.2, 1.2 - 1.0])
    other = {name: wp.get_module(name).get_module_hash() for name in hashes}
    assert all(other[name] != hashes[name] for name in hashes)
    for bad in (1.0, 0.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="above 1"):
            use_gamma(bad)
    assert kernel_gamma() == 1.2
    use_gamma(1.4)
    assert holders() == air and {name: wp.get_module(name).get_module_hash() for name in hashes} == hashes
    np.testing.assert_array_equal(_kernel_constants(device), [GAMMA, GAMMA - 1.0])


def test_no_copies_of_the_constants():
    """A module that keeps them under another name, or as a number, would stay with air."""
    import importlib
    import pkgutil

    import rans_warp

    for info in pkgutil.walk_packages(rans_warp.__path__, "rans_warp."):
        if not info.name.endswith("__main__"):
            importlib.import_module(info.name)
    g, g1 = kernel_constants()
    for name, module in list(sys.modules.items()):
        if name.startswith("rans_warp"):
            wrong = [k for k, v in vars(module).items() if (v is g and k != "GAMMA") or (v is g1 and k != "GAMMA1")]
            assert not wrong, f"{name}: {wrong}"
            numbers = [k for k in ("GAMMA", "GAMMA1") if hasattr(module, k) and getattr(module, k) not in (g, g1)]
            assert not numbers, f"{name}: {numbers}"


def test_conservative_and_primitive_need_the_gas():
    """The same state in two gases has the same pressure and another energy."""
    a = primitive_to_conservative(1.0, [0.5, 0.0, 0.0], 0.8)
    b = primitive_to_conservative(1.0, [0.5, 0.0, 0.0], 0.8, gamma=1.113)
    np.testing.assert_allclose(b[4] - a[4], 0.8 * (1 / 0.113 - 1 / 0.4))
    np.testing.assert_allclose(var.from_conservative(b, "primitive", 1.113)[0], 0.8)
