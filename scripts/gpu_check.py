"""Check and time rans_warp on a CUDA GPU against the CPU device.

Stages (all by default; select with ``--stages``):

``info``
    Warp, CUDA driver/toolkit and device properties.
``bench``
    Peak-like FP64 and FP32 FMA throughput and memory bandwidth of the GPU:
    the FP64/FP32 ratio tells how much the double-precision kernels lose on
    this card (about 1/64 on an L40S).
``consistency``
    Coefficients, residual, Jacobian, time scale and wall distance of the
    Euler, Navier-Stokes and RANS discretizations (conservative and primitive
    unknowns, YZbeta and Larsson shock capturing) on every cell type, GPU
    against CPU, plus the run-to-run spread on the GPU (atomic sums).
``linalg``
    One RANS Newton system: setup time, GMRES iterations and time for every
    preconditioner, GPU against CPU.
``ptc``
    Complete small solves (Euler and RANS manufactured solutions) on both
    devices: steps, time and the difference of the solutions.
``cases``
    The DPW-8 cases (OAT15A Levels 1-3, W1 L1) on the GPU with a time
    breakdown per phase (coefficients, residual, Jacobian, preconditioner,
    GMRES, ...) and the force coefficients against the CPU reference
    values. ``--cpu-baseline`` also runs them on the CPU (slow).

Everything is written to ``<out>/gpu_check.json`` (send it back with the
console log). Every item catches its own exceptions, so one failure does not
stop the run; the traceback is stored in the report.

Usage::

    python scripts/gpu_check.py                       # everything on cuda:0
    python scripts/gpu_check.py --stages info,bench,consistency --quick
    python scripts/gpu_check.py --stages cases --cases oat15a-L1 --steps 150
    python scripts/gpu_check.py --stages cases --cpu-baseline --steps 20
    python scripts/gpu_check.py --stages cases --cases w1 --steps 150 --verbose \
        --solver cfl_omega_keep=0.2 --solver line_search_residual=unsteady

The OAT15A and W1 grids are not in git: copy ``cases/Oat15a/*.cgns`` and
``cases/DPW8-W1/L1.cgns`` next to their ``case.toml`` first.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import platform
import sys
import time
import traceback
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import warp as wp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rans_warp.runtime import initialize  # noqa: E402

initialize(quiet=True)

from rans_warp.discretization.euler import EulerDiscretization, EulerSettings  # noqa: E402
from rans_warp.discretization.navier_stokes import NavierStokesDiscretization  # noqa: E402
from rans_warp.discretization.rans import RANSDiscretization  # noqa: E402
from rans_warp.mesh.generators import box_mesh  # noqa: E402
from rans_warp.physics.gas import FreeStream, primitive_to_conservative  # noqa: E402
from rans_warp.physics.sa_neg import SAModel  # noqa: E402
from rans_warp.physics.viscous import ViscousGas  # noqa: E402
from rans_warp.types import mat66d, vec6d  # noqa: E402

KINDS = ["tet", "hex", "prism", "pyramid", "mixed"]

#: CPU results of the case files (M6v3, primitive unknowns, turbulence_scale 1000, no shock capturing):
#: (steps, CL, CD, note)
CPU_REFERENCE = {
    "oat15a-L1": (150, 0.792372, 0.0214045, "converged to the round-off floor (~1e-8 relative) by step 80"),
    "oat15a-L3": (300, 0.813141, 0.0154945, "not converged: 1.6e-2 relative residual after 300 steps"),
    "w1": (30, None, None, "30 steps without turbulence scaling: CL 0.158, CD 0.103, still in the transient"),
}
#: CPU wall time per step on the development Mac (Warp CPU kernels are single-threaded); L1 and L3 measured
#: alone (without turbulence scaling), W1 with a second run on the machine, so only indicative.
CPU_SECONDS_PER_STEP = {"oat15a-L1": 1.75, "oat15a-L3": 6.3, "w1": 98.0}


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _sync(dev):
    wp.synchronize_device(dev)


def _rel(a, b):
    """max |a - b| / max(|b|, tiny)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    scale = max(float(np.max(np.abs(b))) if b.size else 0.0, 1e-300)
    return float(np.max(np.abs(a - b)) / scale) if b.size else 0.0


def _dense(A, n):
    """Dense copy of a 6x6-block BSR matrix."""
    nnz = A.nnz_sync()
    off = A.offsets.numpy()[: A.nrow + 1]
    col = A.columns.numpy()[:nnz]
    val = A.values.numpy()[:nnz]
    D = np.zeros((6 * n, 6 * n))
    for i in range(A.nrow):
        for k in range(off[i], off[i + 1]):
            j = col[k]
            D[6 * i:6 * i + 6, 6 * j:6 * j + 6] += val[k]
    return D


def _state(x, nut_offset=4.0, compression=0.0):
    """Smooth non-uniform state (the one of the unit tests); ``compression`` adds -c x to u (Larsson sensor on)."""
    rho = 1 + 0.2 * np.sin(3 * x[:, 0])
    vel = np.stack([0.7 + 0.4 * x[:, 1] ** 2 - compression * x[:, 0], 0.1 * np.cos(2 * x[:, 2]),
                    -0.3 * x[:, 0] * x[:, 1]], 1)
    p = (1 + 0.3 * x[:, 2] ** 2) / 1.4
    nut = nut_offset + 8.0 * (x[:, 1] - 0.4) + 3.0 * np.sin(2 * x[:, 0])
    return primitive_to_conservative(rho, vel, p, nut)


def _memory(dev):
    out = {}
    d = wp.get_device(dev)
    for key in ("total_memory", "free_memory"):
        try:
            out[key] = int(getattr(d, key))
        except Exception:  # noqa: BLE001
            pass
    for fn in ("get_mempool_used_mem_current", "get_mempool_used_mem_high"):
        try:
            out[fn.replace("get_", "")] = int(getattr(wp, fn)(d))
        except Exception:  # noqa: BLE001
            pass
    return out


class Report:
    def __init__(self, path: Path):
        self.path = path
        self.data = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "argv": sys.argv}

    def item(self, stage: str, name: str, fn):
        """Run one item, store its result or its traceback, save the report."""
        print(f"[{stage}] {name} ...", flush=True)
        t0 = time.perf_counter()
        try:
            res = fn()
            ok = True
        except Exception:  # noqa: BLE001
            res = {"error": traceback.format_exc()}
            ok = False
            print(res["error"], flush=True)
        res = dict(res or {})
        res["seconds"] = round(time.perf_counter() - t0, 3)
        res["ok"] = ok and res.get("ok", True)
        self.data.setdefault(stage, {})[name] = res
        self.save()
        flag = "ok" if res["ok"] else "FAILED"
        print(f"[{stage}] {name}: {flag} ({res['seconds']} s) {_brief(res)}", flush=True)
        return res

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=1, default=str))


def _brief(res):
    keys = [k for k in res if k not in ("seconds", "ok", "error", "phases", "history", "memory", "devices")]
    parts = []
    for k in keys[:8]:
        v = res[k]
        parts.append(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}")
    return " ".join(parts)


class PhaseTimer:
    """Exclusive wall time per phase (synchronized), robust to nested calls."""

    def __init__(self, dev):
        self.dev = dev
        self.total = defaultdict(float)
        self.calls = defaultdict(int)
        self._stack = []

    def wrap(self, name, fn):
        def timed(*args, **kwargs):
            _sync(self.dev)
            t0 = time.perf_counter()
            self._stack.append(0.0)
            try:
                return fn(*args, **kwargs)
            finally:
                _sync(self.dev)
                dt = time.perf_counter() - t0
                child = self._stack.pop()
                self.total[name] += dt - child
                self.calls[name] += 1
                if self._stack:
                    self._stack[-1] += dt
        return timed

    def summary(self):
        return {k: {"seconds": round(v, 4), "calls": self.calls[k]} for k, v in sorted(self.total.items())}


def _instrument(disc, timer):
    """Time the discretization phases and the solver building blocks (monkeypatching, undone by the caller)."""
    import rans_warp.solver.ptc as ptc
    from rans_warp.linalg.precond import Preconditioner

    for name in ("coefficients", "residual", "jacobian", "nodal_time_scale", "time_matrix"):
        if hasattr(disc, name):
            setattr(disc, name, timer.wrap(name, getattr(disc, name)))
    saved = (ptc.solve_gmres, Preconditioner.update)
    ptc.solve_gmres = timer.wrap("gmres (incl. preconditioner apply)", saved[0])
    Preconditioner.update = timer.wrap("preconditioner setup", saved[1])

    def restore():
        ptc.solve_gmres, Preconditioner.update = saved
        for name in ("coefficients", "residual", "jacobian", "nodal_time_scale", "time_matrix"):
            disc.__dict__.pop(name, None)
    return restore


# ----------------------------------------------------------------------------
# stages
# ----------------------------------------------------------------------------
def stage_info(rep: Report, dev: str):
    def run():
        def call(name):
            try:
                return str(getattr(wp, name)())
            except Exception as exc:  # noqa: BLE001
                return f"n/a ({type(exc).__name__})"

        out = {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "warp": wp.__version__,
            "cuda_driver": call("get_cuda_driver_version"),
            "cuda_toolkit": call("get_cuda_toolkit_version"),
            "devices": [],
        }
        for d in wp.get_devices():
            out["devices"].append({k: str(getattr(d, k, None)) for k in
                                   ("alias", "name", "arch", "sm_count", "total_memory", "is_cuda", "is_mempool_enabled")})
        if not wp.get_device(dev).is_cuda:
            out["ok"] = False
            out["warning"] = f"{dev} is not a CUDA device"
        return out
    rep.item("info", "environment", run)


@wp.kernel
def _fma64(x: wp.array(dtype=wp.float64), n: int):
    i = wp.tid()
    a0 = x[i]
    a1 = a0 + wp.float64(1.0)
    a2 = a0 + wp.float64(2.0)
    a3 = a0 + wp.float64(3.0)
    b = wp.float64(0.999999)
    c = wp.float64(1.0e-7)
    for _ in range(n):
        a0 = a0 * b + c
        a1 = a1 * b + c
        a2 = a2 * b + c
        a3 = a3 * b + c
    x[i] = a0 + a1 + a2 + a3


@wp.kernel
def _fma32(x: wp.array(dtype=wp.float32), n: int):
    i = wp.tid()
    a0 = x[i]
    a1 = a0 + 1.0
    a2 = a0 + 2.0
    a3 = a0 + 3.0
    b = wp.float32(0.999999)
    c = wp.float32(1.0e-7)
    for _ in range(n):
        a0 = a0 * b + c
        a1 = a1 * b + c
        a2 = a2 * b + c
        a3 = a3 * b + c
    x[i] = a0 + a1 + a2 + a3


@wp.kernel
def _copy6(a: wp.array(dtype=vec6d), b: wp.array(dtype=vec6d)):
    i = wp.tid()
    b[i] = a[i]


def stage_bench(rep: Report, dev: str, quick: bool):
    n_threads = 1 << (18 if quick else 21)
    n_iter = 256

    def flops(kernel, dtype):
        x = wp.ones(n_threads, dtype=dtype, device=dev)
        wp.launch(kernel, dim=n_threads, inputs=[x, 4], device=dev)  # compile and warm up
        _sync(dev)
        best = math.inf
        for _ in range(3):
            t0 = time.perf_counter()
            wp.launch(kernel, dim=n_threads, inputs=[x, n_iter], device=dev)
            _sync(dev)
            best = min(best, time.perf_counter() - t0)
        return 2.0 * 4 * n_iter * n_threads / best / 1e9

    def run_flops():
        g64 = flops(_fma64, wp.float64)
        g32 = flops(_fma32, wp.float32)
        return {"fp64_gflops": round(g64, 1), "fp32_gflops": round(g32, 1), "fp64_over_fp32": round(g64 / g32, 4)}

    def run_bw():
        n = 1 << (20 if quick else 23)
        a = wp.ones(n, dtype=vec6d, device=dev)
        b = wp.empty(n, dtype=vec6d, device=dev)
        wp.launch(_copy6, dim=n, inputs=[a, b], device=dev)
        _sync(dev)
        best = math.inf
        for _ in range(5):
            t0 = time.perf_counter()
            wp.launch(_copy6, dim=n, inputs=[a, b], device=dev)
            _sync(dev)
            best = min(best, time.perf_counter() - t0)
        return {"copy_bandwidth_GBs": round(2 * 48 * n / best / 1e9, 1)}

    rep.item("bench", "fma_throughput", run_flops)
    rep.item("bench", "memory_bandwidth", run_bw)


def _build(kind_eq, mesh, variables, sc_method, device):
    fs = FreeStream(mach=0.7, alpha=5.0, beta=3.0, nut=0.5)
    st = EulerSettings(variables=variables, shock_capturing=sc_method is not None, sc_method=sc_method or "yzbeta")
    if kind_eq == "euler":
        return EulerDiscretization(mesh, fs, {mk.name: "farfield" for mk in mesh.markers}, st, device=device)
    # No-slip walls on the opposite faces ymin/ymax: on adjacent faces, some corner cells of the prism
    # box have every node on a wall (zero wall distance in the whole cell, SA source ~ 1e60), whatever
    # the device. The marker order differs between cell types, so assign by name.
    bcs = {"ymin": "no_slip_isothermal", "ymax": "no_slip_adiabatic"}
    others = [mk.name for mk in mesh.markers if mk.name not in bcs]
    bcs.update(zip(others, ["farfield", "supersonic_outflow", "slip_wall", "pressure_outlet"]))
    gas = ViscousGas(reynolds=5.0)
    walls = dict(wall_temperature=1.2, wall_velocity={"ymax": (0.3, 0.0, -0.1)})  # tangential
    if kind_eq == "ns":
        return NavierStokesDiscretization(mesh, fs, gas, bcs, st, device=device, **walls)
    return RANSDiscretization(mesh, fs, gas, SAModel(), bcs, st, device=device, **walls)


CONFIGS = [
    ("euler", "conservative", "yzbeta"),
    ("euler", "primitive", "larsson"),
    ("ns", "conservative", None),
    ("ns", "primitive", "yzbeta"),
    ("rans", "conservative", None),
    ("rans", "primitive", "larsson"),
]


def stage_consistency(rep: Report, dev: str, quick: bool):
    kinds = ["mixed", "hex"] if quick else KINDS
    n = 3 if quick else 4
    for eq, variables, sc in CONFIGS:
        for kind in kinds:
            def run(eq=eq, variables=variables, sc=sc, kind=kind):
                m = box_mesh(kind, n, perturb=0.2, seed=3)
                out = {}
                res = {}
                for tag, d in (("cpu", "cpu"), ("gpu", dev)):
                    disc = _build(eq, m, variables, sc, d)
                    X = disc.solver_state(_state(m.coords, 0.5 if eq == "rans" else 4.0,
                                                 1.5 if sc == "larsson" else 0.0))
                    co = disc.coefficients(X)
                    R = disc.residual(X, co).numpy()
                    J = _dense(disc.jacobian(X, co), m.n_nodes)
                    res[tag] = {
                        "residual": R, "jacobian": J,
                        "tau": np.concatenate([a.numpy().ravel() for a in co.tau.values()]),
                        "nu": np.concatenate([a.numpy().ravel() for a in co.nu.values()]),
                        "dt": disc.nodal_time_scale(co).numpy(),
                    }
                    if hasattr(disc, "wall_distance"):
                        res[tag]["wall_distance"] = np.where(np.isfinite(disc.wall_distance), disc.wall_distance, 0.0)
                    if tag == "gpu":  # run-to-run spread of the atomic sums
                        R2 = disc.residual(X, disc.coefficients(X)).numpy()
                        out["gpu_repeat_residual"] = _rel(R2, R)
                        out["gpu_repeat_bitwise"] = bool(np.array_equal(R2, R))
                for k in res["cpu"]:
                    out[k] = _rel(res["gpu"][k], res["cpu"][k])
                out["nu_nonzero"] = int(np.count_nonzero(res["cpu"]["nu"]))
                worst = max(v for k, v in out.items() if isinstance(v, float))
                out["ok"] = worst < 1e-10
                return out
            rep.item("consistency", f"{eq}-{variables}-{sc or 'nosc'}-{kind}", run)


def _rans_mms_disc(n, device, variables="primitive"):
    from rans_warp.verification.rans_mms import RANSManufacturedSolution

    ms = RANSManufacturedSolution()
    m = box_mesh("mixed", n, perturb=0.15, seed=n)
    disc = RANSDiscretization(m, FreeStream(mach=ms.mach), ms.gas, ms.turbulence,
                              {mk.name: "dirichlet" for mk in m.markers},
                              EulerSettings(shock_capturing=False, variables=variables),
                              wall_distance=ms.wall_distance(m.coords), device=device)
    disc.set_boundary_state(ms.state(m.coords))
    disc.set_source(ms.source)
    return m, disc, ms


def stage_linalg(rep: Report, dev: str, quick: bool):
    import rans_warp.solver.ptc as ptc
    from rans_warp.linalg.krylov import solve_gmres
    from rans_warp.linalg.precond import ILU_KINDS, Preconditioner
    from rans_warp.linalg.precond import KINDS as PCS

    n = 8 if quick else 14
    cfl = 50.0
    systems = {}
    for tag, d in (("cpu", "cpu"), ("gpu", dev)):
        m, disc, _ = _rans_mms_disc(n, d)
        X = disc.freestream_state()
        co = disc.coefficients(X)
        R = disc.residual(X, co)
        A = disc.pattern.make_matrix(mat66d)
        disc.jacobian(X, co, out=A)
        dts = disc.nodal_time_scale(co)
        wp.launch(ptc._add_pseudo_time_matrix_kernel, dim=m.n_nodes,
                  inputs=[disc.pattern.diagonal_blocks(), disc.volumes, dts, wp.float64(1.0 / cfl),
                          disc.pseudo_time_mask, disc.time_matrix(X)], outputs=[A.values], device=d)
        rhs = wp.array(-R.numpy(), dtype=vec6d, device=d)
        systems[tag] = (m, disc, A, rhs)
    print(f"[linalg] RANS MMS system: {systems['cpu'][0].n_nodes} nodes, CFL {cfl}", flush=True)
    for pc, precision in [(pc, "double") for pc in sorted(PCS)] + [(pc, "single") for pc in ILU_KINDS]:
        def run(pc=pc, precision=precision):
            out = {}
            sol = {}
            for tag, d in (("cpu", "cpu"), ("gpu", dev)):
                m, disc, A, rhs = systems[tag]
                P = Preconditioner(pc, disc.pattern, coords=m.coords if pc.startswith("line") else None,
                                   ilu_precision=precision)
                P.update(A)  # compile and warm up
                _sync(d)
                t0 = time.perf_counter()
                M = P.update(A)
                _sync(d)
                t_setup = time.perf_counter() - t0
                x = wp.zeros_like(rhs)
                solve_gmres(A, rhs, x, tol=1e-8, restart=30, maxiter=300, precond=M)  # warm up
                x.zero_()
                _sync(d)
                t0 = time.perf_counter()
                _, lin = solve_gmres(A, rhs, x, tol=1e-8, restart=30, maxiter=300, precond=M)
                _sync(d)
                out[f"{tag}_setup_s"] = round(t_setup, 4)
                out[f"{tag}_gmres_s"] = round(time.perf_counter() - t0, 4)
                out[f"{tag}_iterations"] = int(lin.iterations)
                out[f"{tag}_converged"] = bool(lin.converged)
                sol[tag] = x.numpy()
            out["solution_rel_diff"] = _rel(sol["gpu"], sol["cpu"])
            out["speedup_gmres"] = round(out["cpu_gmres_s"] / max(out["gpu_gmres_s"], 1e-9), 2)
            out["ok"] = out["cpu_converged"] == out["gpu_converged"] and (
                not out["cpu_converged"] or out["solution_rel_diff"] < 1e-5)
            return out
        rep.item("linalg", pc if precision == "double" else f"{pc}, single-precision factors", run)


def stage_ptc(rep: Report, dev: str, quick: bool):
    from rans_warp.solver.ptc import PTCSettings, solve_ptc
    from rans_warp.verification.euler_mms import euler_mms

    def euler(d):
        ms = euler_mms()
        m = box_mesh("mixed", 4 if quick else 8, perturb=0.15, seed=4)
        disc = EulerDiscretization(m, FreeStream(mach=0.5), {mk.name: "farfield" for mk in m.markers},
                                   EulerSettings(shock_capturing=True), device=d)
        disc.set_boundary_state(ms.state(m.coords))
        disc.set_source(ms.source)
        return disc

    def rans(d):
        return _rans_mms_disc(4 if quick else 8, d)[1]

    for name, build in (("euler-mms-yzbeta", euler), ("rans-mms-primitive", rans)):
        def run(build=build):
            out = {}
            U = {}
            for tag, d in (("cpu", "cpu"), ("gpu", dev)):
                disc = build(d)
                st = PTCSettings(linear_tol=1e-6, rel_tol=1e-10, turbulence_scale=1000.0)
                solve_ptc(disc, disc.freestream_state(), replace(st, max_iterations=1))  # compile
                t0 = time.perf_counter()
                res = solve_ptc(disc, disc.freestream_state(), st)
                _sync(d)
                out[f"{tag}_seconds"] = round(time.perf_counter() - t0, 3)
                out[f"{tag}_steps"] = len(res.history)
                out[f"{tag}_converged"] = bool(res.converged)
                U[tag] = disc.conservative(res.U)
            out["solution_rel_diff"] = _rel(U["gpu"], U["cpu"])
            out["speedup"] = round(out["cpu_seconds"] / max(out["gpu_seconds"], 1e-9), 2)
            out["ok"] = out["cpu_converged"] and out["gpu_converged"] and out["solution_rel_diff"] < 1e-7
            return out
        rep.item("ptc", name, run)


CASES = {
    "oat15a-L1": ("cases/Oat15a/case.toml", "Level-1"),
    "oat15a-L2": ("cases/Oat15a/case.toml", "Level-2"),
    "oat15a-L3": ("cases/Oat15a/case.toml", "Level-3"),
    "w1": ("cases/DPW8-W1/case.toml", None),
}
DEFAULT_STEPS = {"oat15a-L1": 150, "oat15a-L2": 150, "oat15a-L3": 300, "w1": 60}


def _run_case(name: str, d: str, steps: int, verbose: bool):
    from rans_warp.config.case import load_case
    from rans_warp.io.mesh_io import read_mesh
    from rans_warp.post.forces import force_coefficients
    from rans_warp.solver.driver import build_discretization
    from rans_warp.solver.ptc import solve_ptc

    path, level = CASES[name]
    case = load_case(ROOT / path)
    if level is not None:
        f = case.mesh.file
        case = replace(case, mesh=replace(case.mesh, file=f.parent / f.name.replace("Level-1", level)))
    if not case.mesh.file.exists():
        raise FileNotFoundError(f"{case.mesh.file} (grids are not in git; copy them first)")
    case = replace(case, device=d, solver=replace(case.solver, verbose=verbose, **SOLVER_OVERRIDES))
    t0 = time.perf_counter()
    m = read_mesh(case.mesh.file, fix=True, device=d)
    t_read = time.perf_counter() - t0
    mem0 = _memory(d)
    t0 = time.perf_counter()
    disc = build_discretization(case, m)
    _sync(d)
    t_build = time.perf_counter() - t0
    out = {"device": d, "nodes": int(m.n_nodes), "cells": {ct.name: int(c.shape[0]) for ct, c in m.cells.items()},
           "read_s": round(t_read, 2), "setup_s": round(t_build, 2)}

    # one step to compile every kernel (Warp caches them on disk for later runs)
    t0 = time.perf_counter()
    solve_ptc(disc, disc.freestream_state(), replace(case.solver, max_iterations=1, verbose=False))
    _sync(d)
    out["first_step_incl_compile_s"] = round(time.perf_counter() - t0, 2)

    timer = PhaseTimer(d)
    restore = _instrument(disc, timer)
    history = []

    def monitor(it, X):
        if it % 10 and it != steps:
            return None
        c = force_coefficients(disc, X, case.reference)
        return {"CL": c.CL, "CD": c.CD}

    try:
        t0 = time.perf_counter()
        res = solve_ptc(disc, disc.freestream_state(), replace(case.solver, max_iterations=steps), callback=monitor)
        _sync(d)
        wall = time.perf_counter() - t0
    finally:
        restore()
    for h in res.history:
        history.append({"it": h.iteration, "res": h.residual, "cfl": h.cfl, "omega": h.relaxation,
                        "lin": h.linear.iterations, "s": round(h.seconds, 4), **h.extra})
    c = force_coefficients(disc, res.U, case.reference)
    out.update({
        "steps": len(res.history), "converged": bool(res.converged),
        "residual_drop": float(res.residual / res.initial_residual),
        "CL": float(c.CL), "CD": float(c.CD),
        "seconds": round(wall, 2), "seconds_per_step": round(wall / max(len(res.history), 1), 4),
        "phases": timer.summary(), "memory": {"before_setup": mem0, "after": _memory(d)},
        "history": history,
    })
    Path(REPORT_DIR).mkdir(parents=True, exist_ok=True)
    np.save(Path(REPORT_DIR) / f"{name}_{'cpu' if d == 'cpu' else 'gpu'}.npy", disc.conservative(res.U))
    return out


REPORT_DIR = "results/gpu_check"
#: PTCSettings fields overriding the case files (``--solver key=value``)
SOLVER_OVERRIDES: dict = {}


def stage_cases(rep: Report, dev: str, names, steps, cpu_baseline: bool, verbose: bool):
    for name in names:
        n_steps = steps or DEFAULT_STEPS[name]

        def run_gpu(name=name, n_steps=n_steps):
            out = _run_case(name, dev, n_steps, verbose)
            ref = CPU_REFERENCE.get(name)
            if ref is not None and ref[1] is not None and n_steps >= ref[0]:
                out["CL_minus_cpu_reference"] = out["CL"] - ref[1]
                out["CD_minus_cpu_reference"] = out["CD"] - ref[2]
                out["ok"] = abs(out["CL_minus_cpu_reference"]) < 1e-3 and abs(out["CD_minus_cpu_reference"]) < 1e-4
            if ref is not None:
                out["cpu_reference_note"] = ref[3]
            if name in CPU_SECONDS_PER_STEP:
                out["speedup_vs_dev_mac"] = round(CPU_SECONDS_PER_STEP[name] / out["seconds_per_step"], 1)
            return out
        gpu = rep.item("cases", f"{name}-gpu", run_gpu)
        if cpu_baseline:
            def run_cpu(name=name, n_steps=n_steps):
                return _run_case(name, "cpu", n_steps, verbose)
            cpu = rep.item("cases", f"{name}-cpu", run_cpu)
            if "CL" in cpu and "CL" in gpu:
                def cmp(cpu=cpu, gpu=gpu):
                    return {"CL_diff": gpu["CL"] - cpu["CL"], "CD_diff": gpu["CD"] - cpu["CD"],
                            "speedup": round(cpu["seconds_per_step"] / gpu["seconds_per_step"], 2),
                            "steps_cpu": cpu["steps"], "steps_gpu": gpu["steps"]}
                rep.item("cases", f"{name}-compare", cmp)


def main():
    global REPORT_DIR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--stages", default="info,bench,consistency,linalg,ptc,cases")
    ap.add_argument("--cases", default="oat15a-L1,oat15a-L2,oat15a-L3,w1",
                    help=f"comma-separated, from {list(CASES)}")
    ap.add_argument("--steps", type=int, default=0, help="PTC steps per case (default: per case)")
    ap.add_argument("--cpu-baseline", action="store_true", help="also run the cases on the CPU")
    ap.add_argument("--quick", action="store_true", help="smaller meshes and fewer variants")
    ap.add_argument("--verbose", action="store_true", help="print the PTC history of the cases")
    ap.add_argument("--solver", action="append", default=[], metavar="KEY=VALUE",
                    help="override a [solver] (PTCSettings) field of the cases, e.g. cfl_omega_keep=0.2; repeatable")
    ap.add_argument("--out", default=REPORT_DIR)
    args = ap.parse_args()
    REPORT_DIR = args.out
    for item in args.solver:
        key, _, value = item.partition("=")
        try:
            SOLVER_OVERRIDES[key.strip()] = ast.literal_eval(value.strip())
        except (ValueError, SyntaxError):
            SOLVER_OVERRIDES[key.strip()] = value.strip()  # a bare string, e.g. unsteady
    rep = Report(Path(args.out) / "gpu_check.json")
    rep.data["settings"] = vars(args)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    if "info" in stages:
        stage_info(rep, args.device)
    if not wp.get_device(args.device).is_cuda:
        print(f"warning: {args.device} is not a CUDA device; comparisons are CPU against itself", flush=True)
    if "bench" in stages:
        stage_bench(rep, args.device, args.quick)
    if "consistency" in stages:
        stage_consistency(rep, args.device, args.quick)
    if "linalg" in stages:
        stage_linalg(rep, args.device, args.quick)
    if "ptc" in stages:
        stage_ptc(rep, args.device, args.quick)
    if "cases" in stages:
        stage_cases(rep, args.device, [c.strip() for c in args.cases.split(",") if c.strip()], args.steps,
                    args.cpu_baseline, args.verbose)
    rep.data["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    rep.save()
    failed = [f"{s}/{n}" for s, items in rep.data.items() if isinstance(items, dict)
              for n, r in items.items() if isinstance(r, dict) and r.get("ok") is False]
    print(f"\nreport: {rep.path}")
    print("FAILED: " + ", ".join(failed) if failed else "all items ok")


if __name__ == "__main__":
    main()
