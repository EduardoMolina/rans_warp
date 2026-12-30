"""PTC on partitioned meshes (milestone M7), with partitions on one device.

* the serial solver is unchanged by the backend refactor (bitwise histories
  are checked against the pre-refactor code in the commit that introduced
  it; here: the same results through both entry points);
* one partition takes the serial steps;
* several partitions converge to the serial solution with only the
  preconditioner different (Euler MMS with SER; RANS with the Ahrabi-Mavriplis
  controller, ILUB, dual CFL, JFNK, primitive unknowns and turbulence scaling);
* a run case with ``[parallel]`` gives the serial forces.
"""

import csv

import numpy as np
import pytest

from rans_warp.config.case import CaseError, load_case, parse_case
from rans_warp.discretization.distributed import DistributedDiscretization, rans_factory
from rans_warp.discretization.euler import EulerDiscretization, EulerSettings
from rans_warp.discretization.rans import RANSDiscretization
from rans_warp.io.mesh_io import write_mesh
from rans_warp.mesh.generators import box_mesh, flat_plate_mesh
from rans_warp.mesh.partition import partition_mesh
from rans_warp.physics.gas import FreeStream
from rans_warp.physics.sa_neg import SAModel
from rans_warp.physics.viscous import ViscousGas
from rans_warp.solver.driver import partition_overlap, run_case
from rans_warp.solver.ptc import PTCSettings, solve_ptc
from rans_warp.verification.euler_mms import euler_mms


def _euler(mesh, dev, variables="conservative"):
    ms = euler_mms()
    d = EulerDiscretization(mesh, FreeStream(mach=0.5), {mk.name: "farfield" for mk in mesh.markers},
                            EulerSettings(variables=variables), device=dev)
    d.set_boundary_state(ms.state(mesh.coords))
    d.set_source(ms.source)
    return d


@pytest.fixture(scope="module")
def mesh():
    return box_mesh("mixed", 5, perturb=0.15, seed=5)


SETTINGS = {
    "ser": PTCSettings(linear_tol=1e-6),
    "ahrabi": PTCSettings(linear_tol=1e-6, controller="ahrabi", turbulence_scale=10.0, cfl_cap=50.0,
                          preconditioner="ilub"),
}


@pytest.mark.parametrize("variables,controller", [("conservative", "ser"), ("primitive", "ahrabi")])
def test_one_partition_takes_the_serial_steps(mesh, cpu_device, variables, controller):
    st = SETTINGS[controller]
    serial = _euler(mesh, cpu_device, variables)
    rs = solve_ptc(serial, serial.freestream_state(), st)
    dd = DistributedDiscretization(partition_mesh(mesh, 1, overlap=1), lambda p, dev: _euler(p.mesh, dev, variables),
                                   [cpu_device])
    rd = solve_ptc(dd, dd.freestream_state(), st)
    assert rs.converged and rd.converged
    assert [h.linear.iterations for h in rd.history] == [h.linear.iterations for h in rs.history]
    np.testing.assert_allclose([h.cfl for h in rd.history], [h.cfl for h in rs.history], rtol=1e-10)
    # the absolute part is round-off: the last residual compared is 3.5e-10, and a serial run from the free stream with its
    # last digit changed moves it by up to 5e-16, 1.3e-6 of its value
    np.testing.assert_allclose([h.residual for h in rd.history[:-2]], [h.residual for h in rs.history[:-2]],
                               rtol=1e-6, atol=1e-14)
    assert np.abs(rd.U.numpy() - rs.U.numpy()).max() < 1e-12


@pytest.mark.parametrize("n_parts", [3, 6])
def test_partitions_converge_to_the_serial_solution(mesh, cpu_device, n_parts):
    st = SETTINGS["ser"]
    serial = _euler(mesh, cpu_device)
    rs = solve_ptc(serial, serial.freestream_state(), st)
    pm = partition_mesh(mesh, n_parts, overlap=2)
    dd = DistributedDiscretization(pm, lambda p, dev: _euler(p.mesh, dev), [cpu_device])
    rd = solve_ptc(dd, dd.freestream_state(), st)
    assert rd.converged
    assert len(rd.history) <= len(rs.history) + 2
    assert max(h.linear.iterations for h in rd.history) < st.linear_maxiter
    U = rd.U.numpy()
    assert np.abs(U - rs.U.numpy()).max() < 1e-8
    for p, a in zip(pm.parts, rd.U.parts):  # consistent halos
        assert np.array_equal(a.numpy(), U[p.global_nodes])


def test_schwarz_overlap_is_capped(mesh, cpu_device):
    """Subdomain rows of the outermost level lack cells: they are never used."""
    from rans_warp.linalg.distributed import AdditiveSchwarz

    dd = DistributedDiscretization(partition_mesh(mesh, 3, overlap=2), lambda p, dev: _euler(p.mesh, dev),
                                   [cpu_device])
    assert AdditiveSchwarz("ilu0", dd.patterns, dd.layout, overlap=5).overlap == 1


def test_rans_ahrabi_strategy_on_partitions(cpu_device):
    """SA-neg flat plate with the ONERA M6 solver strategy, serial vs 3 partitions."""
    m = flat_plate_mesh("hex", (2, 8, 8))
    bcs = {"plate": "no_slip_adiabatic", "symmetry": "slip_wall", "side": "slip_wall", "inflow": "farfield",
           "outflow": "pressure_outlet", "top": "farfield"}
    kw = dict(freestream=FreeStream(mach=0.3), gas=ViscousGas(reynolds=2.0e4), turbulence=SAModel(), bcs=bcs,
              settings=EulerSettings(variables="primitive", shock_capturing=False))
    st = PTCSettings(controller="ahrabi", preconditioner="ilub", cfl_cap=100.0, cfl_initial=5.0, jfnk=True,
                     jfnk_below=1e-2, turbulence_scale=100.0, linear_tol=1e-4, rel_tol=1e-8, max_iterations=80)
    serial = RANSDiscretization(m, **kw, device=cpu_device)
    rs = solve_ptc(serial, serial.freestream_state(), st)
    pm = partition_mesh(m, 3, overlap=3)
    dd = DistributedDiscretization(pm, rans_factory(m, **kw), [cpu_device])
    assert np.allclose(dd.wall_distance, serial.wall_distance)
    assert np.array_equal(dd.wall_nodes, serial.wall_nodes)
    rd = solve_ptc(dd, dd.freestream_state(), st)
    assert rs.converged and rd.converged
    assert any(h.operator == "jfnk" for h in rd.history)
    assert any(h.cfl > st.cfl_cap for h in rd.history)  # dual-CFL preconditioner used
    assert len(rd.history) <= len(rs.history) + 5
    Us, Ud = serial.conservative(rs.U), dd.conservative(rd.U)
    assert np.abs(Ud - Us).max() <= 1e-6 * np.abs(Us).max()
    Ps, Vs, As = serial.wall_forces(rs.U)
    Pd, Vd, Ad = dd.wall_forces(rd.U)
    np.testing.assert_allclose(Ad, As, rtol=1e-12)
    np.testing.assert_allclose(Vd, Vs, atol=1e-6 * np.abs(Vs).max())
    np.testing.assert_allclose(dd.eddy_viscosity(rd.U), serial.eddy_viscosity(rs.U),
                               atol=1e-5 * serial.eddy_viscosity(rs.U).max())


def test_residual_smoothing_is_refused(mesh, cpu_device):
    dd = DistributedDiscretization(partition_mesh(mesh, 2, overlap=1), lambda p, dev: _euler(p.mesh, dev),
                                   [cpu_device])
    with pytest.raises(ValueError, match="smoothing"):
        solve_ptc(dd, dd.freestream_state(), PTCSettings(irs_coefficient=1.0))


# ----------------------------------------------------------------------------
# case files and the run driver
# ----------------------------------------------------------------------------
CASE = """
[mesh]
file = "plate.su2"

[flow]
equations = "navier_stokes"
mach = 0.3
reynolds = 500.0
viscosity_law = "constant"

[boundaries]
plate = "no_slip_isothermal"
symmetry = "slip_wall"
side = "slip_wall"
inflow = "farfield"
outflow = "farfield"
top = "farfield"

[walls.plate]
temperature = 1.05

[discretization]
shock_capturing = false

[solver]
max_iterations = 40
rel_tol = 1e-8
preconditioner = "line_gs"

[output]
directory = "out"
name = "plate"

[runtime]
device = "cpu"
"""


def test_parallel_section():
    base = {"mesh": {"file": "x.su2"}}
    case = parse_case({**base, "parallel": {"partitions": 4, "method": "metis", "devices": "cpu"}})
    assert case.parallel.partitions == 4 and case.parallel.method == "metis" and case.parallel.devices == "cpu"
    assert parse_case(base).parallel.partitions == 1
    for bad in ({"partitions": 0}, {"method": "x"}, {"overlap": 0}, {"nodes": 2}):
        with pytest.raises(CaseError):
            parse_case({**base, "parallel": bad})
    with pytest.raises(CaseError, match="irs"):
        parse_case({**base, "parallel": {"partitions": 2}, "solver": {"irs_coefficient": 1.0}})
    # cell layers: exact viscous rows (3), or Schwarz overlap + 1, or as given
    ns = {**base, "flow": {"equations": "navier_stokes", "reynolds": 10.0, "mach": 0.3}}
    assert partition_overlap(parse_case(ns)) == 3
    assert partition_overlap(parse_case(base)) == 2
    assert partition_overlap(parse_case({**base, "solver": {"schwarz_overlap": 0}})) == 1
    assert partition_overlap(parse_case({**base, "parallel": {"overlap": 4}})) == 4


def test_run_case_on_partitions(tmp_path):
    write_mesh(tmp_path / "plate.su2", flat_plate_mesh("hex", (3, 6, 6)))
    (tmp_path / "case.toml").write_text(CASE)
    serial = run_case(load_case(tmp_path / "case.toml"), verbose=False)
    text = CASE.replace('name = "plate"', 'name = "parts"') + '\n[parallel]\npartitions = 3\ndevices = "cpu"\n'
    (tmp_path / "case.toml").write_text(text)
    part = run_case(load_case(tmp_path / "case.toml"), verbose=False)
    assert serial.solution.converged and part.solution.converged
    assert abs(len(part.solution.history) - len(serial.solution.history)) <= 2
    for k, v in serial.forces.as_dict().items():
        assert abs(part.forces.as_dict()[k] - v) < 1e-7 * max(1.0, abs(serial.forces.CD))
    assert set(part.files) == set(serial.files)
    import json

    assert json.loads(part.files["summary"].read_text())["partitions"] == 3
    with open(part.files["history"]) as fh:
        assert len(list(csv.DictReader(fh))) == len(part.solution.history) + 1
    # a partitioned run continues from a restart file
    text = text.replace("max_iterations = 40", "max_iterations = 40\nrestart = 'out/plate_restart.h5'")
    (tmp_path / "case.toml").write_text(text.replace('name = "parts"', 'name = "again"'))
    again = run_case(load_case(tmp_path / "case.toml"), verbose=False)
    assert again.solution.converged and len(again.solution.history) == 0
    assert again.solution.first_iteration == serial.solution.iteration


@pytest.mark.multigpu
def test_ptc_on_several_gpus(mesh):
    import warp as wp

    devices = wp.get_cuda_devices()
    st = SETTINGS["ser"]
    serial = _euler(mesh, "cpu")
    rs = solve_ptc(serial, serial.freestream_state(), st)
    dd = DistributedDiscretization(partition_mesh(mesh, len(devices), overlap=2), lambda p, dev: _euler(p.mesh, dev),
                                   devices)
    rd = solve_ptc(dd, dd.freestream_state(), st)
    assert rd.converged
    assert np.abs(rd.U.numpy() - rs.U.numpy()).max() < 1e-8
