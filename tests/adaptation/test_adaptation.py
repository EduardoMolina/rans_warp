"""The adaptation loop, its settings and the remeshers (``rans-warp adapt``, milestone M18).

Tucanos and refine are optional: their tests run where ``pytucanos`` can be imported and where ``ref`` is on the ``PATH``
or named by ``RANS_WARP_REF``. The loop itself is tested with a stand-in that returns prepared meshes.
"""

import csv
import json
import os
import re
import shutil
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from rans_warp.adaptation import loop
from rans_warp.adaptation.remesher import (FULL, AdaptationError, TucanosRemesher, _check_result, mach_number, make_remesher,
                                           sharp_edges, wall_cells)
from rans_warp.cli import main
from rans_warp.config.adaptation import AdaptationConfig
from rans_warp.config.case import CaseError, load_case, parse_case
from rans_warp.discretization.distributed import DistributedDiscretization
from rans_warp.io.mesh_io import read_mesh, write_mesh
from rans_warp.mesh.elements import CellType, FaceType
from rans_warp.mesh.generators import box_mesh, flat_plate_mesh, ramp_mesh
from rans_warp.mesh.mesh import UnstructuredMesh
from rans_warp.physics.gas import primitive_to_conservative
from rans_warp.solver.driver import StartState, run_case

REF = os.environ.get("RANS_WARP_REF") or shutil.which("ref")
needs_refine = pytest.mark.skipif(REF is None, reason="refine not found (RANS_WARP_REF)")

WEDGE = """
[mesh]
file = "wedge.lb8.ugrid"
reorder = "rcm"
[flow]
mach = 2.5
[boundaries]
xmin = "supersonic_inflow"
xmax = "supersonic_outflow"
ymin = "slip_wall"
ymax = "farfield"
zmin = "slip_wall"
zmax = "slip_wall"
[discretization]
variables = "primitive"
sc_method = "pressure"
[solver]
rel_tol = 1e-8
preconditioner = "iluk"
linear_tol = 1e-2
linear_restart = 100
line_search_residual = "unsteady"
cfl_initial = 5.0
cfl_growth_min = 1.3
cfl_floor_above = 1e-9
jfnk_below = inf
[reference]
markers = ["ymin"]
[output]
directory = "out"
name = "wedge"
[adaptation]
cells = [{cells}]
"""


def _ramp(nx, ny):
    return ramp_mesh("tet", (nx, ny), length=2.0, height=1.0, ramp_start=0.5, angle=10.0, width=0.15)


@pytest.fixture
def wedge(tmp_path, cpu_device):
    """Writes the wedge case and returns its configuration."""
    write_mesh(tmp_path / "wedge.lb8.ugrid", _ramp(12, 6))

    def make(cells="1000, 2000", **keys):
        text = WEDGE.format(cells=cells) + "".join(f"{k} = {v}\n" for k, v in keys.items())
        (tmp_path / "case.toml").write_text(text)
        return replace(load_case(tmp_path / "case.toml"), device=str(cpu_device))

    return make


@pytest.fixture
def stand_in(monkeypatch):
    """Replaces the remesher by prepared ramp meshes; the state is that of the nearest old node."""
    grids = {1000: (14, 7), 2000: (16, 8), 3000: (18, 9)}
    calls = []

    def remesh(mesh, state, field, cells):
        calls.append(cells)
        new = _ramp(*grids[cells])
        near = np.linalg.norm(new.coords[:, None] - mesh.coords[None], axis=2).argmin(axis=1)
        np.testing.assert_allclose(field, mach_number(state))
        return new, state[near]

    monkeypatch.setattr(loop, "make_remesher", lambda mesh, settings, walls, layers: remesh)
    return calls


# -- settings -----------------------------------------------------------------
@pytest.mark.parametrize("bad, match", [
    ({"cells": ()}, "cells"), ({"cells": (0,)}, "cells"), ({"cells": (10.5,)}, "cells"), ({"remesher": "mmg"}, "remesher"),
    ({"norm": 0}, "norm"), ({"h_min": -1.0}, "h_min"), ({"h_min": 2.0, "h_max": 1.0}, "larger"), ({"gradation": 1.0}, "gradation"),
    ({"restart_cfl": 0.0}, "restart_cfl"), ({"retries": -1}, "retries"), ({"force_window": 1}, "force_window"),
    ({"surface_tol": 0.0}, "surface_tol"), ({"surface": "s.meshb", "remesher": "refine"}, "tucanos"),
    ({"surface_tol": 1e-3, "remesher": "refine"}, "tucanos"), ({"wall_spacing": 1e-3, "remesher": "refine"}, "tucanos"),
    ({"remesh_parts": 0}, "remesh_parts"), ({"remesh_parts": 2, "remesher": "refine"}, "tucanos"),
    ({"wall_spacing": -1.0}, "wall_spacing"), ({"wall_spacing": 1e-3, "h_min": 1e-2}, "h_min must not be larger than wall")])
def test_settings_errors(bad, match):
    with pytest.raises(ValueError, match=match):
        AdaptationConfig(**{"cells": (100,), **bad})


def test_unknown_marker(wedge):
    case = wedge("1000")
    with pytest.raises(AdaptationError, match="unknown markers.*nose"):
        loop.run_adaptation(replace(case, boundaries=case.boundaries | {"nose": "slip_wall"}), verbose=False)


def test_case_section(tmp_path):
    data = {"mesh": {"file": "m.cgns"}, "flow": {"mach": 0.5}}
    assert parse_case(data, tmp_path).adaptation is None
    case = parse_case(data | {"adaptation": {"cells": [10, 20], "norm": 2}}, tmp_path)
    assert case.adaptation == AdaptationConfig((10, 20), norm=2)
    case = parse_case(data | {"adaptation": {"cells": [10], "surface": "s.meshb"}}, tmp_path)
    assert case.adaptation.surface == (tmp_path / "s.meshb").resolve()
    for bad in ({}, {"cells": [10], "size": 3}, {"cells": [-1]}):
        with pytest.raises(CaseError, match="adaptation"):
            parse_case(data | {"adaptation": bad}, tmp_path)


def test_forces_settled():
    s = AdaptationConfig((1,), force_tol=1e-4, force_window=3, force_residual=1e-3)

    def run(cds, residual=1e-4, relaxation=1.0):
        steps = [SimpleNamespace(residual=residual, relaxation=relaxation, extra={"CL": 0.1, "CD": cd, "CM": 0.0}) for cd in cds]
        return SimpleNamespace(history=steps, initial_residual=1.0)

    assert loop.forces_settled(run([1.0, 0.5, 0.50005, 0.50009]), s)
    assert not loop.forces_settled(run([0.5, 0.5]), s)  # too few steps
    assert not loop.forces_settled(run([0.5, 0.5002, 0.5]), s)
    assert not loop.forces_settled(run([0.5] * 3, residual=1e-2), s)
    assert not loop.forces_settled(run([0.5] * 3, relaxation=0.0), s)  # rejected steps do not change the forces
    assert not loop.forces_settled(run([0.5] * 3), replace(s, force_tol=None))


# -- the loop -----------------------------------------------------------------
def test_loop_files_and_table(wedge, stand_in):
    case = wedge()
    r = loop.run_adaptation(case, verbose=False)
    assert r.finished and stand_in == [1000, 2000]
    assert [c.nodes for c in r.cycles] == [_ramp(*n).n_nodes for n in ((12, 6), (14, 7), (16, 8))]
    assert [c.wanted for c in r.cycles] == [None, 1000, 2000]
    assert all(c.converged and c.residual <= 1e-8 and c.attempts == 1 for c in r.cycles)
    with open(r.files["table"]) as f:
        rows = list(csv.DictReader(f))
    assert [int(x["nodes"]) for x in rows] == [c.nodes for c in r.cycles]
    assert float(rows[2]["CD"]) == pytest.approx(r.cycles[2].CD) and r.cycles[2].CD != 0.0
    for c in r.cycles:
        folder = r.directory / f"cycle_{c.index:02d}"
        assert read_mesh(folder / "wedge.lb8.ugrid").n_nodes == c.nodes
        assert (folder / "wedge_restart.h5").is_file() and (folder / "wedge_summary.json").is_file()


def test_interrupted_loop_resumes_to_the_same_result(wedge, stand_in, monkeypatch):
    case = wedge()
    whole = loop.run_adaptation(replace(case, output=replace(case.output, directory=case.output.directory / "whole")), verbose=False)

    class Interrupted(Exception):
        pass

    run_case, runs = loop.run_case, []

    def interrupted(*args, **kwargs):
        runs.append(1)
        if len(runs) == 2:
            raise Interrupted
        return run_case(*args, **kwargs)

    del stand_in[:]
    monkeypatch.setattr(loop, "run_case", interrupted)
    with pytest.raises(Interrupted):
        loop.run_adaptation(case, verbose=False)
    assert stand_in == [1000]
    r = loop.run_adaptation(case, resume=True, verbose=False)
    assert stand_in == [1000, 2000]  # the mesh of the interrupted run is not made again
    assert len(runs) == 4 and r.finished
    for a, b in zip(r.cycles, whole.cycles, strict=True):
        assert (a.nodes, a.steps, a.residual, a.CD) == (b.nodes, b.steps, b.residual, b.CD)


def test_resume_with_more_sizes_and_wrong_cases(wedge, stand_in):
    with pytest.raises(AdaptationError, match="nothing to resume"):
        loop.run_adaptation(wedge("1000"), resume=True, verbose=False)
    first = loop.run_adaptation(wedge("1000"), verbose=False)
    assert first.finished
    with pytest.raises(AdaptationError, match="cells differ"):
        loop.run_adaptation(wedge("2000, 3000"), resume=True, verbose=False)
    case = wedge("1000, 3000")
    with pytest.raises(AdaptationError, match="another mesh or flow"):
        loop.run_adaptation(replace(case, flow=replace(case.flow, mach=2.6)), resume=True, verbose=False)
    r = loop.run_adaptation(case, resume=True, verbose=False)
    assert r.finished and stand_in == [1000, 3000]
    assert r.cycles[:2] == first.cycles


def test_start_from_another_loop(wedge, stand_in, monkeypatch, tmp_path):
    """The next flow condition begins on the last mesh and from the last solution of the loop before."""
    case = wedge("2000", restart_cfl=10.0)
    before = loop.run_adaptation(case, verbose=False)
    state = before.files["state"]
    other = replace(case, flow=replace(case.flow, mach=2.6), output=replace(case.output, directory=tmp_path / "next", name="next"))
    run_case, cfls = loop.run_case, []

    def spy(case, mesh, verbose, start, stop):
        cfls.append(start and start.cfl)
        if len(cfls) == 1:
            raise KeyboardInterrupt
        return run_case(case, mesh, verbose, start, stop=stop)

    monkeypatch.setattr(loop, "run_case", spy)
    with pytest.raises(KeyboardInterrupt):
        loop.run_adaptation(other, verbose=False, start=state)
    r = loop.run_adaptation(other, resume=True, verbose=False)
    assert r.finished and cfls == [10.0] * 3 and stand_in == [2000, 2000]
    assert [c.nodes for c in r.cycles] == [before.cycles[-1].nodes] * 2 and r.cycles[0].wanted is None
    # the same forces as from the free stream on this mesh
    grid = before.directory / "cycle_01" / "wedge.lb8.ugrid"
    fresh = run_case(replace(other, output=replace(other.output, directory=tmp_path / "fresh")), read_mesh(grid, fix=False), False)
    assert r.cycles[0].CD == pytest.approx(fresh.forces.CD, rel=1e-6)
    assert r.cycles[0].CD != pytest.approx(before.cycles[1].CD, rel=1e-2)

    with pytest.raises(AdaptationError, match="not both"):
        loop.run_adaptation(other, resume=True, verbose=False, start=state)
    with pytest.raises(AdaptationError, match="overwritten"):
        loop.run_adaptation(case, verbose=False, start=state)
    with pytest.raises(AdaptationError, match="not the <name>_adaptation.json"):
        loop.run_adaptation(other, verbose=False, start=before.files["table"])
    mapbc = grid.with_name("wedge.mapbc")
    mapbc.write_text(mapbc.read_text().replace("ymin", "slope"))
    with pytest.raises(AdaptationError, match="markers"):
        loop.run_adaptation(other, verbose=False, start=state)
    state.write_text(json.dumps({**json.loads(state.read_text()), "cycles": []}))
    with pytest.raises(AdaptationError, match="no finished mesh"):
        loop.run_adaptation(other, verbose=False, start=state)


def test_run_that_does_not_converge(wedge, stand_in, monkeypatch):
    cfls = []
    run_case = loop.run_case

    def spy(case, mesh, verbose, start, stop):
        cfls.append(case.solver.cfl_initial if start is None else start.cfl)
        return run_case(case, mesh, verbose, start, stop=stop)

    monkeypatch.setattr(loop, "run_case", spy)
    case = wedge("1000", restart_cfl=10.0)
    short = replace(case, solver=replace(case.solver, max_iterations=2))
    r = loop.run_adaptation(short, verbose=False)
    assert not r.finished and r.cycles == [] and cfls == pytest.approx([5.0, 0.5])
    # other solver settings, same mesh
    r = loop.run_adaptation(case, resume=True, verbose=False)
    assert r.finished and len(r.cycles) == 2
    del cfls[:]
    r = loop.run_adaptation(replace(short, adaptation=replace(case.adaptation, require_convergence=False)), verbose=False)
    assert [c.converged for c in r.cycles] == [False, False] and not r.finished
    assert cfls == pytest.approx([5.0, 0.5, 10.0, 1.0])


def test_forces_end_the_runs(wedge, stand_in):
    r = loop.run_adaptation(wedge("1000", force_tol=1e-3, force_window=3, force_residual=0.1), verbose=False)
    assert r.finished and all(c.settled and c.residual > 1e-8 for c in r.cycles)
    summary = json.loads((r.directory / "cycle_01" / "wedge_summary.json").read_text())
    assert summary["stopped"] and not summary["converged"]


def test_partitioned_run_gives_the_same_forces(wedge, stand_in):
    case = wedge("1000")
    one = loop.run_adaptation(case, verbose=False)
    two = loop.run_adaptation(replace(case, parallel=replace(case.parallel, partitions=2, devices=[case.device])), verbose=False)
    assert two.finished
    assert two.cycles[1].CD == pytest.approx(one.cycles[1].CD, rel=1e-6)


def test_start_state_on_partitions(tmp_path, cpu_device):
    """The wall values of an interpolated state are the same with one and with two partitions."""
    mesh = flat_plate_mesh("tet", (2, 4, 4), length=2.0, upstream=0.33, height=1.0, beta_x=2.0, first_spacing=1e-2, width=0.1)
    data = {"mesh": {"file": "unused.cgns"}, "flow": {"equations": "rans", "mach": 0.2, "reynolds": 5e6},
            "boundaries": {"outflow": "pressure_outlet", "top": "pressure_outlet"}, "solver": {"max_iterations": 2},
            "discretization": {"variables": "primitive", "shock_capturing": False}}
    case = replace(parse_case(data, tmp_path), device=str(cpu_device))
    vel = np.zeros((mesh.n_nodes, 3))
    vel[:, 0] = 0.1 + 0.1 * mesh.coords[:, 1]  # not zero at the wall
    U = primitive_to_conservative(1.0 + 0.01 * mesh.coords[:, 0], vel, np.full(mesh.n_nodes, 1 / 1.4), 1e-6)
    runs = [run_case(replace(case, parallel=replace(case.parallel, partitions=n, devices=[case.device]),
                             output=replace(case.output, directory=tmp_path / f"out{n}")), mesh, False, StartState(U, 5.0)) for n in (1, 2)]
    assert isinstance(runs[1].discretization, DistributedDiscretization)
    one, two = (r.solution for r in runs)
    assert two.start_residual == pytest.approx(one.start_residual, rel=1e-10)
    assert two.initial_residual == pytest.approx(one.initial_residual, rel=1e-10)  # the free stream's
    assert one.start_residual != pytest.approx(one.initial_residual, rel=1e-3)
    wall_one, wall_two = (loop._wall_units(case, ["plate"], r) for r in runs)  # the table's y+
    assert wall_one["y_plus"] > 0.0 and wall_two == pytest.approx(wall_one, rel=1e-2)
    assert one.history[0].cfl == two.history[0].cfl == 5.0
    wall = mesh.boundary_nodes(["plate"])
    assert len(wall)
    for r in runs:
        W = r.discretization.conservative(r.solution.U)
        np.testing.assert_allclose(W[wall, 1:4], 0.0, atol=1e-14)
        np.testing.assert_allclose(W[wall, 5], 0.0, atol=1e-14)


def test_command(wedge, stand_in, tmp_path, cpu_device, capsys):
    wedge("1000")
    args = ["--device", str(cpu_device), "adapt", str(tmp_path / "case.toml")]
    assert main([*args, "--resume"]) == 2
    assert "nothing to resume" in capsys.readouterr().err
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "=== cycle 1, attempt 1" in out and "CFL 10" in out
    assert main([*args, "--start", "missing_adaptation.json"]) == 2
    assert "cannot start from" in capsys.readouterr().err
    (tmp_path / "case.toml").write_text(WEDGE.split("[adaptation]")[0])
    assert main(args) == 2
    assert "[adaptation]" in capsys.readouterr().err


# -- remeshers ----------------------------------------------------------------
def test_unsuitable_meshes(monkeypatch):
    s = AdaptationConfig((100,))
    with pytest.raises(AdaptationError, match="tetrahedra only.*hex"):
        make_remesher(box_mesh("hex", 2), s)
    monkeypatch.setitem(__import__("sys").modules, "pytucanos", None)
    with pytest.raises(AdaptationError, match="pytucanos"):
        TucanosRemesher(box_mesh("tet", 2), s)
    with pytest.raises(AdaptationError, match="cannot run"):
        remesh = make_remesher(box_mesh("tet", 2), replace(s, remesher="refine", refine_command="no-such-program"))
        remesh(box_mesh("tet", 2), np.ones((27, 6)), np.ones(27), 100)


def test_bad_meshes_are_refused():
    m = box_mesh("tet", 2)
    U = np.ones((m.n_nodes, 6))
    _check_result(m, U, 1.0)
    tets, faces, marks = m.cells[CellType.TET], m.faces[FaceType.TRI], m.face_markers[FaceType.TRI]

    def mesh(tets=tets, faces=faces, marks=marks):
        return UnstructuredMesh(m.coords, {CellType.TET: tets}, {FaceType.TRI: faces}, {FaceType.TRI: marks}, m.markers)

    with pytest.raises(AdaptationError, match="without a positive volume"):
        _check_result(mesh(tets[:, [1, 0, 2, 3]]), U, 1.0)
    with pytest.raises(AdaptationError, match="changed the volume"):
        _check_result(mesh(tets[:-1]), U, 1.0)
    with pytest.raises(AdaptationError, match="boundary faces"):
        _check_result(mesh(faces=faces[:, ::-1]), U, 1.0)
    with pytest.raises(AdaptationError, match="boundary faces"):
        _check_result(mesh(faces=faces[1:], marks=marks[1:]), U, 1.0)
    with pytest.raises(AdaptationError, match="density"):
        _check_result(m, -U, 1.0)


def _layer(x):
    """A state with a layer of thickness 0.05 at x = 0.5 in the Mach number and a linear density."""
    vel = np.zeros((len(x), 3))
    vel[:, 0] = 0.5 + 0.2 * np.tanh((x[:, 0] - 0.5) / 0.05)
    return primitive_to_conservative(1.0 + 0.1 * x[:, 1], vel, np.full(len(x), 0.7))


class _MetricOnly:
    """The serial remesher without its remeshing, for runs that must not use it."""

    def __init__(self, cls):
        self.cls = cls

    def __getattr__(self, name):
        return getattr(self.cls, name)


def _interpolation_error(mesh):
    """L^4 norm of the interpolation error of the Mach number of :func:`_layer` at the cell centers."""
    x = mesh.coords[mesh.cells[CellType.TET]]
    volume = np.abs(np.linalg.det(x[:, 1:] - x[:, :1])) / 6.0
    linear = mach_number(_layer(mesh.coords))[mesh.cells[CellType.TET]].mean(axis=1)
    return (volume * (linear - mach_number(_layer(x.mean(axis=1)))) ** 4).sum() ** 0.25


@pytest.mark.parametrize("remesher, parts", [("tucanos", 1), ("tucanos", 3), pytest.param("refine", 1, marks=needs_refine)])
def test_remesher(remesher, parts, monkeypatch):
    """Markers and planes are kept, linear fields are interpolated exactly, the interpolation error of the layer drops."""
    if remesher == "tucanos":
        tuc = pytest.importorskip("pytucanos")
    mesh = box_mesh("tet", 8)
    remesh = make_remesher(mesh, AdaptationConfig((6000,), remesher, refine_command=REF or "ref", remesh_parts=parts))
    if parts > 1:
        assert bool(remesh.warnings) != tuc.HAVE_METIS
        monkeypatch.setattr(TucanosRemesher, "PART_NODES", 200)
        monkeypatch.setattr(tuc, "Remesher3dAniso", _MetricOnly(tuc.Remesher3dAniso))
    U = _layer(mesh.coords)
    new, V = remesh(mesh, U, mach_number(U), 6000)
    assert new.n_cells == pytest.approx(6000, rel=0.25)
    assert [m.name for m in new.markers] == [m.name for m in mesh.markers]
    for m, (axis, value) in {"xmin": (0, 0.0), "xmax": (0, 1.0), "ymin": (1, 0.0), "zmax": (2, 1.0)}.items():
        np.testing.assert_allclose(new.coords[new.boundary_nodes([m]), axis], value, atol=1e-9)
    np.testing.assert_allclose(V[:, 0], 1.0 + 0.1 * new.coords[:, 1], atol=1e-8)

    again, _ = remesh(new, _layer(new.coords), mach_number(_layer(new.coords)), 6000)
    uniform = box_mesh("tet", 11)
    assert again.n_cells < uniform.n_cells
    assert _interpolation_error(again) < 0.1 * _interpolation_error(uniform)  # measured: 0.04 (Tucanos), 0.02 (refine)


def _bump(n, radius=1.0):
    """The unit cube with a cylindrical bottom of the given radius around the y axis (marker ``zmin``)."""
    m = box_mesh("tet", n)
    x = m.coords.copy()
    x[:, 2] += (1.0 - x[:, 2]) * (np.sqrt(radius**2 - (x[:, 0] - 0.5) ** 2) - np.sqrt(radius**2 - 0.25))
    return UnstructuredMesh(x, m.cells, m.faces, m.face_markers, m.markers)


def _off_cylinder(points, radius=1.0):
    center = np.sqrt(radius**2 - 0.25)
    return np.abs(np.hypot(points[:, 0] - 0.5, points[:, 2] + center) - radius).max()


def test_curved_surface(tmp_path):
    """Nodes on the triangles of the surface file, faces within the tolerance; without them the facets of the first mesh stay."""
    pytest.importorskip("pytucanos")
    write_mesh(tmp_path / "fine.meshb", _bump(48))
    first = _bump(4)
    off = {}
    for name, extra in {"file": {"surface": tmp_path / "fine.meshb", "surface_tol": 1e-3}, "first": {}}.items():
        remesh = make_remesher(first, AdaptationConfig((8000,), h_min=0.01, h_max=0.3, **extra))
        assert remesh.warnings == []
        assert [first.markers[i].name for i in remesh.walls] == ["zmin"]  # the flat ones have nothing to follow
        mesh, U = first, _layer(first.coords)
        for _ in range(2):
            mesh, U = remesh(mesh, U, mach_number(_layer(mesh.coords)), 8000)
        faces = mesh.coords[mesh.faces[FaceType.TRI][mesh.face_markers[FaceType.TRI] == mesh.marker_index("zmin")]]
        off[name] = _off_cylinder(faces.reshape(-1, 3)), _off_cylinder(faces.mean(axis=1)), *remesh.distance(mesh)
    nodes, centers, d_nodes, d_centers = off["file"]
    fine = (1 / 48 / np.cos(np.radians(30.0))) ** 2 / 8  # the edges of the file from the cylinder, where it is steepest
    assert nodes < 1.01 * fine and d_nodes < 1e-8
    assert centers < 1.5e-3 and d_centers == pytest.approx(centers, abs=1.01 * fine)
    assert off["first"][0] > 5e-3 and off["first"][2] < 1e-8  # up to 0.01: on the facets, not on the cylinder


def test_surface_errors(tmp_path):
    pytest.importorskip("pytucanos")
    first = _bump(3)
    with pytest.raises(AdaptationError, match="not found"):
        make_remesher(first, AdaptationConfig((100,), surface=tmp_path / "none.meshb"))
    write_mesh(tmp_path / "quads.lb8.ugrid", box_mesh("hex", 2))
    with pytest.raises(AdaptationError, match="triangles"):
        make_remesher(first, AdaptationConfig((100,), surface=tmp_path / "quads.lb8.ugrid"))
    m = _bump(4)
    markers = [replace(k, name="other") if k.name == "zmin" else k for k in m.markers]
    write_mesh(tmp_path / "names.meshb", UnstructuredMesh(m.coords, m.cells, m.faces, m.face_markers, markers))
    with pytest.raises(AdaptationError, match="markers zmin of the first mesh; its markers are other, xmax"):
        make_remesher(first, AdaptationConfig((100,), surface=tmp_path / "names.meshb"))
    remesh = make_remesher(first, AdaptationConfig((500,), surface_tol=1e-6), ["zmin"])
    with pytest.raises(AdaptationError, match="alone needs about .* cells, more than the 500"):
        remesh(first, _layer(first.coords), mach_number(_layer(first.coords)), 500)


def test_tolerance_without_curved_walls():
    pytest.importorskip("pytucanos")
    mesh = box_mesh("tet", 6)
    U, results = _layer(mesh.coords), []
    for tol in (None, 1e-6):
        remesh = make_remesher(mesh, AdaptationConfig((6000,), surface_tol=tol))
        results.append(remesh(mesh, U, mach_number(U), 6000)[0])
        assert remesh.walls == [] and remesh.distance(results[-1]) == (0.0, 0.0)
    np.testing.assert_array_equal(results[0].coords, results[1].coords)
    with pytest.raises(AdaptationError, match="no metric with 300 cells .* h_max = 0.25"):
        remesh(mesh, U, mach_number(U), 300)


def test_wall_spacing():
    """The cells at two walls get lower by a bounded factor, down to the wanted height; edges along the walls stay long."""
    pytest.importorskip("pytucanos")
    mesh = box_mesh("tet", 6)
    layers = ["zmin", "xmin"]
    remesh = make_remesher(mesh, AdaptationConfig((20000,), wall_spacing=1e-3), [], layers)
    median = []
    for _ in range(3):
        U = _layer(mesh.coords)
        mesh, _ = remesh(mesh, U, mach_number(U), 20000)
        assert remesh.spacing == 1e-3
        median.append([np.median(wall_cells(mesh, mesh.marker_index(m))[1]) for m in layers])
    start = 1.0 / 6.0
    for h in np.transpose(median):
        assert start / 12.0 < h[0] < start / 3.0 and h[0] / 12.0 < h[1] < h[0] / 2.0  # measured: 7 and 8 times
        assert 0.5e-3 < h[2] < 1.5e-3
    faces, height = wall_cells(mesh, mesh.marker_index("zmin"))
    edges = np.linalg.norm(mesh.coords[faces] - mesh.coords[np.roll(faces, 1, axis=1)], axis=2)
    assert np.median(edges) > 30.0 * np.median(height)
    assert np.median(wall_cells(mesh, mesh.marker_index("zmax"))[1]) > 0.03


def test_wall_spacing_yields_to_the_number_of_cells(caplog):
    pytest.importorskip("pytucanos")
    mesh = _bump(6)
    U = _layer(mesh.coords)
    with pytest.raises(AdaptationError, match="no-slip wall"):
        make_remesher(mesh, AdaptationConfig((1,), wall_spacing=1e-3))
    height = []
    for cells in (6000, 24000):
        new, remesh = mesh, make_remesher(mesh, AdaptationConfig((cells,), wall_spacing=1e-5), None, ["zmin"])
        for _ in range(5):
            new, _ = remesh(new, _layer(new.coords), mach_number(_layer(new.coords)), cells)
        assert new.n_cells < 1.5 * cells
        height.append((remesh.spacing, np.median(wall_cells(new, new.marker_index("zmin"))[1])))
    assert height[0][0] > 2.0 * height[1][0] > 2e-5 and height[0][1] > 2.0 * height[1][1]

    # Tucanos' warning about the gradation comes only from the final metric, not from that of the walls with its jump to h_max
    jumps = [float(re.search(r"max gradation: ([-+.e0-9]+)", m).group(1)) for m in caplog.messages if "gradation" in m]
    assert max(jumps, default=0.0) < 100.0


def test_trailing_edge_is_not_a_corner():
    """Two walls with nearly opposite normals ask for low cells in one direction, two perpendicular ones in both."""
    pytest.importorskip("pytucanos")
    m = box_mesh("tet", 4)
    for shear, directions in ((0.0, 2), (4.0, 1)):  # zmin and xmin at 90 and at 14 degrees
        x = m.coords.copy()
        x[:, 0] += shear * x[:, 2]
        mesh = UnstructuredMesh(x, m.cells, m.faces, m.face_markers, m.markers)
        remesh = make_remesher(mesh, AdaptationConfig((100,), wall_spacing=0.5, h_max=10.0), [], ["zmin", "xmin"])
        size = 1.0 / np.sqrt(np.linalg.eigvalsh(remesh._spacing_metric(mesh, 0.5)[:, FULL]))
        edge = np.intersect1d(mesh.boundary_nodes(["zmin"]), mesh.boundary_nodes(["xmin"]))
        other = np.setdiff1d(mesh.boundary_nodes(["zmin"]), edge)
        np.testing.assert_allclose(size[edge], [[10.0] * (3 - directions) + [0.5] * directions] * len(edge), rtol=0.01)
        np.testing.assert_allclose(size[other], [[10.0, 10.0, 0.5]] * len(other), rtol=0.01)


def test_sharp_edges():
    """Between markers they are not reported; with one marker for the whole cube all twelve are."""
    m = box_mesh("tet", 3)
    assert sharp_edges(m) == {}
    one = {ft: np.zeros_like(k) for ft, k in m.face_markers.items()}
    cube = UnstructuredMesh(m.coords, m.cells, m.faces, one, m.markers[:1])
    assert sharp_edges(cube) == {m.markers[0].name: pytest.approx(12.0)}
    flipped = {FaceType.TRI: np.where(np.arange(len(one[FaceType.TRI]))[:, None] % 3 == 0, m.faces[FaceType.TRI][:, ::-1],
                                      m.faces[FaceType.TRI])}
    assert sharp_edges(UnstructuredMesh(m.coords, m.cells, flipped, one, m.markers[:1])) == sharp_edges(cube)
    if __import__("importlib").util.find_spec("pytucanos"):
        assert "divide it there" in make_remesher(cube, AdaptationConfig((100,))).warnings[0]


@pytest.mark.slow
@pytest.mark.parametrize("remesher", ["tucanos", pytest.param("refine", marks=needs_refine)])
def test_wedge_with_remesher(wedge, remesher):
    if remesher == "tucanos":
        pytest.importorskip("pytucanos")
    case = wedge("6000", remesher=f'"{remesher}"', refine_command=f'"{REF or "ref"}"')
    r = loop.run_adaptation(case, verbose=False)
    assert r.finished
    exact = (1.86391 - 1.0) / (0.5 * 1.4 * 2.5**2) * 1.5 * np.tan(np.radians(10.0)) * 0.15  # over the ramp, area 1
    errors = [abs(c.CD / exact - 1.0) for c in r.cycles]
    # measured 1.3 % (Tucanos) and 1.2 % (refine); 0.2 % after three adaptations to 42,400 cells
    assert errors[1] < 0.02 and errors[1] < 0.5 * errors[0], errors
    if remesher == "tucanos":
        assert all(c.wall_nodes < 1e-9 for c in r.cycles)
        assert r.cycles[0].wall_faces < 1e-9 < r.cycles[1].wall_faces < 3e-3  # cuts the corner, which is inside a marker
        assert "wall_faces" in r.files["table"].read_text().splitlines()[0]
    else:
        assert r.cycles[1].wall_faces is None


@pytest.mark.slow
@pytest.mark.parametrize("remesher, spacing", [("tucanos", None), ("tucanos", 1e-5), pytest.param("refine", None, marks=needs_refine)])
def test_turbulent_plate(tmp_path, cpu_device, remesher, spacing):
    """From a grid without boundary layer to within 10 % of the drag on finer grids, 0.00286 with either remesher."""
    if remesher == "tucanos":
        pytest.importorskip("pytucanos")
    write_mesh(tmp_path / "plate.lb8.ugrid", flat_plate_mesh("tet", (4, 12, 14), length=2.0, upstream=0.33, height=1.0, beta_x=2.0,
                                                             first_spacing=5e-4, width=0.05))
    (tmp_path / "plate.toml").write_text("""
[mesh]
file = "plate.lb8.ugrid"
reorder = "rcm"
[flow]
equations = "rans"
mach = 0.2
reynolds = 5e6
[boundaries]
outflow = "pressure_outlet"
top = "pressure_outlet"
[discretization]
variables = "primitive"
shock_capturing = false
viscous_strong_residual = false
[solver]
rel_tol = 1e-9
abs_tol = 1e-16
max_iterations = 100
preconditioner = "iluk"
linear_tol = 1e-2
linear_restart = 200
linear_maxiter = 400
line_search_residual = "unsteady"
cfl_growth_min = 1.3
cfl_floor_above = 1e-9
cfl_omega_keep = 0.1
turbulence_scale = 1000.0
[reference]
area = 0.1
[output]
directory = "out"
[adaptation]
cells = [9000, 15000]
h_max = 0.3
h_min = 1e-6
restart_cfl = 100.0
""")
    case = replace(load_case(tmp_path / "plate.toml"), device=str(cpu_device))
    case = replace(case, adaptation=replace(case.adaptation, remesher=remesher, refine_command=REF or "ref", wall_spacing=spacing))
    r = loop.run_adaptation(case, verbose=False)
    assert r.finished and all(c.steps < 40 for c in r.cycles)
    errors = [abs(c.CD / 0.00286 - 1.0) for c in r.cycles]
    assert errors[2] < 0.1 and errors[2] < errors[1] < errors[0], errors
    # local friction coefficient of about the mean one, CD without the area ratio; the fluid at the wall is as in the free stream
    y_plus = [c.wall_height * 5e6 * np.sqrt(c.CD / 2.0) for c in r.cycles]
    np.testing.assert_allclose([c.y_plus for c in r.cycles], y_plus, rtol=0.25)
