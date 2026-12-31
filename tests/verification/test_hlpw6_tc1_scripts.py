"""Scripts of the adapted HLPW-6 test case 1 (the meshes themselves need gmsh and a download)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from rans_warp.config.case import load_case
from rans_warp.discretization.euler import BCKind

ROOT = Path(__file__).resolve().parents[2]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_comparison_fits_one_screen(tmp_path, capsys):
    compare = _load("hlpw6_tc1_compare")
    table = tmp_path / "tc1_a10_adaptation.csv"
    wanted = ["", *load_case(ROOT / "cases" / "HLPW6-TC1" / "adapted.toml").adaptation.cells]
    rows = [f"{k},{100000 * k + 5},5000,{n},True,20,1.2,{0.16 - 1e-3 * k},-0.11,{1e-2 if k else ''},2.5" for k, n in enumerate(wanted)]
    table.write_text("index,nodes,cells,wanted,converged,steps,CL,CD,CM,wall_faces,y_plus\n" + "\n".join(rows))
    assert compare.main([str(table)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) <= 35 and max(map(len, lines)) < 150
    assert lines[-1].split()[:2] == [f"{100000 * (len(wanted) - 1) + 5:,}", "1.20000"]
    assert compare.main([str(tmp_path / "none.csv")]) == 1
    capsys.readouterr()
    table.with_suffix(".json").write_text(json.dumps({"flow": {"alpha": 25.0}}))  # the references of the angle of the run
    assert compare.main([str(table)]) == 0
    out = capsys.readouterr().out
    assert "alpha 25 deg" in out and "2.14003" in out and "1.24430" not in out
    assert all(compare.references(float(a)) for a in (10, 15, 20, 25, 30, 35)) and not compare.references(12.0)


def test_finest_meshes_are_those_of_the_table():
    """The range printed is that of the last mesh of each code, except our own grid and the adjoint one (7 million)."""
    compare = _load("hlpw6_tc1_compare")
    last = np.array([rows[-1] for rows in compare.REFERENCE.values() if rows[-1][0] > 1e7])
    for k, name in enumerate(("CL", "CD", "CM"), start=1):
        digits = 5e-5 if name != "CD" else 5.1e-5
        np.testing.assert_allclose(compare.FINE[name], (last[:, k].min(), last[:, k].max()), atol=digits)


def test_markers_of_mesh_and_case_agree():
    meshes = _load("hlpw6_tc1_meshes")
    names = {name for name, _ in meshes.FACES}
    assert len(meshes.FACES) == 73 and len(names) == 37
    case = load_case(ROOT / "cases" / "HLPW6-TC1" / "adapted.toml")
    assert set(case.boundaries) == names
    walls = {n for n, kind in case.boundaries.items() if kind == BCKind.NO_SLIP_ADIABATIC}
    assert walls == names - set(meshes.KINDS)


def test_adapted_case_has_the_flow_of_the_fixed_grid():
    fixed, adapted = (load_case(ROOT / "cases" / "HLPW6-TC1" / f) for f in ("case.toml", "adapted.toml"))
    assert adapted.flow == fixed.flow and adapted.turbulence == fixed.turbulence and adapted.reference == fixed.reference


def test_section_sizes_grow_with_the_distance():
    """A cylinder of radius 1 swept along y: its size on it, then growing linearly up to the largest."""
    gmsh = pytest.importorskip("gmsh", exc_type=ImportError)
    meshes = _load("hlpw6_tc1_meshes")
    gmsh.initialize(["gmsh"], interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.occ.addCylinder(0, 0, 0, 0, 5, 0, 1.0)
        gmsh.model.occ.addRectangle(1.0, 0, 0, 9.0, 5)
        gmsh.model.occ.synchronize()
        names = {t: "SLAT_UPPER" for _, t in gmsh.model.getEntities(2) if gmsh.model.getType(2, t) in ("Cylinder", "Plane")}
        flat = [t for t in names if abs(gmsh.model.occ.getCenterOfMass(2, t)[1] - 2.5) > 1.0]  # the ends of the cylinder
        size = meshes.section_sizes(gmsh, {t: n for t, n in names.items() if t not in flat}, np.array([0.0, 1.0, 0.0]), 100.0, 0.01, 1.0)
        assert size(0.0, 2.0, 1.0) == pytest.approx(2 * np.pi / 100, rel=0.05)
        assert size(3.0, 1.0, 0.0) == pytest.approx(2 * np.pi / 100 + 0.2 * 2.0, rel=0.05)
        assert size(9.5, 1.0, 0.0) == pytest.approx(1.0, rel=0.05)
    finally:
        gmsh.finalize()
