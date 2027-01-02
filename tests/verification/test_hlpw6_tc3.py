"""Case file and download script of HLPW-6 test case 3 (CRM-HLS in the wind tunnel)."""

import importlib.util
import tarfile
from pathlib import Path

import pytest

from rans_warp.config.case import load_case

ROOT = Path(__file__).resolve().parents[2]
CASE = ROOT / "cases" / "HLPW6-TC3" / "case.toml"
INCH = 0.0254
#: Surface names of the workshop grids (their .mapbc file gives all of them the number of a viscous wall).
TUNNEL = {"KWT_INLET": "farfield", "KWT_OUTLET": "pressure_outlet", "KWT_INVISCID": "slip_wall", "KWT_WALLS": "slip_wall",
          "KWT_SPLITTER": "no_slip_adiabatic"}
MODEL = ("WING", "FLAP", "FLAP_COVE", "FLAP_BRACKETS", "SLAT", "SLAT_BRACKETS", "ROOT_FAIRING", "RF_NONMETRIC")


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("download_hlpw6_tc3", ROOT / "scripts" / "download_hlpw6_tc3.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_conditions_of_the_test_case():
    """The values of the test case sheet (version 1.1, in inches) on a grid in meters."""
    case = load_case(CASE)
    assert case.flow.mach == 0.142
    assert case.flow.reynolds * 30.0 * INCH == pytest.approx(2.53e6, rel=1e-12)
    ref = case.reference
    assert (ref.area, ref.length) == (pytest.approx(2160.0 * INCH**2), pytest.approx(30.0 * INCH))
    assert tuple(ref.moment_center) == pytest.approx((34.8082 * INCH, 0.0, 0.0))


def test_every_surface_has_its_condition():
    case = load_case(CASE)
    got = {name: getattr(kind, "name", str(kind)).lower() for name, kind in case.boundaries.items()}
    assert got == TUNNEL | dict.fromkeys(MODEL, "no_slip_adiabatic")
    assert set(case.reference.markers) == set(MODEL) - {"RF_NONMETRIC"}  # nor the splitter plate


def test_angle_grid_and_name_belong_together(script, tmp_path):
    """The three lines that the sed command of the case file changes."""
    text = CASE.read_text()
    assert load_case(CASE).mesh.file.name == "CRM_HLS_TC3_a10.b8.ugrid"
    other = tmp_path / "case_a20.toml"
    lines = [line.replace("_a10", "_a20", 1) for line in text.splitlines()]
    other.write_text("\n".join("alpha = 20.0" + s[12:] if s.startswith("alpha = 10.0") else s for s in lines))
    case = load_case(other)
    assert (case.flow.alpha, case.mesh.file.name, case.output.name) == (20.0, "CRM_HLS_TC3_a20.b8.ugrid", "tc3_a20")
    assert 20 in script.ANGLES


def _archive(folder: Path, files: dict[str, bytes]) -> str:
    """An archive like those of the workshop, with a folder inside; returns the address of its folder."""
    source = folder / "CRM_HLS_TC3_a20_UGRID"
    source.mkdir()
    for name, data in files.items():
        (source / name).write_bytes(data)
    with tarfile.open(folder / "CRM_HLS_TC3_a20_UGRID.tar.gz", "w:gz") as tar:
        tar.add(source, arcname=f"./{source.name}")
    return folder.as_uri() + "/"


def test_download(script, tmp_path, capsys):
    url = _archive(tmp_path, {"CRM_HLS_TC3_a20.b8.ugrid": b"grid", "CRM_HLS_TC3_a20.mapbc": b"names", "other": b"x"})
    target = tmp_path / "case"
    grid = script.download(20, target=target, url=url)
    assert grid.read_bytes() == b"grid" and (target / "CRM_HLS_TC3_a20.mapbc").read_bytes() == b"names"
    assert len(list(target.iterdir())) == 2
    capsys.readouterr()
    script.download(20, target=target, url="file:///nowhere/")  # present: nothing is downloaded
    assert "already present" in capsys.readouterr().out


def test_incomplete_archive_leaves_nothing(script, tmp_path):
    url = _archive(tmp_path, {"CRM_HLS_TC3_a20.b8.ugrid": b"grid"})
    target = tmp_path / "case"
    with pytest.raises(RuntimeError, match="does not hold"):
        script.download(20, target=target, url=url)
    assert not list(target.iterdir())
