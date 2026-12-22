"""Download the ONERA M6 grids of the SU2 tutorials and test cases.

The inviscid grid (``mesh_ONERAM6_inv_ffd.su2``, tetrahedra, about 108k nodes) is
written to ``cases/onera_m6/``; it is not kept in git. Markers:
``LOWER_SIDE``, ``UPPER_SIDE``, ``TIP`` (wing), ``SYMMETRY_FACE`` and
``XNORMAL_FACES``, ``YNORMAL_FACE``, ``ZNORMAL_FACES`` (far field).

``--turbulent`` downloads the RANS grid instead
(``mesh_ONERAM6_turb_hexa_43008.su2``, 43,008 hexahedra), used by
``cases/onera_m6/turb_hexa.toml``.

Usage::

    python scripts/download_onera_m6.py [--turbulent] [--force]
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/su2code/Tutorials/master/compressible_flow/Inviscid_ONERAM6/mesh_ONERAM6_inv_ffd.su2"
TARGET = Path(__file__).resolve().parents[1] / "cases" / "onera_m6" / "mesh_ONERAM6_inv_ffd.su2"
TURBULENT_URL = "https://raw.githubusercontent.com/su2code/TestCases/master/rans/oneram6/mesh_ONERAM6_turb_hexa_43008.su2"
TURBULENT_TARGET = TARGET.with_name("mesh_ONERAM6_turb_hexa_43008.su2")


def download(target: Path = TARGET, url: str = URL, force: bool = False) -> Path:
    """Download the grid unless it is already present; return its path."""
    if target.exists() and not force:
        print(f"{target} already present")
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".part")
    print(f"downloading {url}")
    with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as fh:
        shutil.copyfileobj(resp, fh)
    with open(tmp) as fh:
        head = fh.read(4096)
    if "NDIME" not in head:
        tmp.unlink()
        raise RuntimeError("The download is not an SU2 mesh file.")
    tmp.replace(target)
    print(f"wrote {target} ({target.stat().st_size / 1e6:.1f} MB)")
    return target


def main(argv=None) -> int:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--force", action="store_true", help="download again even if the file exists")
    p.add_argument("--turbulent", action="store_true", help="the RANS grid of cases/onera_m6/turb_hexa.toml")
    args = p.parse_args(argv)
    if args.turbulent:
        download(TURBULENT_TARGET, TURBULENT_URL, force=args.force)
    else:
        download(force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
