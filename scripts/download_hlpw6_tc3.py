"""Download an ANSA grid of HLPW-6 test case 3 (CRM-HLS in the wind tunnel).

The grids are the family H.1.TC3.01 (Cadence) of https://aiaa-hlpw.org/HLPW6/grids_H1TC3_01, one grid per angle of attack:
binary UGRID files in meters with a FUN3D ``.mapbc`` file. They are written to ``cases/HLPW6-TC3/`` and not kept in git.

===== ============ ============ ======== =======
angle nodes        cells        download file
===== ============ ============ ======== =======
10    59.0 million 70.2 million 1.97 GB  3.46 GB
15    59.9 million 71.1 million 1.98 GB  3.51 GB
20    61.1 million 72.5 million 2.03 GB  3.58 GB
25    62.1 million 73.6 million 2.06 GB  3.64 GB
30    63.8 million 75.5 million 2.17 GB  3.74 GB
32    64.1 million 75.8 million 2.18 GB  3.75 GB
35    64.9 million 76.7 million 2.21 GB  3.80 GB
===== ============ ============ ======== =======

Usage::

    python scripts/download_hlpw6_tc3.py [angle] [--force]
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

URL = "https://hlpw6.s3.us-east-1.amazonaws.com/grids/HRLES/H.1.TC3.01/"
TARGET = Path(__file__).resolve().parents[1] / "cases" / "HLPW6-TC3"
ANGLES = (10, 15, 20, 25, 30, 32, 35)


def download(angle: int = 10, target: Path = TARGET, url: str = URL, force: bool = False) -> Path:
    """Download and unpack the grid of one angle unless it is already present; return the ``.ugrid`` path."""
    name = f"CRM_HLS_TC3_a{angle}"
    grid, mapbc = target / f"{name}.b8.ugrid", target / f"{name}.mapbc"
    if grid.exists() and mapbc.exists() and not force:
        print(f"{grid} already present")
        return grid
    target.mkdir(parents=True, exist_ok=True)
    archive = f"{url}{name}_UGRID.tar.gz"
    print(f"downloading {archive}")
    parts = {f.name: f.with_name(f.name + ".part") for f in (grid, mapbc)}
    try:
        with urllib.request.urlopen(archive, timeout=120) as resp, tarfile.open(fileobj=resp, mode="r|gz") as tar:
            # only the two files are taken from the archive, under our own file names
            found = set()
            for member in tar:
                part = parts.get(Path(member.name).name)
                if member.isfile() and part is not None:
                    with open(part, "wb") as fh:
                        shutil.copyfileobj(tar.extractfile(member), fh, 1 << 20)
                    found.add(part)
        if len(found) < len(parts):
            raise RuntimeError(f"{archive} does not hold {' and '.join(parts)}")
        for file in (mapbc, grid):
            parts[file.name].replace(file)
    finally:
        for part in parts.values():
            part.unlink(missing_ok=True)
    print(f"wrote {grid} ({grid.stat().st_size / 1e6:.1f} MB) and {mapbc.name}")
    return grid


def main(argv=None) -> int:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("angle", nargs="?", type=int, default=10, choices=ANGLES, help="angle of attack (default: 10)")
    p.add_argument("--force", action="store_true", help="download again even if the files exist")
    args = p.parse_args(argv)
    download(args.angle, force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
