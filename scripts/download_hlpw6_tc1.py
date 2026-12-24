"""Download a HeldenMesh grid of HLPW-6 test case 1 (CRM-HLS, free air).

The grids are the adapted family R.1.TC1.02 (Helden Series 04) of
https://aiaa-hlpw.org/HLPW6/grids_R1TC1_02: binary UGRID files with a FUN3D
``.mapbc`` file. They are written to ``cases/HLPW6-TC1/`` and not kept in git.

===== =========== ============ =========
level nodes       cells        download
===== =========== ============ =========
a     1.1 million 4.2 million  60 MB
b     1.9 million 7.2 million  105 MB
c     4.6 million 16.5 million 244 MB
d     10 million  34 million   521 MB
e     31 million  102 million  1.6 GB
f     107 million 323 million  5.4 GB
g     225 million 732 million  11.4 GB
===== =========== ============ =========

Usage::

    python scripts/download_hlpw6_tc1.py [level] [--force]
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

URL = "https://hlpw6.s3.us-east-1.amazonaws.com/grids/RANS/R.1.TC1.02/"
TARGET = Path(__file__).resolve().parents[1] / "cases" / "HLPW6-TC1"


def download(level: str = "a", target: Path = TARGET, url: str = URL, force: bool = False) -> Path:
    """Download and unpack one grid level unless it is already present; return the ``.ugrid`` path."""
    name = f"h6c1_rans_4{level}_1"
    grid, mapbc = target / f"{name}.b8.ugrid", target / f"{name}.mapbc"
    if grid.exists() and mapbc.exists() and not force:
        print(f"{grid} already present")
        return grid
    target.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url}{grid.name}.tar.gz")
    with urllib.request.urlopen(f"{url}{mapbc.name}", timeout=120) as resp:
        names = resp.read()
    tmp = grid.with_suffix(".part")
    try:
        with urllib.request.urlopen(f"{url}{grid.name}.tar.gz", timeout=120) as resp, \
                tarfile.open(fileobj=resp, mode="r|gz") as tar:
            # only the grid itself is taken from the archive, under our own file name
            member = next((m for m in tar if m.isfile() and Path(m.name).name == grid.name), None)
            if member is None:
                raise RuntimeError(f"No {grid.name} in the archive.")
            with open(tmp, "wb") as fh:
                shutil.copyfileobj(tar.extractfile(member), fh, 1 << 20)
        tmp.replace(grid)
    finally:
        tmp.unlink(missing_ok=True)
    mapbc.write_bytes(names)
    print(f"wrote {grid} ({grid.stat().st_size / 1e6:.1f} MB) and {mapbc.name}")
    return grid


def main(argv=None) -> int:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("level", nargs="?", default="a", choices=list("abcdefg"), help="grid level (default: a)")
    p.add_argument("--force", action="store_true", help="download again even if the files exist")
    args = p.parse_args(argv)
    download(args.level, force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
