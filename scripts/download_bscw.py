"""Download the coarse mixed-element grid of the Benchmark Supercritical Wing for ``cases/bscw/case.toml``.

It is the node-centered grid of the second Aeroelastic Prediction Workshop (NASA, 253 MB compressed): 3.0 million nodes, tetrahedra
and prisms, in inches. The grid is not kept in git.

Usage::

    python scripts/download_bscw.py [--force]
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

URL = "https://nescacademy.nasa.gov/src/bscw_coarse_mixed_nc.tar_2.gz"
TARGET = Path(__file__).resolve().parents[1] / "cases" / "bscw" / "bscw_coarse_mixed_nc.cgns"


def main(argv=None) -> int:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--force", action="store_true", help="download again even if the file exists")
    args = p.parse_args(argv)
    if TARGET.exists() and not args.force:
        print(f"{TARGET} already present")
        return 0
    archive, part = TARGET.with_suffix(".tar.gz.part"), TARGET.with_suffix(".part")
    print(f"downloading {URL}")
    try:
        with urllib.request.urlopen(URL, timeout=300) as resp, open(archive, "wb") as fh:
            shutil.copyfileobj(resp, fh)
        with tarfile.open(archive) as tar:  # only the one file, under a name of our own
            member = next((m for m in tar if m.isfile() and Path(m.name).name == TARGET.name), None)
            if member is None:
                raise RuntimeError(f"no {TARGET.name} in the archive")
            with tar.extractfile(member) as src, open(part, "wb") as fh:
                shutil.copyfileobj(src, fh)
        part.replace(TARGET)
    finally:
        archive.unlink(missing_ok=True)
        part.unlink(missing_ok=True)
    print(f"wrote {TARGET} ({TARGET.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
