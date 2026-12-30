"""Download a HeldenMesh grid of DPW-8 scatter test case 2 (CRM wing-body, cruise).

The grids are the family ``Helden_Grids.REV00`` of https://dpw.larc.nasa.gov/DPW8/Scatter/Test_Case_2: UGRID files with a FUN3D
``.mapbc`` file. The angle in the name is the one whose measured wing deformation (ETW, low dynamic pressure) the geometry has.
Alpha 2.50 and 3.00 have Levels 1 to 6, each in one archive of 64 GB; the other angles (2.75, 3.25, ... 4.25) have Level 3 only.
The script takes the one level out of the archive with HTTP range requests. The grids are written to ``cases/DPW8-CRM/`` and not
kept in git.

===== =========== ============= ======== =======
level nodes       cells         download file
===== =========== ============= ======== =======
1     3.7 million 8.3 million   0.16 GB  0.28 GB
2     8.3 million 18 million    0.35 GB  0.62 GB
3     27 million  58 million    1.1 GB   2.0 GB
4     62 million  133 million   2.6 GB   4.6 GB
5     206 million 441 million   8.6 GB   15 GB
6     520 million 1.11 billion  22 GB    38 GB
===== =========== ============= ======== =======

Usage::

    python scripts/download_dpw8_crm.py [level] [--alpha 2.50] [--force]
"""

from __future__ import annotations

import argparse
import io
import struct
import sys
import urllib.request
import zipfile
import zlib
from pathlib import Path

URL = "https://dpw.larc.nasa.gov/DPW8/Scatter/Test_Case_2/Helden_Grids.REV00/"
TARGET = Path(__file__).resolve().parents[1] / "cases" / "DPW8-CRM"
ALPHAS = ("2.50", "2.75", "3.00", "3.25", "3.50", "3.75", "4.00", "4.25")


class RemoteFile(io.RawIOBase):
    """Read-only, seekable view of ``size`` bytes of a URL from ``offset`` on (default: the whole file)."""

    def __init__(self, url: str, offset: int = 0, size: int | None = None):
        self.url, self.offset, self.position = url, offset, 0
        if size is None:
            with self.request(0, 1) as resp:
                size = int(resp.headers["Content-Range"].rsplit("/", 1)[1])
        self.size = size

    def request(self, start: int, count: int):
        """Open the bytes ``start`` to ``start + count`` of the view as a stream."""
        first = self.offset + start
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={first}-{first + count - 1}"})
        resp = urllib.request.urlopen(req, timeout=120)
        if resp.status != 206:
            resp.close()
            raise RuntimeError(f"{self.url}: the server does not support range requests")
        return resp

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self.position = offset + (0, self.position, self.size)[whence]
        return self.position

    def readinto(self, buffer) -> int:
        count = min(len(buffer), self.size - self.position)
        if count <= 0:
            return 0
        with self.request(self.position, count) as resp:
            data = resp.read()
        buffer[:len(data)] = data
        self.position += len(data)
        return len(data)


def members(remote: RemoteFile) -> dict[str, tuple[RemoteFile, zipfile.ZipInfo]]:
    """Files of a remote zip archive by base name."""
    with zipfile.ZipFile(io.BufferedReader(remote, 1 << 18)) as archive:
        return {Path(i.filename).name: (remote, i) for i in archive.infolist() if not i.is_dir()}


def data_offset(remote: RemoteFile, info: zipfile.ZipInfo) -> int:
    """Position of the (compressed) data of a member in its archive."""
    remote.seek(info.header_offset)
    header = remote.read(30)
    return info.header_offset + 30 + sum(struct.unpack("<HH", header[26:30]))


def extract(remote: RemoteFile, info: zipfile.ZipInfo, path: Path) -> None:
    """Stream one member to ``path`` and check its size and CRC."""
    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise RuntimeError(f"{info.filename}: unsupported compression {info.compress_type}")
    inflate = zlib.decompressobj(-15) if info.compress_type == zipfile.ZIP_DEFLATED else None
    part, crc, size = path.with_name(path.name + ".part"), 0, 0
    try:
        with remote.request(data_offset(remote, info), info.compress_size) as resp, open(part, "wb") as fh:
            while chunk := resp.read(1 << 20):
                data = inflate.decompress(chunk) if inflate else chunk
                crc, size = zlib.crc32(data, crc), size + len(data)
                fh.write(data)
            if inflate:
                data = inflate.flush()
                crc, size = zlib.crc32(data, crc), size + len(data)
                fh.write(data)
        if (crc, size) != (info.CRC, info.file_size):
            raise RuntimeError(f"{info.filename}: incomplete or damaged download")
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


def download(level: int = 1, alpha: str = "2.50", target: Path = TARGET, url: str = URL, force: bool = False) -> Path:
    """Download one grid level unless it is already present; return the ``.ugrid`` path."""
    family = f"EPW_loq_wb_a{alpha.replace('.', '')}_v55"
    name = f"{family}_{'ABCDEF'[level - 1]}"
    grid, mapbc = target / f"{name}.lb8.ugrid", target / f"{name}.mapbc"
    if grid.exists() and mapbc.exists() and not force:
        print(f"{grid} already present")
        return grid
    outer = RemoteFile(f"{url}alpha_{alpha}.zip")
    files = members(outer)
    if f"L{level}.zip" in files:  # an uncompressed archive in the archive
        _, info = files[f"L{level}.zip"]
        if info.compress_type != zipfile.ZIP_STORED:
            raise RuntimeError(f"{info.filename} is compressed in {outer.url}")
        files |= members(RemoteFile(outer.url, data_offset(outer, info), info.file_size))
    if grid.name not in files:
        raise RuntimeError(f"no Level {level} in {outer.url}")
    names = next((n for n in (f"{name}.fun3d.mapbc", f"{family}.fun3d.mapbc") if n in files), None)
    if names is None:
        raise RuntimeError(f"no .mapbc file for {grid.name} in {outer.url}")
    target.mkdir(parents=True, exist_ok=True)
    print(f"downloading {grid.name} ({files[grid.name][1].compress_size / 1e6:.0f} MB) from {outer.url}")
    extract(*files[grid.name], grid)
    extract(*files[names], mapbc)
    print(f"wrote {grid} ({grid.stat().st_size / 1e6:.1f} MB) and {mapbc.name}")
    return grid


def main(argv=None) -> int:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("level", nargs="?", type=int, default=1, choices=range(1, 7), help="grid level (default: 1)")
    p.add_argument("--alpha", default="2.50", choices=ALPHAS, help="angle of the wing deformation (default: 2.50)")
    p.add_argument("--force", action="store_true", help="download again even if the files exist")
    args = p.parse_args(argv)
    download(args.level, args.alpha, force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
