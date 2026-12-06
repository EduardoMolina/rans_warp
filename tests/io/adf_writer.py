"""Minimal ADF writer for tests: rewrites a CGNS/HDF5 file in ADF format.

It follows the on-disk layout described in :mod:`rans_warp.io.cgns.adf` (file
header, node headers, sub-node tables, data chunks and data-chunk tables),
which is how the CGNS library's ADF core writes files.
"""

from __future__ import annotations

import h5py
import numpy as np

_BLOCK = 4096
_UNUSED = "000000001000"


def _addr(pos: int) -> str:
    return f"{pos // _BLOCK:08X}{pos % _BLOCK:04X}"


class _Writer:
    def __init__(self, endian: str, chunks: int, high_bit: bool):
        self.out = bytearray()
        self.endian = endian
        self.chunks = chunks
        self.high_bit = high_bit

    def header(self):
        what = (b"\xc0\xa8\xa3\xa9" if self.high_bit else b"@(#)") + b"ADF Database Version A02011>"
        date = b"Thu Jan  1 00:00:00 2026    "
        fmt = b"L" if self.endian == "<" else b"B"
        h = (what + b"AdF0" + date + b"AdF1" + date + b"AdF2" + fmt + b"B" + b"AdF3" + b"010204080408080808080808"
             + b"AdF4" + b"X" * 48 + b"AdF5")
        assert len(h) == 186
        self.out += h

    def node(self, name: str, label: str, dtype: str, data: np.ndarray | None, children: list) -> int:
        """Write a node and its subtree; return the address of its header."""
        pos = len(self.out)
        self.out += b"\0" * 246  # filled in below
        child_addrs = [self.node(*c) for c in children]
        sub_addr = _UNUSED
        n_entries = 0
        if children:
            n_entries = len(children) + 2  # spare entries, like the CGNS library
            start = len(self.out)
            end = start + 16 + 44 * n_entries
            body = b"".join(c[0].ljust(32).encode() + _addr(a).encode() for c, a in zip(children, child_addrs))
            body += (b"unused entry in sub-node-table  " + _UNUSED.encode()) * 2
            self.out += b"SNTb" + _addr(end).encode() + body + b"snTE"
            sub_addr = _addr(start)
        dims = ()
        n_chunks = 0
        data_addr = _UNUSED
        if data is not None:
            dims = tuple(reversed(data.shape))
            raw = np.ascontiguousarray(data).astype(data.dtype.newbyteorder(self.endian)).tobytes()
            pieces = [raw] if self.chunks == 1 or len(raw) < 2 * self.chunks else \
                [raw[i:i + -(-len(raw) // self.chunks)] for i in range(0, len(raw), -(-len(raw) // self.chunks))]
            n_chunks = len(pieces)
            addrs = []
            for p in pieces:
                start = len(self.out)
                end = start + 16 + len(p)
                self.out += b"DaTa" + _addr(end).encode() + p + b"dEnD"
                addrs.append((start, end))
            if n_chunks == 1:
                data_addr = _addr(addrs[0][0])
            else:
                start = len(self.out)
                end = start + 16 + 24 * n_chunks
                self.out += b"DCtb" + _addr(end).encode() + b"".join(
                    _addr(s).encode() + _addr(e).encode() for s, e in addrs) + b"dcTE"
                data_addr = _addr(start)
        dim_txt = "".join(f"{d:08X}" for d in dims).ljust(96, "0")
        hdr = ("NoDe" + name.ljust(32) + label.ljust(32) + f"{len(children):08X}" + f"{n_entries:08X}" + sub_addr
               + dtype.ljust(32) + f"{len(dims):02X}" + dim_txt + f"{n_chunks:04X}" + data_addr + "TaiL")
        assert len(hdr) == 246, len(hdr)
        self.out[pos:pos + 246] = hdr.encode()
        return pos


def _tree(g: h5py.Group) -> list:
    out = []
    for name, obj in g.items():
        if not isinstance(obj, h5py.Group):
            continue
        dtype = obj.attrs["type"].decode() if isinstance(obj.attrs["type"], bytes) else str(obj.attrs["type"])
        label = obj.attrs["label"]
        label = label.decode() if isinstance(label, bytes) else str(label)
        data = np.asarray(obj[" data"][()]) if " data" in obj else None
        out.append((name, label, dtype, data, _tree(obj)))
    return out


def hdf5_to_adf(src, dst, endian: str = "<", chunks: int = 1, high_bit: bool = True) -> None:
    """Write the CGNS/HDF5 file ``src`` as an ADF file ``dst``.

    ``chunks > 1`` splits every data array into that many data chunks (with a
    data-chunk table); ``endian`` is ``"<"`` or ``">"``.
    """
    w = _Writer(endian, chunks, high_bit)
    w.header()
    with h5py.File(src, "r") as h:
        root = w.node("ADF MotherNode", "Root Node of ADF File", "MT", None, _tree(h))
    a = _addr(root).encode()
    i = w.out.find(b"AdF4") + 4
    w.out[i:i + 48] = a + _addr(len(w.out)).encode() + _UNUSED.encode() * 2
    with open(dst, "wb") as f:
        f.write(w.out)
