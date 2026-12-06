"""Detection of the CGNS storage format and a reader for ADF files.

CGNS files are stored either in HDF5 (the default since CGNS 3) or in the
older ADF format. ``rans_warp`` reads HDF5 directly. ADF files are parsed by
the pure-Python reader below (no CGNS library needed) and rewritten as a
temporary CGNS/HDF5 file that the HDF5 reader then reads. Set the environment
variable ``RANS_WARP_ADF2HDF`` to an external converter (``adf2hdf``) to use it
instead.

ADF layout (the subset written by the CGNS library, version ``A0201x``):

* a 186-byte file header: the "what" string ``"@(#)ADF Database Version
  A0201x>"`` (recent libraries set the high bit of the ``@(#)`` bytes), the
  creation and modification dates, the numeric format (``B``/``L``: big or
  little endian IEEE) and the addresses of the root node and the free-chunk
  table;
* *disk addresses* of 12 hexadecimal characters: an 8-digit block number and a
  4-digit offset in blocks of 4096 bytes;
* node headers (246 bytes) between the tags ``NoDe`` and ``TaiL``: name and
  label (32 characters each), number of children, address of the sub-node
  table, data type (``MT``, ``I4``, ``I8``, ``U4``, ``U8``, ``R4``, ``R8``,
  ``X4``, ``X8``, ``C1``, ``B1``, ``LK``), dimensions (up to 12, Fortran
  order) and the address of the data;
* sub-node tables (``SNTb`` ... ``snTE``) of (name, address) entries, unused
  entries pointing to block 0, offset 4096;
* data chunks (``DaTa`` + end address, data, ``dEnD``) and, for data written in
  several pieces, a data-chunk table (``DCtb`` ... ``dcTE``) of (start, end)
  address pairs.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np

__all__ = [
    "ADFConversionError",
    "ADFNode",
    "adf_to_hdf5",
    "convert_adf_to_hdf5",
    "detect_cgns_format",
    "find_adf_converter",
    "read_adf",
]

HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"
ADF_SIGNATURE = b"ADF Database Version"  # after the 4-byte "@(#)" prefix

_BLOCK = 4096
_HEADER_SIZE = 186
_NODE_SIZE = 246
_TYPES = {"I4": "i4", "I8": "i8", "U4": "u4", "U8": "u8", "R4": "f4", "R8": "f8", "X4": "c8", "X8": "c16",
          "C1": "S1", "B1": "u1"}


class ADFConversionError(RuntimeError):
    """Raised when an ADF file cannot be read or converted to HDF5."""


def detect_cgns_format(path: str | Path) -> str:
    """Identify the storage format of a CGNS file from its first bytes.

    Parameters
    ----------
    path : str or pathlib.Path
        File to inspect.

    Returns
    -------
    str
        ``"hdf5"``, ``"adf"`` or ``"unknown"``.
    """
    with open(path, "rb") as f:
        head = f.read(64)
    if head.startswith(HDF5_SIGNATURE):
        return "hdf5"
    if head[4:4 + len(ADF_SIGNATURE)] == ADF_SIGNATURE:
        return "adf"
    return "unknown"


def find_adf_converter() -> list[str] | None:
    """External ADF-to-HDF5 converter chosen with ``RANS_WARP_ADF2HDF``.

    Returns
    -------
    list of str or None
        Command prefix to which the input and output paths are appended, or
        ``None`` (the built-in reader is used).
    """
    env = os.environ.get("RANS_WARP_ADF2HDF")
    return [env] if env else None


# ----------------------------------------------------------------------------
# ADF reader
# ----------------------------------------------------------------------------
@dataclass
class ADFNode:
    """One node of an ADF file.

    Attributes
    ----------
    name, label : str
        Node name and label (the CGNS SIDS type, e.g. ``"Zone_t"``).
    data_type : str
        ADF data type code (``"MT"`` for no data).
    dims : tuple of int
        Dimensions in Fortran order (first index fastest).
    data : numpy.ndarray or None
        Data with shape ``dims[::-1]`` in C order (the CGNS/HDF5 convention).
    children : list of ADFNode
        Child nodes in file order.
    """

    name: str
    label: str
    data_type: str
    dims: tuple[int, ...]
    data: np.ndarray | None = None
    children: list[ADFNode] = field(default_factory=list)

    def child(self, name: str) -> ADFNode | None:
        """Child with the given name, or ``None``."""
        for c in self.children:
            if c.name == name:
                return c
        return None


class _ADFFile:
    def __init__(self, path: Path):
        self.path = path
        self.buf = np.memmap(path, dtype=np.uint8, mode="r")
        if len(self.buf) < _HEADER_SIZE or bytes(self.buf[4:4 + len(ADF_SIGNATURE)]) != ADF_SIGNATURE:
            raise ADFConversionError(f"{path} is not an ADF file")
        head = bytes(self.buf[:_HEADER_SIZE])
        i = head.find(b"AdF2")
        j = head.find(b"AdF4")
        if i < 0 or j < 0 or not head.endswith(b"AdF5"):
            raise ADFConversionError(f"{path}: unrecognized ADF file header")
        fmt = chr(head[i + 4])
        if fmt == "L":
            self.endian = "<"
        elif fmt == "B":
            self.endian = ">"
        else:
            raise ADFConversionError(f"{path}: unsupported ADF numeric format {fmt!r} (only IEEE big/little endian)")
        self.root = self._address(j + 4)

    def _text(self, pos: int, n: int) -> str:
        return bytes(self.buf[pos:pos + n]).decode("ascii", errors="replace")

    def _hex(self, pos: int, n: int) -> int:
        s = self._text(pos, n)
        try:
            return int(s, 16)
        except ValueError:
            raise ADFConversionError(f"{self.path}: corrupt ADF field {s!r} at byte {pos}") from None

    def _address(self, pos: int) -> int:
        return self._hex(pos, 8) * _BLOCK + self._hex(pos + 8, 4)

    def _tag(self, pos: int, tag: bytes) -> None:
        if bytes(self.buf[pos:pos + 4]) != tag:
            raise ADFConversionError(f"{self.path}: expected ADF tag {tag.decode()!r} at byte {pos}")

    def node(self, pos: int, depth: int = 0) -> ADFNode:
        if depth > 64:
            raise ADFConversionError(f"{self.path}: ADF tree too deep (cycle?)")
        self._tag(pos, b"NoDe")
        self._tag(pos + _NODE_SIZE - 4, b"TaiL")
        p = pos + 4
        name = self._text(p, 32).rstrip(" \x00")
        label = self._text(p + 32, 32).rstrip(" \x00")
        n_sub = self._hex(p + 64, 8)
        n_entries = self._hex(p + 72, 8)
        sub_table = self._address(p + 80)
        dtype = self._text(p + 92, 32).rstrip(" \x00")
        ndim = self._hex(p + 124, 2)
        dims = tuple(self._hex(p + 126 + 8 * k, 8) for k in range(ndim))
        n_chunks = self._hex(p + 222, 4)
        data_addr = self._address(p + 226)
        node = ADFNode(name, label, dtype, dims)
        if dtype == "LK":
            raise ADFConversionError(f"{self.path}: node {name!r} is a link to another file (not supported)")
        if dtype not in ("MT", "") and n_chunks > 0:
            node.data = self._data(dtype, dims, n_chunks, data_addr, name)
        if n_sub > 0:
            t = sub_table
            self._tag(t, b"SNTb")
            for k in range(n_entries):
                e = t + 16 + 44 * k
                cname = self._text(e, 32).rstrip(" \x00")
                if self._hex(e + 40, 4) >= _BLOCK:  # unused entry: offset 4096 (block 0)
                    continue
                child = self.node(self._address(e + 32), depth + 1)
                child.name = cname or child.name
                node.children.append(child)
                if len(node.children) == n_sub:
                    break
            if len(node.children) != n_sub:
                raise ADFConversionError(f"{self.path}: node {name!r} lists {n_sub} children, found "
                                         f"{len(node.children)}")
        return node

    def _data(self, dtype: str, dims: tuple[int, ...], n_chunks: int, addr: int, name: str) -> np.ndarray:
        if dtype not in _TYPES:
            raise ADFConversionError(f"{self.path}: node {name!r} has unsupported ADF data type {dtype!r}")
        dt = np.dtype(_TYPES[dtype])
        if dt.kind not in "SU":
            dt = dt.newbyteorder(self.endian)
        count = int(np.prod(dims)) if dims else 1
        nbytes = count * dt.itemsize
        if n_chunks == 1:
            pieces = [self._chunk(addr)]
        else:
            self._tag(addr, b"DCtb")
            pieces = []
            for k in range(n_chunks):
                e = addr + 16 + 24 * k
                start = self._address(e)
                pieces.append(self._chunk(start))
        raw = b"".join(pieces)
        if len(raw) < nbytes:
            raise ADFConversionError(f"{self.path}: node {name!r} holds {len(raw)} bytes, expected {nbytes}")
        arr = np.frombuffer(raw[:nbytes], dtype=dt)
        if dt.kind == "S":
            arr = arr.view(np.int8)
        else:
            arr = arr.astype(dt.newbyteorder("="))
        return arr.reshape(tuple(reversed(dims))) if dims else arr

    def _chunk(self, start: int) -> bytes:
        self._tag(start, b"DaTa")
        end = self._address(start + 4)
        self._tag(end, b"dEnD")
        return bytes(self.buf[start + 16:end])


def read_adf(path: str | Path) -> ADFNode:
    """Read the whole node tree of an ADF file.

    Parameters
    ----------
    path : str or pathlib.Path
        ADF file.

    Returns
    -------
    ADFNode
        The root node (``"ADF MotherNode"``).

    Raises
    ------
    ADFConversionError
        If the file is not a supported ADF file (unknown numeric format,
        links to other files, corrupt structure).
    """
    f = _ADFFile(Path(path))
    try:
        return f.node(f.root)
    finally:
        del f.buf


def _write_node(parent: h5py.Group, node: ADFNode) -> None:
    g = parent.create_group(node.name, track_order=True)
    g.attrs.create("name", node.name.encode("ascii"), dtype="S33")
    g.attrs.create("label", node.label.encode("ascii"), dtype="S33")
    code = node.data_type if node.data is not None else "MT"
    g.attrs.create("type", code.encode("ascii"), dtype="S3")
    g.attrs.create("flags", np.array([1], dtype=np.int32))
    if node.data is not None:
        g.create_dataset(" data", data=node.data)
    for c in node.children:
        _write_node(g, c)


def adf_to_hdf5(path: str | Path, out: str | Path) -> Path:
    """Rewrite an ADF CGNS file as a CGNS/HDF5 file.

    Parameters
    ----------
    path : str or pathlib.Path
        ADF input file.
    out : str or pathlib.Path
        HDF5 output file (overwritten).

    Returns
    -------
    pathlib.Path
        ``out``.
    """
    root = read_adf(path)
    out = Path(out)
    with h5py.File(out, "w", track_order=True) as h:
        h.attrs.create("name", b"HDF5 MotherNode", dtype="S33")
        h.attrs.create("label", b"Root Node of HDF5 File", dtype="S33")
        h.attrs.create("type", b"MT", dtype="S3")
        h.create_dataset(" hdf5version", data=np.frombuffer(b"HDF5 Version 1.8".ljust(33, b"\0"), dtype=np.int8))
        h.create_dataset(" format", data=np.frombuffer(b"IEEE_LITTLE_32".ljust(21, b"\0"), dtype=np.int8))
        for c in root.children:
            _write_node(h, c)
    return out


def convert_adf_to_hdf5(path: str | Path, out_dir: str | Path) -> Path:
    """Convert an ADF CGNS file to HDF5.

    Uses the built-in reader, or the external converter named by
    ``RANS_WARP_ADF2HDF``.

    Parameters
    ----------
    path : str or pathlib.Path
        ADF input file.
    out_dir : str or pathlib.Path
        Directory for the converted file.

    Returns
    -------
    pathlib.Path
        Path of the HDF5 file.

    Raises
    ------
    ADFConversionError
        If the file cannot be read, the external converter fails, or its
        output is not HDF5.
    """
    out = Path(out_dir) / (Path(path).stem + "_hdf5.cgns")
    cmd = find_adf_converter()
    if cmd is None:
        return adf_to_hdf5(path, out)
    try:
        result = subprocess.run([*cmd, str(path), str(out)], capture_output=True, text=True, check=False)
    except OSError as exc:
        raise ADFConversionError(f"Could not run {cmd[0]}: {exc}") from exc
    if result.returncode != 0 or not out.exists():
        raise ADFConversionError(
            f"Converting {path} with {' '.join(cmd)} failed (exit {result.returncode}): {result.stderr.strip()}"
        )
    if detect_cgns_format(out) != "hdf5":
        raise ADFConversionError(f"The converter did not produce an HDF5 file for {path}.")
    return out
