"""Detection of the CGNS storage format and conversion of ADF files to HDF5.

CGNS files are stored either in HDF5 (the default since CGNS 3) or in the
older ADF format. ``rans_warp`` reads HDF5 directly; ADF files are converted
to a temporary HDF5 file with the ``adf2hdf`` tool of the CGNS library (or
``cgnsconvert -h``). Set the environment variable ``RANS_WARP_ADF2HDF`` to the
converter's path if it is not on ``PATH``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

__all__ = ["ADFConversionError", "convert_adf_to_hdf5", "detect_cgns_format", "find_adf_converter"]

HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"
ADF_SIGNATURE = b"@(#)ADF Database Version"

_INSTALL_HINT = (
    "Install the CGNS tools (e.g. 'conda install -c conda-forge cgns'), or convert the file "
    "yourself with 'adf2hdf in.cgns out.cgns', or set RANS_WARP_ADF2HDF to the converter path."
)


class ADFConversionError(RuntimeError):
    """Raised when an ADF file cannot be converted to HDF5."""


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
    if head.startswith(ADF_SIGNATURE):
        return "adf"
    return "unknown"


def find_adf_converter() -> list[str] | None:
    """Locate a command that converts ADF to HDF5.

    Returns
    -------
    list of str or None
        Command prefix to which the input and output paths are appended, or
        ``None`` if no converter is available.
    """
    env = os.environ.get("RANS_WARP_ADF2HDF")
    if env:
        return [env]
    tool = shutil.which("adf2hdf")
    if tool:
        return [tool]
    tool = shutil.which("cgnsconvert")
    if tool:
        return [tool, "-h"]
    return None


def convert_adf_to_hdf5(path: str | Path, out_dir: str | Path) -> Path:
    """Convert an ADF CGNS file to HDF5.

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
        If no converter is found, it fails, or its output is not HDF5.
    """
    cmd = find_adf_converter()
    if cmd is None:
        raise ADFConversionError(f"{path} is an ADF CGNS file and no ADF-to-HDF5 converter was found. {_INSTALL_HINT}")
    out = Path(out_dir) / (Path(path).stem + "_hdf5.cgns")
    try:
        result = subprocess.run([*cmd, str(path), str(out)], capture_output=True, text=True, check=False)
    except OSError as exc:
        raise ADFConversionError(f"Could not run {cmd[0]}: {exc}. {_INSTALL_HINT}") from exc
    if result.returncode != 0 or not out.exists():
        raise ADFConversionError(
            f"Converting {path} with {' '.join(cmd)} failed (exit {result.returncode}): {result.stderr.strip()}"
        )
    if detect_cgns_format(out) != "hdf5":
        raise ADFConversionError(f"The converter did not produce an HDF5 file for {path}.")
    return out
