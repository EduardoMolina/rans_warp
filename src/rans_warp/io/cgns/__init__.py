"""CGNS input/output for unstructured meshes.

* :func:`read_cgns` -- read a CGNS file in HDF5 or ADF format.
* :func:`~rans_warp.io.cgns.hdf5_writer.write_cgns_hdf5` -- write a mesh to CGNS/HDF5.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from rans_warp.io.cgns.adf import convert_adf_to_hdf5, detect_cgns_format
from rans_warp.io.cgns.hdf5_reader import CGNSError, read_cgns_hdf5
from rans_warp.io.cgns.hdf5_writer import write_cgns_hdf5
from rans_warp.mesh.mesh import UnstructuredMesh

__all__ = ["CGNSError", "read_cgns", "write_cgns_hdf5"]


def read_cgns(path: str | Path, **kwargs) -> UnstructuredMesh:
    """Read an unstructured CGNS file, converting ADF files to HDF5 first.

    Parameters
    ----------
    path : str or pathlib.Path
        CGNS file (HDF5 or ADF).
    **kwargs
        Passed to :func:`~rans_warp.io.cgns.hdf5_reader.read_cgns_hdf5`
        (``base``, ``merge_zones``, ``rel_tol``).

    Returns
    -------
    UnstructuredMesh
        The mesh.

    Raises
    ------
    CGNSError
        If the file is neither HDF5 nor ADF, or its content is unsupported.
    rans_warp.io.cgns.adf.ADFConversionError
        If an ADF file cannot be converted.
    """
    fmt = detect_cgns_format(path)
    if fmt == "hdf5":
        return read_cgns_hdf5(path, **kwargs)
    if fmt == "adf":
        with tempfile.TemporaryDirectory(prefix="rans_warp_adf_") as tmp:
            return read_cgns_hdf5(convert_adf_to_hdf5(path, tmp), **kwargs)
    raise CGNSError(f"{path} is not a CGNS file (neither HDF5 nor ADF signature found).")
