"""rans_warp: a node-centered SUPG finite-element RANS/URANS solver on NVIDIA Warp.

The package solves the compressible Reynolds-averaged Navier-Stokes equations
closed with the negative Spalart-Allmaras model on unstructured mixed-element
meshes, using continuous linear (P1) finite elements with SUPG stabilization,
pseudo-transient continuation Newton-Krylov and BDF2 time integration.

Subpackages are added milestone by milestone (see the developer guide
roadmap). Currently available:

* :mod:`rans_warp.runtime` -- Warp initialization and device selection.
* :mod:`rans_warp.types` -- Warp vector/matrix types and variable indexing.
"""

from rans_warp.runtime import initialize, runtime_info, select_devices

__version__ = "0.1.0.dev0"

__all__ = ["__version__", "initialize", "runtime_info", "select_devices"]
