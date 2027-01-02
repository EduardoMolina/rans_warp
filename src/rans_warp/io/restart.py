"""Restart files: the state of a steady run, to continue it in a later run.

A restart file is an HDF5 file (written with h5py) holding:

* ``state``: the nodal unknowns ``(n_nodes, 6)`` in the variables of the run that
  wrote it (attribute ``variables``: ``"conservative"`` or ``"primitive"``), so a
  run with the same variables continues from exactly the same state;
* ``coords``: the node coordinates ``(n_nodes, 3)``, in the numbering of the run
  (after ``[mesh] reorder``); a restart checks them against its own mesh;
* attributes ``iteration`` (steps taken), ``cfl`` (CFL number of the next step),
  ``initial_residual`` (the reference of ``rel_tol``), ``residual`` (of the saved
  state), ``equations`` and ``gamma`` (ratio of specific heats; files without it are from air, 1.4);
* ``history``: the convergence history so far as CSV text (the history file of a
  restarted run continues it).

Files are written to a temporary name and then renamed, so a run stopped while
writing leaves the previous restart file intact.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from rans_warp.physics.gas import GAMMA

__all__ = ["FORMAT", "VERSION", "RestartData", "RestartError", "read_restart", "write_restart"]

#: Value of the ``format`` attribute of a restart file.
FORMAT = "rans_warp restart"
#: Version of the layout.
VERSION = 1


class RestartError(ValueError):
    """Invalid restart file, or one that does not match the run."""


@dataclass
class RestartData:
    """Contents of a restart file.

    Attributes
    ----------
    state : numpy.ndarray
        Nodal unknowns ``(n_nodes, 6)`` in :attr:`variables`.
    variables : str
        ``"conservative"`` or ``"primitive"``.
    coords : numpy.ndarray
        Node coordinates ``(n_nodes, 3)``.
    iteration : int
        Nonlinear steps taken.
    cfl : float
        CFL number of the next step.
    initial_residual : float
        Residual norm of the initial state of the first run (``rel_tol`` refers to it).
    residual : float
        Residual norm of :attr:`state`.
    equations : str
        Governing equations of the run that wrote the file.
    history : str
        Convergence history as CSV text (empty if none).
    gamma : float
        Ratio of specific heats of the gas.
    """

    state: np.ndarray
    variables: str
    coords: np.ndarray
    iteration: int
    cfl: float
    initial_residual: float
    residual: float
    equations: str
    history: str = ""
    gamma: float = GAMMA

    def check_mesh(self, coords: np.ndarray, equations: str | None = None, gamma: float | None = None) -> None:
        """Check that the file belongs to a mesh (and equations and gas).

        Parameters
        ----------
        coords : numpy.ndarray
            Node coordinates of the run ``(n_nodes, 3)``.
        equations : str, optional
            Governing equations of the run.
        gamma : float, optional
            Ratio of specific heats of the run.

        Raises
        ------
        RestartError
            If the node count, the node coordinates (numbering), the equations or the gas differ.
        """
        coords = np.asarray(coords, dtype=float)
        if coords.shape != self.coords.shape:
            raise RestartError(f"restart file has {self.coords.shape[0]} nodes, the mesh has {coords.shape[0]}")
        scale = max(float(np.abs(coords).max(initial=0.0)), 1.0)
        dx = float(np.abs(coords - self.coords).max(initial=0.0))
        if dx > 1e-10 * scale:
            raise RestartError(f"restart file node coordinates differ from the mesh (by up to {dx:.3g}): "
                               "another grid, or another node ordering ([mesh] reorder)")
        if equations is not None and equations != self.equations:
            raise RestartError(f"restart file is for equations = {self.equations!r}, the run uses {equations!r}")
        if gamma is not None and abs(gamma - self.gamma) > 1e-12:
            raise RestartError(f"restart file is for a gas with gamma = {self.gamma:g}, the run uses {gamma:g}: run this gas from the free stream")


def write_restart(path: str | Path, data: RestartData) -> Path:
    """Write a restart file (atomically: to a temporary file, then renamed).

    Parameters
    ----------
    path : str or pathlib.Path
        Output file (``.h5``).
    data : RestartData
        What to write.

    Returns
    -------
    pathlib.Path
        The written file.
    """
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with h5py.File(tmp, "w") as f:
        f.attrs["format"] = FORMAT
        f.attrs["version"] = VERSION
        f.attrs["variables"] = data.variables
        f.attrs["equations"] = data.equations
        f.attrs["gamma"] = float(data.gamma)
        f.attrs["iteration"] = int(data.iteration)
        f.attrs["cfl"] = float(data.cfl)
        f.attrs["initial_residual"] = float(data.initial_residual)
        f.attrs["residual"] = float(data.residual)
        f.create_dataset("state", data=np.asarray(data.state, dtype=np.float64))
        f.create_dataset("coords", data=np.asarray(data.coords, dtype=np.float64))
        f.create_dataset("history", data=data.history, dtype=h5py.string_dtype())
    os.replace(tmp, path)
    return path


def read_restart(path: str | Path) -> RestartData:
    """Read a restart file.

    Parameters
    ----------
    path : str or pathlib.Path
        Restart file.

    Returns
    -------
    RestartData
        Its contents.

    Raises
    ------
    RestartError
        If the file is missing or not a restart file of a supported version.
    """
    path = Path(path)
    if not path.is_file():
        raise RestartError(f"restart file {path} not found")
    try:
        with h5py.File(path, "r") as f:
            a = f.attrs
            if a.get("format") != FORMAT:
                raise RestartError(f"{path} is not a rans_warp restart file")
            if int(a["version"]) != VERSION:
                raise RestartError(f"{path}: restart version {int(a['version'])} is not supported (expected {VERSION})")
            history = f["history"][()]
            return RestartData(
                state=f["state"][()], variables=str(a["variables"]), coords=f["coords"][()],
                iteration=int(a["iteration"]), cfl=float(a["cfl"]), initial_residual=float(a["initial_residual"]),
                residual=float(a["residual"]), equations=str(a["equations"]),
                history=history.decode() if isinstance(history, bytes) else str(history), gamma=float(a.get("gamma", GAMMA)))
    except OSError as exc:
        raise RestartError(f"{path}: {exc}") from exc
