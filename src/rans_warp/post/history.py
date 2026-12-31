"""Convergence histories: the ``<name>_history.csv`` files of :func:`rans_warp.solver.driver.run_case`."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

__all__ = ["read_history", "spread", "window"]

_TEXT = ("operator", "rejections")


def read_history(path: str | Path) -> dict[str, np.ndarray]:
    """Read a history file.

    Parameters
    ----------
    path : str or pathlib.Path
        The CSV file.

    Returns
    -------
    dict of str to numpy.ndarray
        One array per column and one entry per step, the initial state first. Empty cells are NaN; the columns
        ``operator`` and ``rejections`` hold text.

    Raises
    ------
    ValueError
        If the file has no steps or no residual.
    """
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or "residual" not in rows[0]:
        raise ValueError(f"{path} is not a convergence history")
    return {k: np.array([r[k] or "" for r in rows]) if k in _TEXT else np.array([float(r[k] or "nan") for r in rows])
            for k in rows[0]}


def window(history: dict[str, np.ndarray], steps: int = 50) -> int:
    """Number of last steps to judge a run by: ``steps``, but at most a quarter of the run, to leave its start-up out.

    Parameters
    ----------
    history : dict of str to numpy.ndarray
        From :func:`read_history`.
    steps : int, optional
        Largest number.

    Returns
    -------
    int
        At least 2.
    """
    return max(2, min(steps, (len(history["residual"]) - 1) // 4))


def spread(history: dict[str, np.ndarray], name: str, steps: int | None = None) -> float:
    """Largest minus smallest value of a coefficient over the last steps: how much it still moves.

    Parameters
    ----------
    history : dict of str to numpy.ndarray
        From :func:`read_history`.
    name : str
        Column, e.g. ``"CL"``.
    steps : int, optional
        Number of steps (default: :func:`window`).

    Returns
    -------
    float
        NaN if the column is missing or has fewer than two values there.
    """
    v = history.get(name, np.zeros(0))
    v = v[np.isfinite(v)][-(window(history) if steps is None else steps):]
    return float(np.ptp(v)) if len(v) > 1 else float("nan")
