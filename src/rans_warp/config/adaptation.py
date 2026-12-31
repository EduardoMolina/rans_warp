"""Settings of the mesh adaptation, section ``[adaptation]`` of a case file."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

__all__ = ["REMESHERS", "AdaptationConfig"]

#: Names of the remeshers.
REMESHERS = ("tucanos", "refine")


@dataclass(frozen=True)
class AdaptationConfig:
    """Settings of :func:`rans_warp.adaptation.loop.run_adaptation`.

    Attributes
    ----------
    cells : tuple of int
        Cells wanted after each remeshing (expect up to 20 % more or less); its length is the number of remeshings. A size may be
        repeated. A volume of tetrahedra has five to six cells per node.
    remesher : {"tucanos", "refine"}
        Program that computes the metric and the mesh.
    norm : int
        :math:`p` of the :math:`L^p` norm in which the interpolation error of the Mach number is minimized. A larger one
        looks more at strong features (shocks, boundary layers), a smaller one more at weak ones.
    h_min, h_max : float or None
        Smallest and largest edge (``None``: 1e-6 and 0.25 times the largest extent of the first mesh). Tucanos only.
    gradation : float
        Largest ratio of the wanted sizes of neighbouring edges.
    surface : pathlib.Path or None
        Mesh whose boundary faces are the geometry: new boundary nodes are put on them. It needs every marker of the first mesh,
        and sharp edges only between markers. ``None``: the boundary of the first mesh. Tucanos only.
    surface_tol : float or None
        Distance wanted between the boundary faces and the geometry, in mesh units: limits the edges on curved boundaries, within
        ``h_min`` and ``h_max``. These cells count in ``cells``. The Mach number does not show the curvature of a wall, because it
        is zero on the whole wall. ``None``: no such limit. Tucanos only.
    wall_spacing : float or None
        Height wanted for the cells at no-slip walls, in mesh units, or less if the Mach number asks for it. One adaptation makes
        them about 6 times lower at most, and not lower than half of ``cells`` allows. ``None``: only the Mach number counts,
        whose metric does not reach the viscous sublayer on small meshes. Tucanos only.
    remesh_parts : int
        Parts of the mesh that are remeshed at the same time, each on one CPU core, followed by the zones between them in the same
        way. Meshes with fewer than 5000 nodes per part get fewer parts. Needs Tucanos built with METIS to be faster. Tucanos only.
    restart_cfl : float
        First CFL number of a run that starts from an interpolated solution.
    retries : int
        Further attempts of a run that does not converge, each from the same start with a tenth of the CFL number.
    require_convergence : bool
        Stop the loop at a mesh whose run does not converge. ``False``: adapt to its last state.
    force_tol : float or None
        A run is also finished when CL, CD and CM each stay within this range over ``force_window`` steps and the
        residual is below ``force_residual``. ``None``: only the residual counts (``[solver] rel_tol``, relative to the free stream).
    force_window : int
        Steps looked at for ``force_tol``.
    force_residual : float
        Residual relative to the free stream above which ``force_tol`` is not applied: the forces of a stalled run do not change either.
    refine_command : str
        The ``ref`` program of refine.

    Raises
    ------
    ValueError
        For values out of range or an unknown remesher.
    """

    cells: tuple[int, ...]
    remesher: str = "tucanos"
    norm: int = 4
    h_min: float | None = None
    h_max: float | None = None
    gradation: float = 2.0
    surface: Path | None = None
    surface_tol: float | None = None
    wall_spacing: float | None = None
    remesh_parts: int = 1
    restart_cfl: float = 10.0
    retries: int = 1
    require_convergence: bool = True
    force_tol: float | None = None
    force_window: int = 10
    force_residual: float = 1e-4
    refine_command: str = "ref"

    def __post_init__(self):
        cells = (self.cells,) if isinstance(self.cells, int) else tuple(self.cells)
        if not cells or any(isinstance(c, bool) or not isinstance(c, int) or c < 1 for c in cells):
            raise ValueError("cells must be one or more positive integers")
        object.__setattr__(self, "cells", cells)
        if self.remesher not in REMESHERS:
            raise ValueError(f"remesher must be one of {REMESHERS}, got {self.remesher!r}")
        if self.norm < 1:
            raise ValueError("norm must be at least 1")
        if self.surface is not None:
            object.__setattr__(self, "surface", Path(self.surface))
        if isinstance(self.remesh_parts, bool) or not isinstance(self.remesh_parts, int) or self.remesh_parts < 1:
            raise ValueError("remesh_parts must be a positive integer")
        only = [k for k in ("surface", "surface_tol", "wall_spacing") if getattr(self, k) is not None]
        only += ["remesh_parts"] if self.remesh_parts > 1 else []
        if self.remesher != "tucanos" and only:
            raise ValueError(f"{', '.join(only)}: only with remesher = \"tucanos\"")
        for name in ("h_min", "h_max", "force_tol", "surface_tol", "wall_spacing"):
            if getattr(self, name) is not None and not getattr(self, name) > 0.0:
                raise ValueError(f"{name} must be positive")
        if self.h_min is not None and self.h_max is not None and self.h_min > self.h_max:
            raise ValueError("h_min must not be larger than h_max")
        if self.h_min is not None and self.wall_spacing is not None and self.h_min > self.wall_spacing:
            raise ValueError("h_min must not be larger than wall_spacing")
        if not self.gradation > 1.0:
            raise ValueError("gradation must be above 1")
        if not self.restart_cfl > 0.0 or not self.force_residual > 0.0:
            raise ValueError("restart_cfl and force_residual must be positive")
        if self.retries < 0 or self.force_window < 2:
            raise ValueError("retries must be non-negative and force_window at least 2")
