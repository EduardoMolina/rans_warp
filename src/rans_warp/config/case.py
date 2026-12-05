"""Case files: a TOML description of a run.

Example (inviscid ONERA M6)::

    [mesh]
    file = "mesh_ONERAM6_inv_ffd.su2"     # relative to the case file

    [flow]
    equations = "euler"
    mach = 0.8395
    alpha = 3.06

    [boundaries]                         # marker = condition (BCKind name)
    LOWER_SIDE = "slip_wall"
    UPPER_SIDE = "slip_wall"
    TIP = "slip_wall"
    XNORMAL_FACES = "farfield"
    YNORMAL_FACE = "farfield"
    ZNORMAL_FACES = "farfield"
    SYMMETRY_FACE = "slip_wall"

    [discretization]                     # EulerSettings fields
    shock_capturing = true

    [solver]                             # PTCSettings fields
    cfl_initial = 10.0
    max_iterations = 200
    rel_tol = 1e-8

    [output]
    directory = "output"
    name = "onera_m6"

    [runtime]
    device = "cuda:0"

Unknown sections and keys are errors, so typos do not pass silently.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

from rans_warp.discretization.euler import BCKind, EulerSettings
from rans_warp.physics.gas import FreeStream
from rans_warp.solver.ptc import PTCSettings

__all__ = ["CaseConfig", "CaseError", "FlowConfig", "MeshConfig", "OutputConfig", "load_case", "parse_case"]


class CaseError(ValueError):
    """Invalid case file."""


@dataclass(frozen=True)
class MeshConfig:
    """Mesh input.

    Attributes
    ----------
    file : pathlib.Path
        Mesh file (CGNS, SU2 or VTK), absolute.
    fix : bool
        Repair cell orientation and orient boundary faces outward.
    """

    file: Path
    fix: bool = True


@dataclass(frozen=True)
class FlowConfig:
    """Flow conditions.

    Attributes
    ----------
    equations : str
        Governing equations (only ``"euler"`` so far).
    mach, alpha, beta : float
        Free-stream Mach number, angle of attack and sideslip (degrees).
    """

    equations: str = "euler"
    mach: float = 0.5
    alpha: float = 0.0
    beta: float = 0.0

    def freestream(self) -> FreeStream:
        """Free-stream conditions.

        Returns
        -------
        FreeStream
            The nondimensional free stream.
        """
        return FreeStream(mach=self.mach, alpha=self.alpha, beta=self.beta)


@dataclass(frozen=True)
class OutputConfig:
    """Output files.

    Attributes
    ----------
    directory : pathlib.Path
        Output directory, absolute.
    name : str
        Base name of the output files.
    """

    directory: Path
    name: str = "solution"


@dataclass(frozen=True)
class CaseConfig:
    """A complete run description.

    Attributes
    ----------
    mesh : MeshConfig
        Mesh input.
    flow : FlowConfig
        Flow conditions.
    boundaries : dict of str to BCKind
        Boundary condition per marker (markers not listed are mapped from
        their CGNS ``bc_type``).
    discretization : EulerSettings
        Discretization settings.
    solver : PTCSettings
        Nonlinear solver settings.
    output : OutputConfig
        Output files.
    device : str or None
        Warp device alias (``None`` for the default device).
    """

    mesh: MeshConfig
    flow: FlowConfig = field(default_factory=FlowConfig)
    boundaries: dict[str, BCKind] = field(default_factory=dict)
    discretization: EulerSettings = field(default_factory=EulerSettings)
    solver: PTCSettings = field(default_factory=PTCSettings)
    output: OutputConfig = field(default_factory=lambda: OutputConfig(Path("output").resolve()))
    device: str | None = None


_SECTIONS = {"mesh", "flow", "boundaries", "discretization", "solver", "output", "runtime"}


def _build(cls, data: dict, section: str, **overrides):
    names = {f.name for f in fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise CaseError(f"Unknown key(s) in [{section}]: {sorted(unknown)}; allowed: {sorted(names)}")
    try:
        return cls(**{**data, **overrides})
    except (TypeError, ValueError) as exc:
        raise CaseError(f"Invalid [{section}]: {exc}") from exc


def parse_case(data: dict, base_dir: str | Path = ".") -> CaseConfig:
    """Build a :class:`CaseConfig` from parsed TOML data.

    Parameters
    ----------
    data : dict
        Parsed TOML document.
    base_dir : str or pathlib.Path, optional
        Directory relative paths refer to (the case file's directory).

    Returns
    -------
    CaseConfig
        The validated configuration.

    Raises
    ------
    CaseError
        For unknown sections or keys, missing required values or invalid values.
    """
    base = Path(base_dir).resolve()
    unknown = set(data) - _SECTIONS
    if unknown:
        raise CaseError(f"Unknown section(s): {sorted(unknown)}; allowed: {sorted(_SECTIONS)}")
    mesh = dict(data.get("mesh", {}))
    if "file" not in mesh:
        raise CaseError("[mesh] needs a 'file'")
    mesh_cfg = _build(MeshConfig, mesh, "mesh", file=(base / mesh["file"]).resolve())

    flow = _build(FlowConfig, data.get("flow", {}), "flow")
    if flow.equations != "euler":
        raise CaseError(f"Unsupported equations {flow.equations!r} (available: 'euler')")

    boundaries = {}
    for name, kind in data.get("boundaries", {}).items():
        try:
            boundaries[name] = BCKind[str(kind).upper()]
        except KeyError:
            raise CaseError(f"Unknown boundary condition {kind!r} for marker {name!r}; "
                            f"choose from {[k.name.lower() for k in BCKind]}") from None

    disc = _build(EulerSettings, data.get("discretization", {}), "discretization")
    solver = _build(PTCSettings, data.get("solver", {}), "solver")
    out = dict(data.get("output", {}))
    out_cfg = _build(OutputConfig, out, "output", directory=(base / out.get("directory", "output")).resolve())
    runtime = dict(data.get("runtime", {}))
    unknown = set(runtime) - {"device"}
    if unknown:
        raise CaseError(f"Unknown key(s) in [runtime]: {sorted(unknown)}; allowed: ['device']")
    return CaseConfig(mesh_cfg, flow, boundaries, disc, solver, out_cfg, runtime.get("device"))


def load_case(path: str | Path) -> CaseConfig:
    """Read and validate a TOML case file.

    Parameters
    ----------
    path : str or pathlib.Path
        Case file.

    Returns
    -------
    CaseConfig
        The validated configuration (paths resolved relative to the file).

    Raises
    ------
    CaseError
        If the file is not valid TOML or not a valid case.
    """
    path = Path(path)
    try:
        data = tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as exc:
        raise CaseError(f"{path}: {exc}") from exc
    return parse_case(data, path.parent)
