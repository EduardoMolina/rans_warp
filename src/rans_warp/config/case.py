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

Laminar Navier-Stokes runs set ``equations = "navier_stokes"`` and the
Reynolds number per grid unit in ``[flow]`` (optionally ``prandtl``,
``viscosity_law`` = ``"sutherland"`` or ``"constant"`` and
``reference_temperature`` in kelvin); viscous walls use the conditions
``no_slip_adiabatic`` or ``no_slip_isothermal`` (CGNS ``BCWall*`` markers
default to no-slip), and moving or isothermal walls take per-marker values::

    [flow]
    equations = "navier_stokes"
    mach = 0.2
    reynolds = 1.0e4

    [walls.plate]                        # optional, per no-slip marker
    temperature = 1.0                    # T_w / T_inf (isothermal walls)
    velocity = [0.0, 0.0, 0.0]           # wall velocity / a_inf

The gas is air unless ``[flow]`` names another one, in any kind of run::

    [flow]
    fluid = "r134a"                      # or "r12", "air": gamma, prandtl and sutherland_temperature
    gamma = 1.116                        # optional: replaces the value of the fluid, as the other two do

RANS runs set ``equations = "rans"`` (Spalart-Allmaras SA-neg) and may tune
the model in ``[turbulence]``; ``[reference]`` sets the reference values of the
force coefficients (grid units)::

    [flow]
    equations = "rans"
    mach = 0.76
    reynolds = 642857.0                  # per grid unit
    reference_temperature = 322.22       # K
    sutherland_temperature = 110.33      # K

    [turbulence]                         # SAModel fields
    model = "sa-neg"                     # or "sa-neg-rc", "sa-neg-qcr2000", "sa-neg-rc-qcr2000"
    chi_inf = 3.0
    prandtl_turbulent = 0.9
    ft2 = true

The model name is SA-neg with optional corrections in any order: ``rc``
(rotation/curvature), ``qcr`` or ``qcr2000`` and ``noft2``; case and
separators are ignored, so ``"SA-RC-QCR2000"``, ``"sa-rc-qcr"`` and
``"sarcqcr"`` are the same model. The corrections can also be switched with
``rc = true`` and ``qcr2000 = true``.

    [reference]
    area = 225.0
    length = 7.7778
    moment_center = [6.0726, 0.0, 0.0]
    markers = ["wing", "fuselage"]       # optional; default: the no-slip walls

A run continues a previous one from its restart file (written to the output
directory as ``<name>_restart.h5`` at the end of every run, and every
``restart_interval`` steps)::

    [solver]
    restart = "output/w1_L1_restart.h5"  # relative to the case file
    restart_cfl = 500.0                  # optional: first CFL number (default: the saved one)

    [output]
    restart_interval = 10                # also write the restart file every 10 steps

A RANS run can start from a free stream that is slowed down near the walls, which avoids the
impulsive start (:func:`rans_warp.solver.driver.initial_state`)::

    [solver]
    initial_layer = 5.0                  # grid units; 0 (default): the uniform free stream

A run on several devices splits the mesh into partitions (milestone M7;
:doc:`/theory_manual/parallelization`)::

    [parallel]
    partitions = 8                       # default 1: no partitioning
    method = "rcb"                       # or "metis" (needs pymetis)
    devices = "auto"                     # every GPU (else the CPU); or 4, or ["cuda:0", "cuda:1"]

    [solver]
    schwarz_overlap = 1                  # node levels of additive-Schwarz overlap

``rans-warp adjoint CASE.toml`` computes gradients of force coefficients about the converged state of
the case (:mod:`rans_warp.solver.adjoint`)::

    [adjoint]
    coefficients = ["CL", "CD", "CM"]
    parameters = ["alpha", "mach"]       # free-stream parameters: alpha, beta, mach, reynolds
    linear_tol = 1e-8

``rans-warp lfd CASE.toml`` computes the response to small harmonic oscillations about the converged state
(:mod:`rans_warp.solver.lfd`)::

    [lfd]
    modes = ["pitch", "plunge"]
    reduced_frequencies = [0.0, 0.1, 0.2]    # k = omega c / (2 U), c = [reference] length
    coefficients = ["CL", "CD", "CM"]
    pitch_center = [0.25, 0.0, 0.0]      # default: [reference] moment_center
    mesh_motion = "rigid"                # or "deforming": walls move, far field at rest

``rans-warp gaf CASE.toml`` and ``rans-warp flutter CASE.toml`` compute generalized aerodynamic forces and flutter; their sections
``[aeroelastic]`` and ``[flutter]`` are described in :mod:`rans_warp.config.aeroelastic`.

``rans-warp design CASE.toml`` optimizes the shape of the walls; its section ``[design]`` is described in
:mod:`rans_warp.config.design`.

Unknown sections and keys are errors, so typos do not pass silently.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

from rans_warp.config.aeroelastic import AeroelasticConfig, FlutterConfig
from rans_warp.config.design import DesignConfig
from rans_warp.discretization.euler import BCKind, EulerSettings
from rans_warp.physics.gas import FreeStream, find_fluid
from rans_warp.physics.sa_neg import SAModel, parse_model_name
from rans_warp.linalg.precond import KINDS, check_ilu_precision
from rans_warp.post.forces import COEFFICIENTS, ReferenceValues
from rans_warp.solver.ptc import PTCSettings

__all__ = [
    "AdjointConfig", "CaseConfig", "CaseError", "EQUATIONS", "FLOW_PARAMETERS", "FlowConfig", "LFDConfig", "MeshConfig", "OutputConfig",
    "PARTITION_METHODS",
    "ParallelConfig", "RestartConfig",
    "TURBULENCE_MODELS", "WallConfig", "load_case", "parse_case",
]

EQUATIONS = ("euler", "navier_stokes", "rans")
"""Governing equations a case can select."""

TURBULENCE_MODELS = ("sa-neg", "sa-neg-rc", "sa-neg-qcr2000", "sa-neg-rc-qcr2000")
"""Turbulence models of ``equations = "rans"`` (canonical names; see
:func:`rans_warp.physics.sa_neg.parse_model_name` for the accepted spellings
and ``noft2``)."""


class CaseError(ValueError):
    """Invalid case file."""


#: Accepted values of ``[mesh] reorder``.
REORDERINGS = ("none", "rcm")


@dataclass(frozen=True)
class MeshConfig:
    """Mesh input.

    Attributes
    ----------
    file : pathlib.Path
        Mesh file (CGNS, SU2, UGRID or VTK), absolute.
    fix : bool
        Repair cell orientation and orient boundary faces outward.
    reorder : {"none", "rcm"}
        Node renumbering before the run: ``"rcm"`` applies reverse
        Cuthill-McKee (:func:`rans_warp.mesh.ordering.rcm_order`), which ILU(0)
        needs on grids numbered plane by plane. Output files use the new
        numbering.
    """

    file: Path
    fix: bool = True
    reorder: str = "none"

    def __post_init__(self):
        if self.reorder not in REORDERINGS:
            raise ValueError(f"reorder must be one of {REORDERINGS}, got {self.reorder!r}")


@dataclass(frozen=True)
class FlowConfig:
    """Flow conditions.

    Attributes
    ----------
    equations : str
        Governing equations, one of :data:`EQUATIONS`.
    mach, alpha, beta : float
        Free-stream Mach number, angle of attack and sideslip (degrees).
    reynolds : float or None
        Reynolds number per grid unit (viscous equations only, required there).
    prandtl : float
        Laminar Prandtl number.
    viscosity_law : str
        ``"sutherland"`` or ``"constant"``.
    reference_temperature : float
        Free-stream temperature in kelvin (Sutherland's law).
    sutherland_temperature : float
        Sutherland's temperature in kelvin.
    fluid : str
        Gas of :data:`rans_warp.physics.gas.FLUIDS` (``"air"``, ``"r134a"``, ``"r12"``).
    gamma : float
        Ratio of specific heats.

    Notes
    -----
    ``gamma``, ``prandtl`` and ``sutherland_temperature`` are those of the fluid unless given. They are resolved when the object is
    made: ``dataclasses.replace`` with another ``fluid`` has to set them to ``None`` too.
    """

    equations: str = "euler"
    mach: float = 0.5
    alpha: float = 0.0
    beta: float = 0.0
    reynolds: float | None = None
    prandtl: float | None = None
    viscosity_law: str = "sutherland"
    reference_temperature: float = 288.15
    sutherland_temperature: float | None = None
    fluid: str = "air"
    gamma: float | None = None

    def __post_init__(self):
        key, fluid = find_fluid(self.fluid)
        object.__setattr__(self, "fluid", key)
        for name in ("gamma", "prandtl", "sutherland_temperature"):
            if getattr(self, name) is None:
                object.__setattr__(self, name, getattr(fluid, name))
        if isinstance(self.gamma, (bool, str)) or not 1.0 < self.gamma < float("inf"):
            raise ValueError(f"gamma must be a number above 1, got {self.gamma!r}")

    @property
    def description(self) -> str:
        """str: The gas and its properties in one line."""
        text = f"{self.fluid}: gamma {self.gamma:g}"
        if self.viscous:
            text += f", Pr {self.prandtl:g}"
            if self.viscosity_law == "sutherland":
                text += f", Sutherland's constant {self.sutherland_temperature:g} K"
        return text

    @property
    def viscous(self) -> bool:
        """bool: Whether the equations have viscous terms."""
        return self.equations in ("navier_stokes", "rans")

    def gas(self):
        """Transport properties of a viscous run.

        Returns
        -------
        rans_warp.physics.viscous.ViscousGas
            Reynolds number and viscosity law.
        """
        from rans_warp.physics.viscous import ViscousGas

        return ViscousGas(reynolds=self.reynolds, prandtl=self.prandtl, viscosity_law=self.viscosity_law,
                          reference_temperature=self.reference_temperature,
                          sutherland_temperature=self.sutherland_temperature)

    def freestream(self) -> FreeStream:
        """Free-stream conditions.

        Returns
        -------
        FreeStream
            The nondimensional free stream.
        """
        return FreeStream(mach=self.mach, alpha=self.alpha, beta=self.beta, gamma=self.gamma)


@dataclass(frozen=True)
class WallConfig:
    """Values of one no-slip marker.

    Attributes
    ----------
    temperature : float
        :math:`T_w/T_\\infty` (used by isothermal walls).
    velocity : tuple of float
        Wall velocity in units of :math:`a_\\infty`.
    """

    temperature: float = 1.0
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self):
        if len(self.velocity) != 3:
            raise ValueError("velocity needs three components")
        object.__setattr__(self, "velocity", tuple(float(v) for v in self.velocity))
        if not self.temperature > 0.0:
            raise ValueError("temperature must be positive")


@dataclass(frozen=True)
class OutputConfig:
    """Output files.

    Attributes
    ----------
    directory : pathlib.Path
        Output directory, absolute.
    name : str
        Base name of the output files.
    force_interval : int
        Record the force coefficients in the history every this many steps
        (0: only at the end).
    restart_interval : int
        Also write the restart file ``<name>_restart.h5`` every this many steps
        (0: only at the end of the run).
    """

    directory: Path
    name: str = "solution"
    force_interval: int = 1
    restart_interval: int = 0

    @property
    def restart_file(self) -> Path:
        """pathlib.Path: The restart file this run writes."""
        return self.directory / f"{self.name}_restart.h5"


#: Accepted values of ``[parallel] method``.
PARTITION_METHODS = ("rcb", "metis")


@dataclass(frozen=True)
class ParallelConfig:
    """Mesh partitioning for runs on several devices (``[parallel]``).

    Attributes
    ----------
    partitions : int
        Number of partitions; 1 runs the serial solver.
    method : {"rcb", "metis"}
        Node partitioner (:func:`rans_warp.mesh.partition.partition_nodes`).
    devices : str, int, list of str or None
        Device specification of :func:`rans_warp.runtime.select_devices`
        (``None``: every GPU, else the CPU); partitions are assigned to them
        round-robin.
    overlap : int or None
        Cell layers per partition (``None``: the smallest that gives exact
        owned rows and complete preconditioner rows,
        :math:`\\max(L_{req}, k + 1)`).
    """

    partitions: int = 1
    method: str = "rcb"
    devices: str | int | list | None = None
    overlap: int | None = None

    def __post_init__(self):
        if self.partitions < 1:
            raise ValueError("partitions must be >= 1")
        if self.method not in PARTITION_METHODS:
            raise ValueError(f"method must be one of {PARTITION_METHODS}, got {self.method!r}")
        if self.overlap is not None and self.overlap < 1:
            raise ValueError("overlap must be >= 1")


@dataclass(frozen=True)
class RestartConfig:
    """Start from a restart file (``[solver] restart`` and ``restart_cfl``).

    Attributes
    ----------
    file : pathlib.Path
        Restart file (:mod:`rans_warp.io.restart`), absolute.
    cfl : float or None
        CFL number of the first step (``None``: the one saved in the file).
    """

    file: Path
    cfl: float | None = None

    def __post_init__(self):
        if self.cfl is not None and not self.cfl > 0.0:
            raise ValueError("restart_cfl must be positive")


#: Free-stream parameters a gradient can be taken with respect to (keys of ``[flow]``).
FLOW_PARAMETERS = ("alpha", "beta", "mach", "reynolds")


@dataclass(frozen=True)
class AdjointConfig:
    """Adjoint solves (``[adjoint]``, used by ``rans-warp adjoint``).

    Attributes
    ----------
    coefficients : tuple of str
        Force coefficients (:data:`rans_warp.post.forces.COEFFICIENTS`), one linear solve each.
    parameters : tuple of str
        Free-stream parameters of the gradients, from :data:`FLOW_PARAMETERS`.
    shape : bool
        Also compute the gradients with respect to the wall shape (:mod:`rans_warp.solver.shape`).
    linear_tol : float
        Relative tolerance of the linear solves.
    linear_restart, linear_maxiter : int
        Krylov subspace size and maximum iterations.
    preconditioner : str
        Kind of preconditioner (:data:`rans_warp.linalg.precond.KINDS`).
    ilu_fill : int
        Level of fill of ``"iluk"``.
    ilu_precision : str
        Precision of the stored factors, ``"double"`` or ``"single"``.

    Notes
    -----
    ``turbulence_scale`` and ``schwarz_overlap`` are those of ``[solver]``.
    """

    coefficients: tuple[str, ...] = ("CL", "CD", "CM")
    parameters: tuple[str, ...] = ("alpha", "mach")
    shape: bool = False
    linear_tol: float = 1e-8
    linear_restart: int = 200
    linear_maxiter: int = 2000
    preconditioner: str = "iluk"
    ilu_fill: int = 1
    ilu_precision: str = "double"

    def __post_init__(self):
        for name, allowed in (("coefficients", COEFFICIENTS), ("parameters", FLOW_PARAMETERS)):
            values = getattr(self, name)
            if isinstance(values, str) or not all(isinstance(v, str) for v in values):
                raise ValueError(f"{name} must be a list of names")
            unknown = [v for v in values if v not in allowed]
            if unknown:
                raise ValueError(f"unknown {name} {unknown}; choose from {list(allowed)}")
            object.__setattr__(self, name, tuple(dict.fromkeys(values)))
        if not self.coefficients:
            raise ValueError("coefficients must not be empty")
        if not isinstance(self.shape, bool):
            raise ValueError("shape must be true or false")
        if self.preconditioner not in KINDS:
            raise ValueError(f"unknown preconditioner {self.preconditioner!r}; choose from {sorted(KINDS)}")
        check_ilu_precision(self.preconditioner, self.ilu_precision)
        if not 0.0 < self.linear_tol < 1.0:
            raise ValueError("linear_tol must be between 0 and 1")
        if self.linear_restart < 1 or self.linear_maxiter < 1 or self.ilu_fill < 0:
            raise ValueError("linear_restart and linear_maxiter must be positive, ilu_fill non-negative")


@dataclass(frozen=True)
class LFDConfig:
    """Linearized frequency domain (``[lfd]``, used by ``rans-warp lfd``).

    Attributes
    ----------
    modes : tuple of str
        Motions, ``"pitch"`` and ``"plunge"`` (:func:`rans_warp.solver.lfd.rigid_mode`).
    reduced_frequencies : tuple of float
        :math:`k = \\omega c/(2U_\\infty)`; zero gives the derivatives of the steady coefficients.
    coefficients : tuple of str
        Force coefficients (:data:`rans_warp.post.forces.COEFFICIENTS`). They take no further linear solves.
    pitch_center : tuple of float or None
        A point of the pitch axis (``None``: the moment center).
    mesh_motion : str
        ``"rigid"``: the whole mesh moves; ``"deforming"``: the walls move and the far field stays at rest.
    linear_tol, linear_restart, linear_maxiter, preconditioner, ilu_fill, ilu_precision
        Linear solver, as in :class:`AdjointConfig`.
    shift : float
        :math:`\\theta` in the matrix :math:`J + \\theta\\omega M` that the preconditioner factorizes.
    """

    modes: tuple[str, ...] = ("pitch",)
    reduced_frequencies: tuple[float, ...] = (0.0, 0.1)
    coefficients: tuple[str, ...] = ("CL", "CD", "CM")
    pitch_center: tuple[float, float, float] | None = None
    mesh_motion: str = "rigid"
    linear_tol: float = 1e-8
    linear_restart: int = 200
    linear_maxiter: int = 2000
    preconditioner: str = "iluk"
    ilu_fill: int = 1
    ilu_precision: str = "double"
    shift: float = 1.0

    def __post_init__(self):
        for name, allowed in (("modes", ("pitch", "plunge")), ("coefficients", COEFFICIENTS)):
            values = getattr(self, name)
            if isinstance(values, str) or not values or any(v not in allowed for v in values):
                raise ValueError(f"{name} must be a list of names from {list(allowed)}, got {values!r}")
            object.__setattr__(self, name, tuple(dict.fromkeys(values)))
        k = self.reduced_frequencies
        if isinstance(k, (str, bytes)) or not k or any(isinstance(v, (bool, str)) or not 0.0 <= v < float("inf") for v in k):
            raise ValueError("reduced_frequencies must be a list of non-negative numbers")
        object.__setattr__(self, "reduced_frequencies", tuple(float(v) for v in k))
        if self.pitch_center is not None:
            if len(self.pitch_center) != 3:
                raise ValueError("pitch_center needs three coordinates")
            object.__setattr__(self, "pitch_center", tuple(float(v) for v in self.pitch_center))
        if self.mesh_motion not in ("rigid", "deforming"):
            raise ValueError(f"mesh_motion must be 'rigid' or 'deforming', got {self.mesh_motion!r}")
        if self.preconditioner not in KINDS:
            raise ValueError(f"unknown preconditioner {self.preconditioner!r}; choose from {sorted(KINDS)}")
        check_ilu_precision(self.preconditioner, self.ilu_precision)
        if not 0.0 < self.linear_tol < 1.0:
            raise ValueError("linear_tol must be between 0 and 1")
        if self.linear_restart < 1 or self.linear_maxiter < 1 or self.ilu_fill < 0 or self.shift < 0.0:
            raise ValueError("linear_restart and linear_maxiter must be positive, ilu_fill and shift non-negative")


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
    walls : dict of str to WallConfig
        Temperature and velocity of no-slip markers (default: at rest, :math:`T_\\infty`).
    discretization : EulerSettings
        Discretization settings.
    solver : PTCSettings
        Nonlinear solver settings.
    output : OutputConfig
        Output files.
    device : str or None
        Warp device alias (``None`` for the default device).
    turbulence : SAModel or None
        Turbulence model options (``equations = "rans"`` only).
    reference : ReferenceValues
        Reference values of the force coefficients.
    restart : RestartConfig or None
        Continue from a restart file (``None``: start from the free stream).
    parallel : ParallelConfig
        Mesh partitioning (default: one partition).
    adjoint : AdjointConfig
        Adjoint solves.
    design : DesignConfig or None
        Shape design (``None``: no ``[design]`` section).
    lfd : LFDConfig
        Linearized frequency domain.
    aeroelastic : AeroelasticConfig or None
        Structure and generalized forces (``None``: no ``[aeroelastic]`` section).
    flutter : FlutterConfig or None
        Flutter solution (``None``: no ``[flutter]`` section).
    initial_layer : float
        Thickness (grid units) of the layer in which the initial velocity grows from zero at the walls to the
        free stream (:func:`rans_warp.solver.driver.initial_state`; 0: the uniform free stream).
    """

    mesh: MeshConfig
    flow: FlowConfig = field(default_factory=FlowConfig)
    boundaries: dict[str, BCKind] = field(default_factory=dict)
    walls: dict[str, WallConfig] = field(default_factory=dict)
    discretization: EulerSettings = field(default_factory=EulerSettings)
    solver: PTCSettings = field(default_factory=PTCSettings)
    output: OutputConfig = field(default_factory=lambda: OutputConfig(Path("output").resolve()))
    device: str | None = None
    turbulence: SAModel | None = None
    reference: ReferenceValues = field(default_factory=ReferenceValues)
    restart: RestartConfig | None = None
    parallel: ParallelConfig = field(default_factory=ParallelConfig)
    adjoint: AdjointConfig = field(default_factory=AdjointConfig)
    design: DesignConfig | None = None
    lfd: LFDConfig = field(default_factory=LFDConfig)
    aeroelastic: AeroelasticConfig | None = None
    flutter: FlutterConfig | None = None
    initial_layer: float = 0.0


_SECTIONS = {"mesh", "flow", "boundaries", "walls", "discretization", "solver", "output", "runtime", "turbulence",
             "reference", "parallel", "adjoint", "design", "lfd", "aeroelastic", "flutter"}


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
    if flow.equations not in EQUATIONS:
        raise CaseError(f"Unsupported equations {flow.equations!r} (available: {list(EQUATIONS)})")
    if flow.viscous:
        if flow.reynolds is None:
            raise CaseError(f"[flow] needs 'reynolds' for equations = {flow.equations!r}")
        try:
            flow.gas()
        except ValueError as exc:
            raise CaseError(f"Invalid [flow]: {exc}") from exc
    elif flow.reynolds is not None:
        raise CaseError("[flow] 'reynolds' is only used with equations = 'navier_stokes' or 'rans'")

    turbulence = None
    if "turbulence" in data and flow.equations != "rans":
        raise CaseError("[turbulence] needs equations = 'rans'")
    if flow.equations == "rans":
        tdata = dict(data.get("turbulence", {}))
        model = str(tdata.pop("model", "sa-neg"))
        try:
            opts = parse_model_name(model)
        except ValueError:
            raise CaseError(f"Unknown turbulence model {model!r} (available: {list(TURBULENCE_MODELS)}, "
                            "corrections in any order and spelling, e.g. 'sa-rc-qcr')") from None
        # the name switches corrections on (and ft2 off with "noft2"); keys may add, not contradict
        named = {k: v for k, v in opts.items() if v != (k == "ft2")}
        for k, v in named.items():
            if k in tdata and tdata[k] != v:
                raise CaseError(f"[turbulence] {k} = {tdata[k]!r} contradicts model = {model!r}")
            tdata[k] = v
        turbulence = _build(SAModel, tdata, "turbulence")
    reference = _build(ReferenceValues, data.get("reference", {}), "reference")

    walls = {}
    for name, values in data.get("walls", {}).items():
        if not isinstance(values, dict):
            raise CaseError(f"[walls.{name}] must be a table")
        walls[name] = _build(WallConfig, values, f"walls.{name}")
    if walls and not flow.viscous:
        raise CaseError("[walls] needs viscous equations ('navier_stokes' or 'rans')")

    boundaries = {}
    for name, kind in data.get("boundaries", {}).items():
        try:
            boundaries[name] = BCKind[str(kind).upper()]
        except KeyError:
            raise CaseError(f"Unknown boundary condition {kind!r} for marker {name!r}; "
                            f"choose from {[k.name.lower() for k in BCKind]}") from None

    if reference.markers is not None and boundaries:
        unknown = set(reference.markers) - set(boundaries)
        if unknown:
            raise CaseError(f"[reference] markers {sorted(unknown)} have no entry in [boundaries]")

    disc = _build(EulerSettings, data.get("discretization", {}), "discretization")
    sdata = dict(data.get("solver", {}))
    restart_file, restart_cfl = sdata.pop("restart", None), sdata.pop("restart_cfl", None)
    layer = sdata.pop("initial_layer", 0.0)
    if isinstance(layer, (bool, str)) or not 0.0 <= layer < float("inf"):
        raise CaseError("Invalid [solver]: initial_layer must be a non-negative number")
    if layer > 0.0 and flow.equations != "rans":
        raise CaseError("[solver] initial_layer needs equations = 'rans' (it uses the wall distance)")
    solver = _build(PTCSettings, sdata, "solver")
    restart = None
    if restart_file is not None:
        try:
            restart = RestartConfig((base / str(restart_file)).resolve(),
                                    None if restart_cfl is None else float(restart_cfl))
        except (TypeError, ValueError) as exc:
            raise CaseError(f"Invalid [solver]: {exc}") from exc
    elif restart_cfl is not None:
        raise CaseError("[solver] 'restart_cfl' needs 'restart'")
    out = dict(data.get("output", {}))
    out_cfg = _build(OutputConfig, out, "output", directory=(base / out.get("directory", "output")).resolve())
    runtime = dict(data.get("runtime", {}))
    unknown = set(runtime) - {"device"}
    if unknown:
        raise CaseError(f"Unknown key(s) in [runtime]: {sorted(unknown)}; allowed: ['device']")
    if out_cfg.force_interval < 0:
        raise CaseError("Invalid [output]: force_interval must be non-negative")
    if out_cfg.restart_interval < 0:
        raise CaseError("Invalid [output]: restart_interval must be non-negative")
    parallel = _build(ParallelConfig, data.get("parallel", {}), "parallel")
    if parallel.partitions > 1 and solver.irs_coefficient > 0.0:
        raise CaseError("[solver] irs_coefficient is not available with [parallel] partitions > 1")
    adjoint = _build(AdjointConfig, data.get("adjoint", {}), "adjoint")
    if "reynolds" in adjoint.parameters and not flow.viscous:
        raise CaseError("[adjoint] parameter 'reynolds' needs viscous equations")
    design = _build(DesignConfig, data["design"], "design") if "design" in data else None
    if design is not None and boundaries and design.markers is not None and set(design.markers) - set(boundaries):
        raise CaseError(f"[design] markers {sorted(set(design.markers) - set(boundaries))} have no entry in [boundaries]")
    aeroelastic = None
    if "aeroelastic" in data:
        adata = dict(data["aeroelastic"])
        if "structure" not in adata:
            raise CaseError("[aeroelastic] needs a 'structure' file")
        aeroelastic = _build(AeroelasticConfig, adata, "aeroelastic", structure=(base / str(adata["structure"])).resolve())
    flutter = _build(FlutterConfig, data["flutter"], "flutter") if "flutter" in data else None
    return CaseConfig(mesh_cfg, flow, boundaries, walls, disc, solver, out_cfg, runtime.get("device"), turbulence,
                      reference, restart, parallel, adjoint, design, _build(LFDConfig, data.get("lfd", {}), "lfd"),
                      aeroelastic, flutter, float(layer))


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
