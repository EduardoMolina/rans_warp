"""A discretization split over mesh partitions (milestone M7).

:class:`DistributedDiscretization` builds one serial discretization
(:class:`~rans_warp.discretization.euler.EulerDiscretization` or a subclass) per
partition, on the partition's local mesh and device, through a user factory.
Each one evaluates residuals and Jacobians of its whole local mesh with the
serial kernels; the rows of the owned nodes equal the serial rows to round-off
when the partitions have enough cell layers (:func:`required_overlap`), and the
halo rows are then replaced by their owners' rows (halo exchange). Nothing in
the serial discretizations knows about partitions.

Quantities that need the whole mesh are computed once on the global mesh and
handed to the factory: the RANS wall distance is the example
(:func:`rans_factory`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import chain
from types import SimpleNamespace

import numpy as np
import warp as wp

from rans_warp.discretization.euler import BCKind, EulerDiscretization
from rans_warp.linalg.distributed import DistributedLayout, DistributedMatrix, DistributedVector, PerPart
from rans_warp.mesh.partition import Partition, PartitionedMesh
from rans_warp.types import mat66d, vec6d

__all__ = ["DistributedDiscretization", "global_wall_distance", "rans_factory", "required_overlap"]


def required_overlap(viscous: bool, viscous_strong_residual: bool = True) -> int:
    """Cell layers a partition needs for exact owned rows.

    Parameters
    ----------
    viscous : bool
        Whether the discretization has viscous terms.
    viscous_strong_residual : bool, optional
        Whether the SUPG strong residual includes the reconstructed viscous flux.

    Returns
    -------
    int
        1 for element-local terms; 3 with the reconstructed viscous flux, whose
        nodal values come from patches of two cell rings at boundary nodes.
    """
    return 3 if viscous and viscous_strong_residual else 1


def rans_factory(mesh, device=None, **kwargs) -> Callable[[Partition, wp.context.Device], EulerDiscretization]:
    """Factory of RANS discretizations with the wall distance of the global mesh.

    Parameters
    ----------
    mesh : UnstructuredMesh
        Global mesh.
    device : warp.context.Device or str, optional
        Device of the global wall-distance query.
    **kwargs
        Arguments of :class:`~rans_warp.discretization.rans.RANSDiscretization`
        except ``mesh``, ``wall_distance`` and ``device`` (passed by keyword).

    Returns
    -------
    callable
        ``factory(partition, device)``.
    """
    from rans_warp.discretization.rans import RANSDiscretization  # noqa: PLC0415

    wd = global_wall_distance(mesh, kwargs.get("bcs"), device)

    def factory(part: Partition, dev) -> EulerDiscretization:
        return RANSDiscretization(part.mesh, **kwargs, wall_distance=wd[part.global_nodes], device=dev)

    return factory


def global_wall_distance(mesh, bcs=None, device=None) -> np.ndarray:
    """Distance of every node to the no-slip walls of the global mesh.

    The walls are the markers that the viscous discretizations treat as
    no-slip walls (explicit ``bcs`` first, then the CGNS ``bc_type``).

    Parameters
    ----------
    mesh : UnstructuredMesh
        Global mesh.
    bcs : mapping of str to BCKind or str, optional
        Boundary conditions by marker.
    device : warp.context.Device or str, optional
        Device of the query.

    Returns
    -------
    numpy.ndarray
        Wall distance per node (``inf`` without walls).
    """
    from rans_warp.discretization.navier_stokes import NavierStokesDiscretization  # noqa: PLC0415
    from rans_warp.mesh.wall_distance import wall_distance  # noqa: PLC0415

    probe = SimpleNamespace(mesh=mesh, cgns_bc_kinds=NavierStokesDiscretization.cgns_bc_kinds, viscous=True)
    kinds = NavierStokesDiscretization._resolve_bcs(probe, bcs or {})
    counts = mesh.marker_face_counts()
    walls = [n for n, k in kinds.items()
             if k in (BCKind.NO_SLIP_ADIABATIC, BCKind.NO_SLIP_ISOTHERMAL) and counts.get(n, 0)]
    if not walls:
        return np.full(mesh.n_nodes, np.inf)
    return wall_distance(mesh, walls, wp.get_device(device))


class DistributedDiscretization:
    """Residual and Jacobian of a partitioned mesh.

    Parameters
    ----------
    pmesh : PartitionedMesh
        Partitions (with :func:`required_overlap` cell layers or more).
    factory : callable
        ``factory(partition, device)`` returns the serial discretization of a
        partition's local mesh on a device.
    devices : sequence of warp.context.Device or str, optional
        Devices, assigned to partitions round-robin (default: the current device).

    Attributes
    ----------
    layout : DistributedLayout
        Partitions, devices and halo exchange.
    parts : list of EulerDiscretization
        The local discretizations.
    mesh : UnstructuredMesh
        The global mesh.
    volumes : PerPart
        Lumped nodal volumes per partition (consistent: owners' values).
    pseudo_time_mask : PerPart or None
        Strong-condition masks per partition (consistent), ``None`` without
        strong conditions.

    Notes
    -----
    It also offers the attributes of the serial discretization that the run
    driver and the force integration read (``freestream``, ``settings``,
    ``bc_kinds``, ``variables``, ``viscous``, ``wall_nodes``, ...), on the
    global mesh; methods that return host arrays (``conservative``,
    ``wall_forces``, ``eddy_viscosity``) gather the owned values.
    """

    def __init__(self, pmesh: PartitionedMesh, factory: Callable[[Partition, wp.context.Device], EulerDiscretization],
                 devices: Sequence | None = None):
        self.layout = DistributedLayout(pmesh, devices)
        self.pmesh = pmesh
        self.parts = [factory(part, dev) for part, dev in zip(pmesh.parts, self.layout.devices)]
        need = required_overlap(self.parts[0].viscous, getattr(self.parts[0], "viscous_strong_residual", False))
        if pmesh.overlap < need:
            raise ValueError(f"This discretization needs partitions with overlap >= {need}, got {pmesh.overlap}")
        self.mesh = pmesh.mesh
        # nodal data of deep halo nodes lack cells (volumes, time scales) or wall faces (masks): owners' values
        self.volumes = self._consistent([d.volumes for d in self.parts])
        masks = [getattr(d, "pseudo_time_mask", None) for d in self.parts]
        if all(m is None for m in masks):
            self.pseudo_time_mask = None
        else:
            self.pseudo_time_mask = self._consistent([
                wp.array(np.ones((p.n_local, 6)), dtype=vec6d, device=dev) if m is None else wp.clone(m)
                for m, p, dev in zip(masks, pmesh.parts, self.layout.devices)])
        first = self.parts[0]
        for name in ("freestream", "settings", "bc_kinds", "gas", "turbulence", "viscous_params", "U_inf"):
            if hasattr(first, name):
                setattr(self, name, getattr(first, name))
        self._wall_nodes = None
        self._sample_wall = None

    def _consistent(self, arrays: list) -> PerPart:
        arrays = PerPart(arrays)
        self.layout.exchange.exchange(arrays)
        return arrays

    # -- serial-discretization attributes ------------------------------------
    @property
    def device(self):
        """warp.context.Device: Device of partition 0."""
        return self.layout.devices[0]

    @property
    def viscous(self) -> bool:
        """bool: Whether the discretization has viscous terms."""
        return self.parts[0].viscous

    @property
    def turbulent(self) -> bool:
        """bool: Whether the discretization includes the SA model."""
        return getattr(self.parts[0], "turbulent", False)

    @property
    def variables(self) -> str:
        """str: The nodal unknowns (``"conservative"`` or ``"primitive"``)."""
        return self.parts[0].variables

    @property
    def viscous_strong_residual(self) -> bool:
        """bool: Whether the SUPG strong residual includes the reconstructed viscous flux."""
        return bool(getattr(self.parts[0], "viscous_strong_residual", False))

    @property
    def wall_markers(self) -> list:
        """list of str: No-slip markers."""
        return list(getattr(self.parts[0], "wall_markers", []))

    @property
    def wall_nodes(self) -> np.ndarray:
        """numpy.ndarray: Global no-slip wall nodes (sorted), as the serial discretization numbers them."""
        if self._wall_nodes is None:
            nodes = [p.global_nodes[d.wall_nodes[d.wall_nodes < p.n_owned]]
                     for p, d in zip(self.pmesh.parts, self.parts) if hasattr(d, "wall_nodes")]
            self._wall_nodes = np.sort(np.concatenate(nodes)).astype(np.int32) if nodes else np.zeros(0, np.int32)
        return self._wall_nodes

    @property
    def wall_distance(self) -> np.ndarray:
        """numpy.ndarray: Global nodal wall distance (RANS)."""
        return self.pmesh.gather([d.wall_distance for d in self.parts])

    def conservative(self, X) -> np.ndarray:
        """Global conservative state (host) of distributed or global nodal unknowns."""
        if isinstance(X, DistributedVector):
            X = X.numpy()
        return self.parts[0].conservative(X)

    def solver_state(self, U: np.ndarray) -> DistributedVector:
        """Distributed nodal unknowns from a global conservative state."""
        return self.from_global(self.parts[0].solver_state(U).numpy())

    def eddy_viscosity(self, X: DistributedVector) -> np.ndarray:
        """Global nodal eddy viscosity (RANS)."""
        return self.pmesh.gather([d.eddy_viscosity(x) for d, x in zip(self.parts, X.parts)])

    def nodal_sampler(self, nodes: np.ndarray):
        """Function that brings the values at some global nodes to the host (see the serial method).

        Parameters
        ----------
        nodes : numpy.ndarray
            Global node indices.

        Returns
        -------
        callable
            ``sample(X) -> numpy.ndarray`` for a :class:`~rans_warp.linalg.distributed.DistributedVector`.
        """
        nodes = np.asarray(nodes)
        owner = self.pmesh.owner[nodes]
        picks = []
        for p, (part, d) in enumerate(zip(self.pmesh.parts, self.parts)):
            at = np.nonzero(owner == p)[0]
            if len(at):  # the owned nodes are numbered in global order
                picks.append((p, at, d.nodal_sampler(np.searchsorted(part.global_nodes[: part.n_owned], nodes[at]))))

        def sample(X: DistributedVector) -> np.ndarray:
            out = np.empty((len(nodes), 6))
            for p, at, pick in picks:
                out[at] = pick(X.parts[p])
            return out

        return sample

    def wall_reaction(self, X: DistributedVector) -> np.ndarray:
        """Viscous force on the wall at the global nodes :attr:`wall_nodes` (see the serial method)."""
        if self._sample_wall is None:
            self._sample_wall = self.nodal_sampler(self.wall_nodes)
        R = DistributedVector([d.residual(x, strong=False) for d, x in zip(self.parts, X.parts)], self.layout)
        return -self._sample_wall(R)[:, 1:4]

    def wall_forces(self, X: DistributedVector) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pressure and viscous force and lumped area per global wall node (see the serial method).

        Owned wall nodes see all their wall faces and their weak-form rows are
        exact, so each partition contributes its owned wall nodes.
        """
        nodes = self.wall_nodes
        P, V, A = np.zeros((len(nodes), 3)), np.zeros((len(nodes), 3)), np.zeros(len(nodes))
        for part, d, x in zip(self.pmesh.parts, self.parts, X.parts):
            if not len(d.wall_nodes):
                continue
            p_, v_, a_ = d.wall_forces(x)
            own = d.wall_nodes < part.n_owned
            idx = np.searchsorted(nodes, part.global_nodes[d.wall_nodes[own]])
            P[idx], V[idx], A[idx] = p_[own], v_[own], a_[own]
        return P, V, A

    @property
    def patterns(self) -> list:
        """list of SparsityPattern: Local Jacobian patterns."""
        return [d.pattern for d in self.parts]

    # -- states --------------------------------------------------------------
    def vector(self, parts: list[wp.array]) -> DistributedVector:
        """A consistent distributed vector from local arrays (halos refreshed)."""
        return self.layout.from_local(parts)

    def from_global(self, values: np.ndarray) -> DistributedVector:
        """Scatter a global nodal state (``(n_nodes, 6)``) to the partitions."""
        return self.layout.from_global(values)

    def freestream_state(self) -> DistributedVector:
        """The serial free-stream state (strong conditions imposed) of every owned node."""
        return self.vector([d.freestream_state() for d in self.parts])

    def time_matrix(self, X: DistributedVector) -> PerPart | None:
        """Nodal :math:`\\partial U/\\partial X` per partition (``None`` for conservative unknowns)."""
        mats = [d.time_matrix(x) for d, x in zip(self.parts, X.parts)]
        return None if mats[0] is None else PerPart(mats)

    def nodal_time_scale(self, coeffs: list) -> PerPart:
        """Local time-step scale per node (consistent: owners' values)."""
        return self._consistent([d.nodal_time_scale(c) for d, c in zip(self.parts, coeffs)])

    # -- evaluation ----------------------------------------------------------
    def coefficients(self, X: DistributedVector) -> list:
        """Frozen cell coefficients of every partition."""
        return [d.coefficients(x) for d, x in zip(self.parts, X.parts)]

    def residual(self, X: DistributedVector, coeffs: list | None = None, out: DistributedVector | None = None,
                 **kwargs) -> DistributedVector:
        """Residual of the owned nodes; halo values from their owners.

        Parameters
        ----------
        X : DistributedVector
            Consistent nodal unknowns.
        coeffs : list, optional
            Coefficients per partition (default: evaluated at ``X``).
        out : DistributedVector, optional
            Output, overwritten.
        **kwargs
            Passed to every local ``residual`` (e.g. ``strong=False``).

        Returns
        -------
        DistributedVector
            The consistent residual.
        """
        coeffs = coeffs or [None] * len(self.parts)
        res = [d.residual(x, c, None if out is None else o, **kwargs)
               for d, x, c, o in zip(self.parts, X.parts, coeffs, out.parts if out is not None else coeffs)]
        return out.exchange() if out is not None else self.vector(res)

    def jacobian(self, X: DistributedVector, coeffs: list | None = None,
                 out: DistributedMatrix | None = None) -> DistributedMatrix:
        """Jacobian, distributed by rows (owned rows are exact).

        Parameters
        ----------
        X : DistributedVector
            Consistent nodal unknowns.
        coeffs : list, optional
            Coefficients per partition.
        out : DistributedMatrix, optional
            Matrices to overwrite.

        Returns
        -------
        DistributedMatrix
            The local Jacobians.
        """
        if out is None:
            out = DistributedMatrix([d.pattern.make_matrix(mat66d) for d in self.parts], self.layout)
        by_device: dict[str, list] = {}
        for d, x, c, A in zip(self.parts, X.parts, coeffs or [None] * len(self.parts), out.mats):
            by_device.setdefault(d.device.alias, []).append(d.jacobian_batches(x, c or d.coefficients(x), A))
        # one batch per GPU in turn: all launches of one GPU first would fill its queue and leave the others idle
        work = [chain.from_iterable(batches) for batches in by_device.values()]
        while work:
            work = [w for w in work if next(w, work) is not work]
        return out
