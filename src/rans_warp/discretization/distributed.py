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
from types import SimpleNamespace

import numpy as np
import warp as wp

from rans_warp.discretization.euler import BCKind, EulerDiscretization
from rans_warp.linalg.distributed import DistributedLayout, DistributedMatrix, DistributedVector
from rans_warp.mesh.partition import Partition, PartitionedMesh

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
    """

    def __init__(self, pmesh: PartitionedMesh, factory: Callable[[Partition, wp.context.Device], EulerDiscretization],
                 devices: Sequence | None = None):
        self.layout = DistributedLayout(pmesh, devices)
        self.pmesh = pmesh
        self.parts = [factory(part, dev) for part, dev in zip(pmesh.parts, self.layout.devices)]
        need = required_overlap(self.parts[0].viscous, getattr(self.parts[0], "viscous_strong_residual", False))
        if pmesh.overlap < need:
            raise ValueError(f"This discretization needs partitions with overlap >= {need}, got {pmesh.overlap}")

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
        coeffs = coeffs or [None] * len(self.parts)
        mats = [d.jacobian(x, c, None if out is None else o)
                for d, x, c, o in zip(self.parts, X.parts, coeffs, out.mats if out is not None else coeffs)]
        return DistributedMatrix(mats, self.layout) if out is None else out
