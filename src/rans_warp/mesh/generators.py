"""Small analytic meshes for tests, examples and verification studies.

:func:`box_mesh` builds conforming meshes of a box made of one cell type or
of all four types:

* ``"hex"``: structured hexahedra;
* ``"tet"``: each hexahedron split into 6 tetrahedra (Freudenthal/Kuhn
  split, conforming across cells);
* ``"prism"``: each hexahedron split into 2 prisms along an xy diagonal;
* ``"pyramid"``: each hexahedron split into 6 pyramids around an added
  center node;
* ``"mixed"``: hexahedra and prisms (half of the columns each) topped by a
  cap layer of pyramids and tetrahedra, plus "gap" tetrahedra between the
  cap cells. The cap's upper surface is jagged; its faces get the marker
  ``"cap"``.

Boundary faces are the exterior faces of the volume mesh, named after the
box side they lie on: ``xmin, xmax, ymin, ymax, zmin, zmax`` (and ``cap``).
Optionally, interior nodes are randomly displaced to obtain distorted cells.

:func:`ramp_mesh` and :func:`bump_mesh` map a box onto 2-D-like flow domains
(one cell thick in z) with a deformed lower wall: a compression ramp for
oblique-shock tests and a channel with a smooth bump. Their markers keep the
box names (``ymin`` is the lower wall). :func:`flat_plate_mesh` builds a
boundary-layer grid over a flat plate with a symmetry plane upstream of the
leading edge (Blasius validation).
"""

from __future__ import annotations

from itertools import permutations

import numpy as np

from rans_warp.mesh.elements import CELL_INFO, CellType
from rans_warp.mesh.geometry import cell_volumes_numpy
from rans_warp.mesh.mesh import Marker, UnstructuredMesh
from rans_warp.mesh.topology import exterior_faces, mark_exterior_faces

__all__ = [
    "box_mesh", "bump_mesh", "classify_box_faces", "cluster_toward_wall", "flat_plate_mesh", "geometric_spacing",
    "map_mesh", "perturb_interior_nodes", "ramp_mesh",
]

_KINDS = ("hex", "tet", "prism", "pyramid", "mixed")


def _grid_nodes(n, lengths, origin):
    nx, ny, nz = n
    xs = [np.linspace(o, o + L, k + 1) for o, L, k in zip(origin, lengths, (nx, ny, nz))]
    z, y, x = np.meshgrid(xs[2], xs[1], xs[0], indexing="ij")
    return np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)


def _node_index(n):
    nx, ny, _ = n

    def idx(i, j, k):
        return i + (nx + 1) * (j + (ny + 1) * k)

    return idx


def _hex_cells(n):
    nx, ny, nz = n
    idx = _node_index(n)
    k, j, i = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    i, j, k = i.ravel(), j.ravel(), k.ravel()
    return np.stack(
        [idx(i, j, k), idx(i + 1, j, k), idx(i + 1, j + 1, k), idx(i, j + 1, k),
         idx(i, j, k + 1), idx(i + 1, j, k + 1), idx(i + 1, j + 1, k + 1), idx(i, j + 1, k + 1)],
        axis=1,
    )


def _orient(coords, conn, ct):
    vol, _ = cell_volumes_numpy(coords, conn, ct)
    neg = vol < 0
    if np.any(neg):
        conn = conn.copy()
        conn[neg] = conn[neg][:, list(CELL_INFO[ct].mirror)]
    return conn


# corner bit pattern (dx, dy, dz) -> local hex node
_HEX_CORNER = {(0, 0, 0): 0, (1, 0, 0): 1, (1, 1, 0): 2, (0, 1, 0): 3,
               (0, 0, 1): 4, (1, 0, 1): 5, (1, 1, 1): 6, (0, 1, 1): 7}


def _split_tets(hexes):
    tets = []
    for perm in permutations(range(3)):
        b = [0, 0, 0]
        path = [_HEX_CORNER[tuple(b)]]
        for axis in perm:
            b[axis] = 1
            path.append(_HEX_CORNER[tuple(b)])
        tets.append(hexes[:, path])
    return np.concatenate(tets)


def _split_prisms(hexes):
    a = hexes[:, [0, 1, 2, 4, 5, 6]]
    b = hexes[:, [0, 2, 3, 4, 6, 7]]
    return np.concatenate([a, b])


def _split_pyramids(coords, hexes):
    centers = coords[hexes].mean(axis=1)
    c_idx = np.arange(len(coords), len(coords) + len(hexes))
    pyrs = []
    for ft, face in CELL_INFO[CellType.HEX].faces:
        base = hexes[:, list(face[::-1])]  # reversed outward face: normal toward center
        pyrs.append(np.concatenate([base, c_idx[:, None]], axis=1))
    return np.concatenate([coords, centers]), np.concatenate(pyrs)


def _mixed(n, lengths, origin):
    nx, ny, nz = n
    if nx < 2:
        raise ValueError("The mixed mesh needs at least 2 cells in x.")
    coords = _grid_nodes(n, lengths, origin)
    hexes = _hex_cells(n)
    i_of_cell = np.tile(np.arange(nx), ny * nz)
    quad_cols = i_of_cell < nx // 2
    cells = {CellType.HEX: hexes[quad_cols], CellType.PRISM: _split_prisms(hexes[~quad_cols])}

    # top surface faces (k = nz), with the same quad/triangle split as the columns
    top = _hex_cells((nx, ny, 1))[:, 4:] + (nx + 1) * (ny + 1) * (nz - 1)
    top_quad_cols = np.tile(np.arange(nx), ny) < nx // 2
    quads = top[top_quad_cols]
    tq = top[~top_quad_cols]
    tris = np.concatenate([tq[:, [0, 1, 2]], tq[:, [0, 2, 3]]])

    h = lengths[2] / nz
    faces_all = [quads, tris]
    apex_start = len(coords)
    apexes = np.concatenate([coords[quads].mean(axis=1), coords[tris].mean(axis=1)]) + np.array([0.0, 0.0, h])
    coords = np.concatenate([coords, apexes])
    q_apex = apex_start + np.arange(len(quads))
    t_apex = apex_start + len(quads) + np.arange(len(tris))
    cells[CellType.PYR] = np.concatenate([quads, q_apex[:, None]], axis=1)
    cap_tets = [np.concatenate([tris, t_apex[:, None]], axis=1)]

    # gap tets over interior edges of the top surface
    edge_faces: dict[tuple[int, int], list[int]] = {}
    face_apex = np.concatenate([q_apex, t_apex])
    fid = 0  # face ids: quads first, then triangles (same order as face_apex)
    for group in faces_all:
        for f in group:
            m = len(f)
            for a in range(m):
                e = tuple(sorted((int(f[a]), int(f[(a + 1) % m]))))
                edge_faces.setdefault(e, []).append(fid)
            fid += 1
    gap = [(e[0], e[1], face_apex[fs[0]], face_apex[fs[1]]) for e, fs in edge_faces.items() if len(fs) == 2]
    cap_tets.append(np.array(gap, dtype=np.int64).reshape(-1, 4))
    cells[CellType.TET] = np.concatenate(cap_tets)
    return coords, cells


def classify_box_faces(lo, hi, tol: float = 1e-9):
    """Make a face classifier that names faces after the box side they lie on.

    Parameters
    ----------
    lo, hi : array_like
        Box corners.
    tol : float, optional
        Relative tolerance on the coordinates (scaled by the box size).

    Returns
    -------
    callable
        ``classify(face_type, faces, coords) -> numpy.ndarray of str``, usable
        with :func:`rans_warp.mesh.topology.mark_exterior_faces`. Faces not on a
        box side are named ``"cap"``.
    """
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    eps = tol * float(np.max(hi - lo))
    names = (("xmin", 0, lo[0]), ("xmax", 0, hi[0]), ("ymin", 1, lo[1]),
             ("ymax", 1, hi[1]), ("zmin", 2, lo[2]), ("zmax", 2, hi[2]))

    def classify(face_type, faces, coords):
        x = coords[faces]  # (n, nn, 3)
        out = np.full(len(faces), "cap", dtype=object)
        for name, axis, value in names:
            on = np.all(np.abs(x[:, :, axis] - value) <= eps, axis=1)
            out[on & (out == "cap")] = name
        return out.astype(str)

    return classify


def perturb_interior_nodes(mesh: UnstructuredMesh, amplitude: float, seed: int = 0) -> UnstructuredMesh:
    """Randomly displace the nodes that are not on the exterior boundary.

    Parameters
    ----------
    mesh : UnstructuredMesh
        Input mesh (not modified).
    amplitude : float
        Maximum displacement in each coordinate direction (absolute length).
    seed : int, optional
        Random seed.

    Returns
    -------
    UnstructuredMesh
        Mesh with displaced interior nodes and identical connectivity.
    """
    ext = exterior_faces(mesh)
    on_boundary = np.zeros(mesh.n_nodes, dtype=bool)
    for f in ext.faces.values():
        on_boundary[f.ravel()] = True
    used = np.zeros(mesh.n_nodes, dtype=bool)
    for c in mesh.cells.values():
        used[c.ravel()] = True
    move = used & ~on_boundary
    rng = np.random.default_rng(seed)
    coords = mesh.coords.copy()
    coords[move] += rng.uniform(-amplitude, amplitude, size=(int(move.sum()), 3))
    return UnstructuredMesh(coords, mesh.cells, mesh.faces, mesh.face_markers, mesh.markers)


def box_mesh(
    kind: str = "hex",
    n: int | tuple[int, int, int] = 4,
    lengths: tuple[float, float, float] = (1.0, 1.0, 1.0),
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    perturb: float = 0.0,
    seed: int = 0,
) -> UnstructuredMesh:
    """Build a conforming mesh of a box.

    Parameters
    ----------
    kind : {"hex", "tet", "prism", "pyramid", "mixed"}
        Cell type(s) to use (see module description).
    n : int or tuple of int
        Number of hexahedral divisions per direction.
    lengths : tuple of float, optional
        Box size.
    origin : tuple of float, optional
        Box corner with the smallest coordinates.
    perturb : float, optional
        Random displacement of interior nodes, as a fraction of the smallest
        grid spacing (keep below about 0.2 to avoid inverted cells).
    seed : int, optional
        Random seed for the perturbation.

    Returns
    -------
    UnstructuredMesh
        Positively oriented cells with outward boundary faces and markers.

    Raises
    ------
    ValueError
        For an unknown ``kind`` or invalid sizes.
    """
    if kind not in _KINDS:
        raise ValueError(f"Unknown mesh kind {kind!r}; choose from {_KINDS}.")
    n = (n, n, n) if np.isscalar(n) else tuple(int(v) for v in n)
    if min(n) < 1:
        raise ValueError(f"Need at least one division per direction, got {n}.")
    lengths = tuple(float(v) for v in lengths)
    origin = tuple(float(v) for v in origin)

    if kind == "mixed":
        coords, cells = _mixed(n, lengths, origin)
    else:
        coords = _grid_nodes(n, lengths, origin)
        hexes = _hex_cells(n)
        if kind == "hex":
            cells = {CellType.HEX: hexes}
        elif kind == "tet":
            cells = {CellType.TET: _split_tets(hexes)}
        elif kind == "prism":
            cells = {CellType.PRISM: _split_prisms(hexes)}
        else:
            coords, pyrs = _split_pyramids(coords, hexes)
            cells = {CellType.PYR: pyrs}

    cells = {ct: _orient(coords, c, ct) for ct, c in cells.items()}
    mesh = UnstructuredMesh(coords, cells)
    lo = np.array(origin)
    hi = lo + np.array(lengths)
    mesh = mark_exterior_faces(mesh, classify_box_faces(lo, hi))
    if perturb > 0.0:
        h = min(L / k for L, k in zip(lengths, n))
        mesh = perturb_interior_nodes(mesh, perturb * h, seed)
    return mesh


def map_mesh(mesh: UnstructuredMesh, mapping) -> UnstructuredMesh:
    """Apply a smooth, orientation-preserving map to the node coordinates.

    Parameters
    ----------
    mesh : UnstructuredMesh
        Source mesh (unchanged).
    mapping : callable
        ``mapping(coords) -> coords`` for arrays of shape ``(n, 3)``.

    Returns
    -------
    UnstructuredMesh
        A mesh with the same cells, faces and markers and mapped coordinates.

    Raises
    ------
    ValueError
        If the map inverts a cell.
    """
    coords = np.asarray(mapping(mesh.coords.copy()), dtype=np.float64)
    out = UnstructuredMesh(coords, mesh.cells, mesh.faces, mesh.face_markers, mesh.markers)
    for ct, conn in out.cells.items():
        if len(conn) and cell_volumes_numpy(coords, conn, ct)[1].min() <= 0.0:
            raise ValueError("The mapping inverts cells.")
    return out


def cluster_toward_wall(mesh: UnstructuredMesh, axis: int = 1, beta: float = 4.0) -> UnstructuredMesh:
    """Cluster nodes toward the lowest coordinate plane, as in a boundary-layer grid.

    The coordinate :math:`y` along ``axis`` (range :math:`[y_0, y_0 + H]`) is
    mapped to :math:`y_0 + H\\,(1 - \\tanh(\\beta(1 - \\eta))/\\tanh\\beta)` with
    :math:`\\eta = (y - y_0)/H`. The first spacing shrinks roughly like
    :math:`2\\beta e^{-2\\beta}` times the uniform one, the cells at
    :math:`y_0 + H` grow by up to :math:`\\beta/\\tanh\\beta`.

    Parameters
    ----------
    mesh : UnstructuredMesh
        Source mesh (unchanged).
    axis : int, optional
        Wall-normal coordinate (0, 1 or 2).
    beta : float, optional
        Clustering strength (> 0).

    Returns
    -------
    UnstructuredMesh
        The clustered mesh.

    Raises
    ------
    ValueError
        If ``beta`` is not positive.
    """
    if beta <= 0.0:
        raise ValueError("beta must be positive")
    y0 = float(mesh.coords[:, axis].min())
    H = float(mesh.coords[:, axis].max()) - y0

    def mapping(x):
        eta = (x[:, axis] - y0) / H
        x[:, axis] = y0 + H * (1.0 - np.tanh(beta * (1.0 - eta)) / np.tanh(beta))
        return x

    return map_mesh(mesh, mapping)


def _lower_wall_map(wall, height):
    """Shift y so that y = 0 follows ``wall(x)`` and y = height stays fixed."""

    def mapping(x):
        yb = wall(x[:, 0])
        x[:, 1] = yb + x[:, 1] * (height - yb) / height
        return x

    return mapping


def ramp_mesh(
    kind: str = "hex",
    n: tuple[int, int] = (60, 30),
    length: float = 2.0,
    height: float = 1.0,
    ramp_start: float = 0.5,
    angle: float = 10.0,
    width: float | None = None,
) -> UnstructuredMesh:
    """A compression ramp (wedge) in a 2-D-like domain.

    The lower wall is flat for :math:`x < x_r` and rises at ``angle`` degrees
    after it; the upper boundary stays at ``height``. ``ramp_start`` is moved
    to the nearest grid line so that the corner is a mesh node.

    Parameters
    ----------
    kind : str, optional
        Cell type(s), as for :func:`box_mesh`.
    n : tuple of int, optional
        Divisions in x and y (one division in z).
    length, height : float, optional
        Domain size.
    ramp_start : float, optional
        x of the ramp corner.
    angle : float, optional
        Ramp angle in degrees.
    width : float, optional
        Thickness in z (default: the x spacing).

    Returns
    -------
    UnstructuredMesh
        The mesh; markers ``xmin`` (inflow), ``xmax`` (outflow), ``ymin``
        (ramp wall), ``ymax`` (top), ``zmin``/``zmax`` (side planes).
    """
    nx, ny = n
    dx = length / nx
    xr = round(ramp_start / dx) * dx
    w = dx if width is None else width
    t = np.tan(np.radians(angle))
    base = box_mesh(kind, (nx, ny, 1), (length, height, w))
    return map_mesh(base, _lower_wall_map(lambda x: np.where(x > xr, (x - xr) * t, 0.0), height))


def bump_mesh(
    kind: str = "hex",
    n: tuple[int, int] = (48, 16),
    length: float = 3.0,
    height: float = 1.0,
    bump_height: float = 0.05,
    width: float | None = None,
) -> UnstructuredMesh:
    """A channel with a smooth bump on the lower wall.

    The channel spans :math:`x \\in [-L/2, L/2]`; the bump is
    :math:`y_b = h \\sin^2(\\pi (x + 1/2))` for :math:`|x| \\le 1/2` (unit chord),
    with continuous slope at both ends.

    Parameters
    ----------
    kind : str, optional
        Cell type(s), as for :func:`box_mesh`.
    n : tuple of int, optional
        Divisions in x and y (one division in z).
    length, height : float, optional
        Channel length and height.
    bump_height : float, optional
        Bump height :math:`h` (relative to the unit chord).
    width : float, optional
        Thickness in z (default: the x spacing).

    Returns
    -------
    UnstructuredMesh
        The mesh; markers ``xmin`` (inflow), ``xmax`` (outflow), ``ymin``
        (lower wall), ``ymax`` (upper wall), ``zmin``/``zmax`` (side planes).
    """
    nx, ny = n
    dx = length / nx
    w = dx if width is None else width
    base = box_mesh(kind, (nx, ny, 1), (length, height, w), origin=(-0.5 * length, 0.0, 0.0))

    def wall(x):
        return np.where(np.abs(x) <= 0.5, bump_height * np.sin(np.pi * (x + 0.5)) ** 2, 0.0)

    return map_mesh(base, _lower_wall_map(wall, height))


def _stretched(n: int, length: float, beta: float) -> np.ndarray:
    """``n + 1`` points on ``[0, length]`` clustered toward 0 (tanh map; uniform for ``beta = 0``)."""
    eta = np.linspace(0.0, 1.0, n + 1)
    if beta <= 0.0:
        return length * eta
    return length * (1.0 - np.tanh(beta * (1.0 - eta)) / np.tanh(beta))


def geometric_spacing(n: int, length: float, first: float) -> np.ndarray:
    """``n + 1`` points on ``[0, length]`` with first spacing ``first`` and a constant growth ratio.

    Parameters
    ----------
    n : int
        Number of intervals.
    length : float
        Total length.
    first : float
        First interval (``0 < first < length / n`` for clustering toward 0).

    Returns
    -------
    numpy.ndarray
        Increasing points from 0 to ``length``.

    Raises
    ------
    ValueError
        If ``first`` is not in ``(0, length / n]``.
    """
    if not 0.0 < first <= length / n:
        raise ValueError("first spacing must be in (0, length / n]")
    if np.isclose(first * n, length):
        return np.linspace(0.0, length, n + 1)
    lo, hi = 1.0 + 1e-12, 2.0
    while first * (hi**n - 1.0) / (hi - 1.0) < length:
        hi *= 2.0
    for _ in range(200):
        r = 0.5 * (lo + hi)
        if first * (r**n - 1.0) / (r - 1.0) < length:
            lo = r
        else:
            hi = r
    r = 0.5 * (lo + hi)
    y = np.concatenate([[0.0], np.cumsum(first * r ** np.arange(n))])
    return y * (length / y[-1])


def flat_plate_mesh(
    kind: str = "hex",
    n: tuple[int, int, int] = (16, 32, 32),
    length: float = 1.0,
    upstream: float = 0.5,
    height: float = 0.5,
    beta_x: float = 1.5,
    beta_y: float = 3.0,
    width: float | None = None,
    first_spacing: float | None = None,
) -> UnstructuredMesh:
    """A boundary-layer grid over a flat plate, one cell thick in z.

    The domain is :math:`[-x_u, L] \\times [0, H] \\times [0, w]`; the plate
    occupies :math:`0 \\le x \\le L` of the lower boundary, with a symmetry
    plane upstream. Nodes cluster toward the plate (``beta_y``) and, on both
    sides, toward the leading edge (``beta_x``) with the tanh map of
    :func:`cluster_toward_wall`.

    Parameters
    ----------
    kind : str, optional
        Cell type(s) for :func:`box_mesh` (not ``"mixed"``).
    n : tuple of int, optional
        Divisions upstream of the plate, along the plate, and across.
    length, upstream, height : float, optional
        Plate length :math:`L`, upstream extent :math:`x_u` and height :math:`H`.
    beta_x, beta_y : float, optional
        Clustering strengths (0 for uniform spacing).
    width : float, optional
        Thickness in z (default: the largest x spacing).
    first_spacing : float, optional
        Wall-normal spacing at the plate; the y distribution is then geometric
        (:func:`geometric_spacing`) instead of the tanh map with ``beta_y``.

    Returns
    -------
    UnstructuredMesh
        Markers ``inflow`` (BCFarfield), ``outflow`` (BCFarfield), ``top``
        (BCFarfield), ``symmetry`` (BCSymmetryPlane, lower boundary upstream),
        ``plate`` (BCWallViscous) and ``side`` (BCSymmetryPlane, both z planes).

    Raises
    ------
    ValueError
        For ``kind="mixed"`` or invalid sizes.
    """
    if kind == "mixed":
        raise ValueError("flat_plate_mesh needs planar boundaries: use a single cell type")
    n_up, n_plate, n_y = (int(v) for v in n)
    if min(n_up, n_plate, n_y) < 1 or min(length, upstream, height) <= 0.0:
        raise ValueError("invalid flat-plate sizes")
    xs = np.concatenate([-_stretched(n_up, upstream, beta_x)[::-1], _stretched(n_plate, length, beta_x)[1:]])
    ys = _stretched(n_y, height, beta_y) if first_spacing is None else geometric_spacing(n_y, height, first_spacing)
    w = float(np.max(np.diff(xs))) if width is None else float(width)
    nx = n_up + n_plate
    base = box_mesh(kind, (nx, n_y, 1), (1.0, 1.0, w))
    u_x, u_y = np.linspace(0.0, 1.0, nx + 1), np.linspace(0.0, 1.0, n_y + 1)

    def mapping(x):
        x[:, 0] = np.interp(x[:, 0], u_x, xs)
        x[:, 1] = np.interp(x[:, 1], u_y, ys)
        return x

    mesh = map_mesh(base, mapping)
    tol = 1e-9 * max(length + upstream, height)
    x0, x1 = -upstream, length

    def classify(face_type, faces, coords):
        x = coords[faces]
        out = np.full(len(faces), "side", dtype=object)
        on = {
            "inflow": np.all(np.abs(x[:, :, 0] - x0) <= tol, axis=1),
            "outflow": np.all(np.abs(x[:, :, 0] - x1) <= tol, axis=1),
            "top": np.all(np.abs(x[:, :, 1] - height) <= tol, axis=1),
        }
        low = np.all(np.abs(x[:, :, 1]) <= tol, axis=1)
        on["plate"] = low & np.all(x[:, :, 0] >= -tol, axis=1)
        on["symmetry"] = low & ~on["plate"]
        for name, mask in on.items():
            out[mask] = name
        return out.astype(str)

    mesh = mark_exterior_faces(mesh, classify)
    bc = {"inflow": "BCFarfield", "outflow": "BCFarfield", "top": "BCFarfield", "symmetry": "BCSymmetryPlane",
          "plate": "BCWallViscous", "side": "BCSymmetryPlane"}
    return UnstructuredMesh(mesh.coords, mesh.cells, mesh.faces, mesh.face_markers,
                            [Marker(m.name, bc[m.name]) for m in mesh.markers])
