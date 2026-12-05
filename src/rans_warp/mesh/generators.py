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
"""

from __future__ import annotations

from itertools import permutations

import numpy as np

from rans_warp.mesh.elements import CELL_INFO, CellType
from rans_warp.mesh.geometry import cell_volumes_numpy
from rans_warp.mesh.mesh import UnstructuredMesh
from rans_warp.mesh.topology import exterior_faces, mark_exterior_faces

__all__ = ["box_mesh", "classify_box_faces", "perturb_interior_nodes"]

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
