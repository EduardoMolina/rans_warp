Input and output files
======================

.. admonition:: Status

   Mesh input (CGNS, SU2, UGRID, VTK), mesh conversion and PyVista output of meshes
   and nodal fields are implemented (M1). Solutions are written as VTK files and
   restart files as HDF5 (:mod:`rans_warp.io.restart`; see
   :doc:`running`, "Restarting a run").

Reading a mesh
--------------

.. code-block:: python

   from rans_warp.io import read_mesh, inspect_mesh

   mesh = read_mesh("crm_wb.cgns")        # or "grid.su2", "grid.lb8.ugrid", "grid.vtu"
   print(mesh.summary())
   print(inspect_mesh(mesh).text())       # orientation and boundary checks

:func:`~rans_warp.io.mesh_io.read_mesh` chooses the reader from the
extension (``.su2`` for SU2, ``.ugrid`` for UGRID, ``.meshb`` for GMF, ``.vtu``/``.vtk`` for VTK) and
otherwise reads CGNS. By default it then:

* reverses the node order of cells with negative volume (generators that use
  the opposite orientation convention), and
* makes every boundary face point out of the domain.

Pass ``fix=False`` to keep the file's data unchanged.

The result is an :class:`~rans_warp.mesh.mesh.UnstructuredMesh`: node
coordinates, one connectivity array per cell type, and boundary faces
(triangles and quadrilaterals) grouped into named **markers**. Boundary
conditions are later assigned to marker names.

Command line
------------

.. code-block:: bash

   rans-warp mesh-info grid.cgns                    # sizes, markers, checks
   rans-warp convert grid.su2 grid.cgns             # SU2 -> CGNS
   rans-warp convert grid.cgns grid.vtu --boundary surface.vtp
   rans-warp convert airfoil_2d.su2 airfoil.su2 --width 0.05   # 2-D SU2 -> one layer of cells
   rans-warp devices                                # list Warp devices

``mesh-info`` reports the number of nodes and cells per type, the markers
with their face counts and BC types, the total and smallest cell volumes,
how many cells needed reorientation or are invalid (non-positive Jacobian),
and whether the boundary faces cover the exterior of the volume mesh exactly
(no missing, extra, inward or duplicate faces).

CGNS grids
----------

Supported content :cite:p:`cgns`:

* one 3-D ``CGNSBase_t`` (the first base with cell dimension 3, or the one
  named with ``base=...``), with one or more **unstructured** zones; several
  zones are merged and their coincident interface nodes fused;
* Cartesian coordinates ``CoordinateX/Y/Z`` in single or double precision;
* element sections ``TETRA_4``, ``PYRA_5``, ``PENTA_6``, ``HEXA_8``, ``TRI_3``,
  ``QUAD_4`` and ``MIXED`` (with ``ElementStartOffset`` as written by CGNS 4,
  or without it as written by CGNS 3). ``NODE`` and ``BAR_2`` elements are
  ignored with a warning. High-order elements and polyhedral sections
  (``NGON_n``, ``NFACE_n``) are rejected with an error;
* boundary conditions in ``ZoneBC``: ``BC_t`` nodes with ``PointList`` or
  ``PointRange`` (or the older ``ElementList``/``ElementRange``) at grid
  location ``FaceCenter`` (face element numbers) or ``Vertex`` (node numbers;
  a face belongs to the BC when all its nodes do). If the file has no face
  elements, vertex BCs are applied to the exterior faces of the volume mesh;
* families: a BC's ``FamilyName`` gives the marker name, and the BC type is
  taken from the BC itself or from the family's ``FamilyBC``.

Marker naming: faces referenced by a BC go to the marker named after the
BC's family, or after the BC node when it has no family. Face elements that
no BC references get a marker named after their element section.

File storage: **HDF5** files are read directly with h5py. **ADF** files are
recognized by their header and converted to a temporary HDF5 file with the
CGNS ``adf2hdf`` tool (or ``cgnsconvert -h``). If neither is on the ``PATH``,
install the CGNS tools (``conda install -c conda-forge cgns``) or point the
environment variable ``RANS_WARP_ADF2HDF`` to the converter.

Meshes can also be written as CGNS/HDF5
(:func:`~rans_warp.io.cgns.hdf5_writer.write_cgns_hdf5`): one zone, one
section per cell type (or one ``MIXED`` section), one face section per
marker, and one family and BC per marker.

SU2 meshes
----------

The SU2 native ASCII format (``.su2``) is read and written:

* ``NDIME= 3`` only; elements in ``NELEM`` with VTK type ids (tetrahedron 10,
  hexahedron 12, prism 13, pyramid 14); points in ``NPOIN``; markers in
  ``NMARK``/``MARKER_TAG``/``MARKER_ELEMS`` with triangles (5) and
  quadrilaterals (9);
* optional element and point indices at the end of each line, ``%`` comments,
  sections in any order;
* multi-zone files (``NZONE``/``IZONE``) are merged like CGNS zones.

SU2 markers carry no boundary-condition type; it is given in the case file.
2-D files are extruded to one layer of prisms and hexahedra (``--width``, or ``read_mesh(file, width=...)``). Their
plane becomes the x-z plane with lift along z, and both side planes get the marker ``SIDE``, which should be a
``slip_wall``.
SU2 uses the VTK node ordering, which equals the CGNS ordering for these
cells, so no reordering is needed.

UGRID meshes
------------

AFLR3/UGRID volume meshes (``.ugrid``) are read and written. The part of the
name before the extension gives the storage: ``grid.ugrid`` is ASCII,
``grid.b8.ugrid`` big-endian C binary with 64-bit reals, ``grid.lb8.ugrid`` the
little-endian form; ``b4``/``lb4`` (32-bit reals), ``b8l``/``lb8l`` (64-bit
integers) and the Fortran forms ``r8``, ``lr8``, ``r4``, ``lr4`` (up to 2 GiB) are
supported too. A binary file whose size does not fit its name is rejected.

Marker names come from the FUN3D ``.mapbc`` file next to the grid
(``grid.mapbc`` or ``grid.lb8.mapbc``)::

   3
   1  6662  symmetry
   2  5000  farfield
   3  4000  wing

Surfaces with the same family name and number form one marker. The numbers 3000
(tangency), 4000 (no-slip), 5000 and 5050 (far field) and 6661-6663 (symmetry)
set the marker's boundary-condition type; markers with other numbers must be
listed in the case file. Without a ``.mapbc`` file the markers are named after
the surface IDs, and ``[boundaries]`` uses these numbers as keys (``3 =
"no_slip_adiabatic"``).

GMF meshes (refine, Tucanos)
----------------------------

Binary ``.meshb`` files are read and written: vertices, all four cell types, triangles and quadrilaterals with a surface number. The names
of the surfaces are kept in a ``.mapbc`` file next to the mesh, as for UGRID. ``rans-warp convert grid.cgns grid.meshb`` makes the input of
refine. Values at the vertices (``.solb``) are read and written by :mod:`rans_warp.io.meshb`.

VTK meshes
----------

``.vtu``/``.vtk`` unstructured grids can be read as volume meshes (without
boundary markers), e.g. to inspect meshes produced by other tools.

Output with PyVista
-------------------

.. code-block:: python

   from rans_warp.io.pyvista_io import write_volume, write_boundary, PvdWriter

   write_volume("sol.vtu", mesh, point_data={"density": rho, "velocity": vel})
   write_boundary("wall.vtp", mesh, point_data={"cp": cp}, markers=["wing", "fuselage"])

* Volume files (``.vtu``) use the native VTK cell types and contain a
  ``cell_type`` cell array. Cell data must be given in cell-type order
  (tetrahedra, pyramids, prisms, hexahedra).
* Boundary files (``.vtp``) contain only the nodes of the selected markers,
  with the ``node_id`` point array (index in the volume mesh), the ``marker``
  cell array and the marker names in the field data.
* :class:`~rans_warp.io.pyvista_io.PvdWriter` writes ``.pvd`` collections of
  time-stamped files for unsteady runs.

The objects can also be used directly in Python
(:func:`~rans_warp.io.pyvista_io.to_pyvista`,
:func:`~rans_warp.io.pyvista_io.boundary_to_pyvista`) for plotting with
PyVista.

Performance
-----------

Mesh preprocessing runs on the host with NumPy, and geometry and sparsity
pattern construction run on the Warp device. On an Apple M4 CPU, a mesh
with 1.3 million tetrahedra (227 thousand nodes) takes about 1 s each to
read from CGNS, find its exterior faces, and build its sparsity pattern.
