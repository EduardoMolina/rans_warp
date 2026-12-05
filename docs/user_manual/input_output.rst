Input and output files
======================

.. admonition:: Status

   Planned for milestone M1 (CGNS reader, PyVista writer).

CGNS grids
----------

Grids are read from CGNS files :cite:p:`cgns`. Supported content:

* Unstructured zones (several zones are merged into one mesh).
* Element sections of type ``TETRA_4``, ``PYRA_5``, ``PENTA_6``, ``HEXA_8``,
  boundary faces ``TRI_3`` and ``QUAD_4``, and ``MIXED`` sections (with or
  without ``ElementStartOffset``).
* Boundary conditions from ``ZoneBC`` (point lists or ranges, vertex or face
  location) and boundary families (``FamilyName`` / ``Family_t``). Boundary
  conditions in the case file refer to these family or BC names.

File storage format:

* **HDF5** CGNS files are read directly with h5py.
* **ADF** CGNS files (older format) are detected automatically and converted
  to a temporary HDF5 file with the CGNS ``adf2hdf`` tool, which must be on
  the ``PATH``. If it is missing, the reader stops with installation
  instructions.

Solution output
---------------

Results are written with PyVista in VTK formats readable by ParaView and
PyVista:

* volume solution: ``.vtu`` with the native cell types (tetra, pyramid,
  wedge, hexahedron) and nodal fields (density, velocity, pressure, Mach
  number, :math:`\tilde\nu`, eddy viscosity, ...);
* wall surfaces: ``.vtp`` with surface fields (:math:`C_p`, skin friction);
* time series: ``.pvd`` collections for URANS runs.

Restart files are written in HDF5.
