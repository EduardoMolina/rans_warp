# rans_warp — Plan & Roadmap for a Node-Centered SUPG RANS/URANS Solver on NVIDIA Warp

## Context

Goal: a new compressible RANS/URANS CFD code in Python on NVIDIA Warp (`warp.fem` + raw `wp.kernel`s), single-node multi-GPU, reading CGNS (HDF5 natively, ADF via conversion) and SU2 (native ASCII `.su2`) meshes, writing PyVista output, able to run **DPW-8** (CRM wing-body, Re sweep + shock buffet URANS) and **HLPW-6** (CRM-HL high lift).
Numerics (FUN3D-SFE–like): NCFE P1 continuous Galerkin + SUPG + shock capturing on mixed meshes (tet/pyr/prism/hex), SA-neg + RC + QCR2000 + compressibility correction, PTC Newton–Krylov (GMRES; block ILU / line-implicit preconditioners), BDF2 for unsteady.
Ground rules from the user: examine warp/warp.fem before every feature; ask when in doubt; every implementation gets tests; HTML docs (user manual, theory manual, full API reference) from day one. Always use the `pyvista` conda env.

This session delivers **this plan only**. No code until the user approves and asks to start M0.

### Environment facts (verified)
- Workspace `/Users/eduardomolina/Documents/Codes/rans_warp` is empty (not a git repo).
- Conda env `pyvista`: Python 3.14.7, warp 1.19.0, pyvista 0.49, vtk 9.7, h5py 3.16, numpy 2.5, scipy 1.18, pytest 9.1. **Missing:** sphinx (+theme), pyCGNS, pymetis.
- Dev machine is Apple M4 → warp is **CPU-only**, a single `"cpu"` device (no `cpu:1`), and stream APIs raise on CPU. GPU / multi-GPU runs happen on the user's **AWS GPU machine**.

### Key findings from the warp 1.19 survey (they drive the design)
Real sources are in `warp/_src/...`; the public modules re-export them.
- **Element support.** warp.fem geometries are single-element-type only: `Tetmesh`, `Hexmesh`, `Grid3D`, `Nanogrid`. The `Element` enum is closed (`_src/fem/geometry/element.py:15`), with no prism, pyramid or mixed type. → **User decision: the RANS element loops are raw warp kernels on our own mixed mesh.** warp.fem is used for verification/cross-checks on pure tet/hex meshes and for utilities.
- **Cost of `fem.integrate` bilinear forms.** The integrand is evaluated once per (test dof, trial dof) pair (`_src/fem/integrate.py` ~968–1225). For 6×6 blocks that means recomputing flux Jacobians and τ ≥36× per point, and there is no per-element element-matrix API. This confirms raw kernels for the Jacobian.
- **Sparse matrices** (`_src/sparse.py`):
  - `BsrMatrix` supports 6×6 float64 blocks.
  - `bsr_set_from_triplets(..., build_mapping=True)` builds a `BsrTripletMap`; `bsr_set_from_mapped_values` (l.1716) then refills values without symbolic work. This is the pattern-reuse path for Newton.
  - Also: `bsr_mv` (l.5051), `bsr_get_diag` (l.3166).
- **Krylov** (`_src/optim/linear.py`):
  - `gmres` (l.2494, restarted, right-preconditioned) and `LinearOperator` with a custom matvec (l.33). Matrix-free J·v is possible.
  - `preconditioner(A, "block_jacobi_direct")` (l.360) gives a QR inverse of non-symmetric 6×6 blocks.
  - **No ILU, Gauss–Seidel, AMG or line solvers** → we write them.
  - All solver vectors live on one device → **not usable for distributed multi-GPU**; we need our own distributed FGMRES.
- **Multi-GPU example** (`examples/fem/example_diffusion_mgpu.py`): `LinearGeometryPartition` + per-device partial assembly + gather/scatter matvec on one main GPU, with the GPUs effectively serialized. It is a reference for `wp.copy` P2P, `ScopedDevice`, `ScopedStream`, `wait_stream`, `ScopedMempool`, but not a scalable design.
- **Autodiff.** Reverse mode only; no JVP/forward mode; bilinear forms are not differentiable. → Jacobians are **hand-linearized** and verified against finite differences; FD J·v serves as a JFNK option.
- **Dense small blocks.** `wp.inverse` handles only ≤4×4. Use `warp.fem.linalg.inverse_qr` (`_src/fem/linalg.py:308`) for 6×6, or hand-written block LU. There is no `tile_lu`.
- **Useful warp.fem pieces to reuse:**
  - `Tetmesh` / `Hexmesh(..., positions=vec3d)` for float64 cross-checks.
  - `fem.BoundarySides`, `fem.Subdomain`.
  - `fem.integrate(..., assembly="nodal")` for lumped mass.
  - `example_kelvin_helmholtz.py:71–122`: Euler flux / wavespeed `wp.func`s, a reference for our flux functions.
  - `fem.normalize_dirichlet_projector` / `project_linear_system`, but these rebuild the matrix pattern each call → write a cheap row-masking kernel for Newton.
- **Wall distance.** Use warp's `wp.Mesh` BVH + `wp.mesh_query_point*` on the triangulated wall surface. Survey it in M6.

---

## Architecture (src layout, package `rans_warp`)

```
rans_warp/
  pyproject.toml            # deps: warp-lang>=1.19, numpy, h5py, pyvista, scipy; [docs] sphinx extras; [partition] pymetis (optional)
  src/rans_warp/
    config/      case.py           # TOML case file (stdlib tomllib) -> frozen dataclasses; validation
    io/
      cgns/      hdf5_reader.py    # Base/Zone(Unstructured)/GridCoordinates/Elements_t (TETRA_4=10, PYRA_5=12, PENTA_6=14, HEXA_8=17,
                                   #   TRI_3=5, QUAD_4=7, MIXED=20 with and without ElementStartOffset), ZoneBC/BC_t (PointList/PointRange,
                                   #   GridLocation Vertex|FaceCenter), FamilyName/Family_t, multi-zone merge
                 adf.py            # detect ADF magic bytes -> run `adf2hdf` (or `cgnsconvert`) to a temp file; clear error if missing
                 element_codes.py
      su2.py                       # SU2 native ASCII mesh reader/writer (NDIME/NELEM/NPOIN/NMARK, VTK type ids, multi-zone NZONE/IZONE)
      mesh_io.py                   # read_mesh(): format dispatch by extension / file signature (CGNS-HDF5, CGNS-ADF, SU2)
      pyvista_writer.py            # VTK_TETRA/PYRAMID/WEDGE/HEXAHEDRON volume .vtu, wall surface .vtp, .pvd time series (CGNS order == VTK order, verified)
      restart.py                   # HDF5 restart (solution, iteration, time levels n, n-1 for BDF2)
    mesh/
      reference_elements.py        # P1 shape functions & gradients + quadrature per type (tet 4-pt, pyramid Duffy/collapsed-hex rule
                                   #   with rational P1 basis, prism 6-pt, hex 2x2x2) as wp.func; padded per-type tables
      mesh.py        UnstructuredMesh  # host+device arrays: coords (vec3d), per-type cell connectivity, boundary faces (tri/quad) + tag ids
      geometry.py                  # element Jacobians, volumes (orientation check/fix), dual (lumped) volumes, face normals, h-metrics
      connectivity.py              # node->node CSR (element-based P1 stencil) -> BSR sparsity + per-element-slot map into BSR blocks
      boundary.py                  # BC families -> boundary node/face sets; wall surface extraction
      wall_distance.py             # wp.Mesh BVH query
      partition.py                 # RCB (numpy, no dep) / pymetis optional; owned nodes, halo nodes, ghost elements, send/recv lists
      lines.py                     # line construction for line-implicit preconditioner (strong-coupling chains from walls)
      generators.py                # small analytic meshes for tests: box (hex/tet/prism/pyramid/mixed), bump, wedge, flat plate
      warp_fem_bridge.py           # pure tet/hex UnstructuredMesh -> fem.Tetmesh/Hexmesh for cross-verification
    physics/
      gas.py           # ideal gas, Sutherland, nondimensionalization (rho_inf, a_inf, grid-unit Re), freestream state
      inviscid.py      # flux F_j(U), Jacobians A_j(U), eigen-system for |A·k| (wp.func)
      viscous.py       # stress, heat flux, QCR2000 nonlinear stress, viscous flux Jacobians
      sa_neg.py        # SA-neg (Allmaras-Johnson-Spalart 2012): production/destruction/diffusion for neg branch,
                       #   RC (Shur et al. 2000 SARC), compressibility correction (Spalart 2000), fv1/ft2 options
    discretization/
      residual.py      # element-loop kernels per element type: Galerkin + SUPG + shock capturing + viscous; scatter to nodes (atomic)
      supg.py          # tau matrix (inverse of sum |A·grad phi| + viscous + time terms), per element
      shock_capture.py # residual-based discontinuity-capturing viscosity (frozen in Jacobian, optional linearization)
      bcs.py           # weak farfield (characteristic/Roe flux vs freestream), slip wall/symmetry (weak), no-slip adiabatic &
                       #   isothermal (strong rows), nu_tilde=0 at wall
      jacobian.py      # hand-linearized element Jacobians (frozen tau/nu_sc) -> mapped BSR values
      mass.py          # lumped/consistent mass, local pseudo-time step
    linalg/
      bsr_tools.py     # mapped assembly, Dirichlet row masking, diagonal extraction
      krylov.py        # single-device: wrap warp.optim.linear.gmres; distributed: own FGMRES (CGS2 Arnoldi, host Hessenberg)
      precond/ block_jacobi.py (warp's block_jacobi_direct) | block_ilu0.py (level-scheduled, + fine-grained Chow–Patel option)
               line_implicit.py (block-Thomas per line, block-Jacobi off-line)
      distributed.py   # DistributedVector/Operator: per-device arrays, halo exchange (wp.copy P2P with streams on CUDA; plain
                       #   copies on CPU), global dot/norm reduction
    solver/
      ptc.py           # pseudo-transient continuation: local tau, SER CFL growth/backtracking, nonlinear line search
      newton.py        # Newton-Krylov step (assembled J or JFNK with assembled preconditioner)
      bdf2.py          # BDF2 outer loop (BDF1 startup), PTC sub-iterations, dual-time convergence control
      driver.py        # orchestration, monitors, checkpointing
    post/ forces.py (CL, CD, CM, Cp, Cf by family), sections.py (pyvista slices for DPW sectional Cp), monitors.py
    cli.py             # `rans-warp run case.toml`, `rans-warp mesh-info grid.cgns`
  tests/   mirrors the src tree; conftest with markers: gpu, multigpu, slow, validation
  docs/    Sphinx: user_manual/, theory_manual/, developer_guide/ (architecture, warp-usage notes, testing), api/ (autodoc), verification/
  cases/   example TOML cases (wedge, bump, flat plate, NACA0012, ONERA M6, CRM DPW-8, CRM-HL HLPW-6)
```

**Cross-cutting design rules**
- float64 everywhere for state and residual; allow float32 storage for preconditioner factors to save memory on big grids.
- Unknowns are **conservative variables** U = (ρ, ρu, ρv, ρw, ρE, ρν̃) as `wp.types.vector(6, float64)`; Jacobian blocks are `mat66d`.
- **Partition-aware from M1.** Every kernel operates on a `Partition` (owned + halo nodes, local element list); serial = 1 partition. Multi-GPU (M7) is then a driver change, not a rewrite.
- Element loops: one kernel per element type (tet/pyr/prism/hex). Each computes its element residual (and Jacobian) and scatters to nodes. Atomic adds for the residual; precomputed element-slot → BSR-block map for the Jacobian, so no symbolic work after setup.
- On a single device, use warp's `gmres` + `LinearOperator`. Distributed FGMRES is our own code, verified against warp's single-device solver.
- **"Warp first" practice.** Each feature starts with a short survey of the relevant warp/warp.fem APIs, recorded in `docs/developer_guide/warp_usage.rst`. We reuse what exists and note why when we don't.
- Every module comes with tests and NumPy-style docstrings (autodoc). `sphinx-build -W` (warnings = errors) keeps the API docs complete.

---

## Roadmap (milestones; each ends with tests green + docs updated)

| # | Milestone | Main content | Key tests |
|---|---|---|---|
| M0 | Foundation | git init, pyproject, src layout, pytest config + markers, Sphinx skeleton (pydata or furo theme, autodoc, napoleon, mathjax, viewcode, sphinxcontrib-bibtex), `make docs`/`make test` scripts, warp-usage page | package imports; docs build with `-W` |
| M1 | Mesh & I/O | CGNS/HDF5 reader (all section kinds incl. MIXED, BCs, families, multi-zone), ADF detection + `adf2hdf`, **SU2 ASCII reader/writer (added on user request)**, minimal CGNS/HDF5 writer (fixtures, SU2→CGNS conversion), `mesh-info`/`convert` CLI, `UnstructuredMesh`, reference elements + quadrature, geometry (volumes, orientation), connectivity/BSR pattern, boundary tagging, PyVista writer, mesh generators, small CGNS fixtures written by a test helper | shape-function partition of unity & gradient exactness; quadrature exactness per type; volumes sum = analytic; CGNS and SU2 round-trips of a mixed mesh; same mesh read from CGNS and SU2 is identical; VTK cell volumes > 0 after reorder; BC face counts |
| M2 | Scalar SUPG prototype | Linear advection–diffusion SUPG with raw kernels on mixed meshes; mapped BSR assembly; GMRES + block Jacobi; **cross-check against an identical warp.fem integrand on pure Tetmesh/Hexmesh** | matrix equality vs warp.fem (tet & hex); MMS O(h²) on tet/prism/pyr/hex/mixed |
| M3 | Euler SUPG + PTC Newton | Inviscid flux/Jacobian, τ matrix, weak farfield/slip/symmetry BCs, shock capturing, hand Jacobian (frozen τ/ν_sc), PTC with SER CFL + line search, JFNK option | Jacobian vs FD (per element & global); freestream preservation; MMS O(h²); supersonic wedge oblique shock vs analytic; subsonic bump entropy convergence; ONERA M6 inviscid |
| M4 | Preconditioners | Block ILU(0) (level scheduling; Chow–Patel iterative variant for GPU), line construction + line-implicit block-Thomas | ILU exact on block-tridiagonal; line solve exact on 1-D chains; GMRES iteration counts vs block Jacobi |
| M5 | Laminar Navier–Stokes | Viscous fluxes + Jacobians, Sutherland, strong no-slip (adiabatic/isothermal) via row masking | viscous MMS O(h²); Blasius flat plate Cf; Couette exact |
| M6 | SA-neg RANS | Wall distance (wp.Mesh BVH), SA-neg terms + Jacobian, then QCR2000, RC, CC as switchable options | SA MMS (Oliver/Eça manufactured solutions); NASA TMR 2D flat plate (extruded), bump-in-channel, NACA0012 vs CFL3D/FUN3D reference Cf/CL/CD; negative-ν̃ branch unit tests |
| M7 | Multi-GPU & performance | Partitioner (RCB default, pymetis optional), halo exchange, distributed residual/Jacobian/FGMRES, local (additive-Schwarz) preconditioners; multi-block ILUB for the GPU; faster Jacobian assembly (no per-node-pair recomputation in the element Jacobian kernels); DPW-8 W1 converged on Levels 1-3 (moved from M6) | **CPU simulated ranks on Mac**: partitioned residual/J·v/GMRES ≡ serial to round-off; multi-block ILUB ≡ single block with one block; assembled Jacobian unchanged to round-off, with timings; `multigpu` marker tests + strong/weak scaling on AWS |
| M8 | URANS BDF2 (rescoped 2026-12-23, see below) | BDF2 with PTC sub-iterations, BDF1 start, physical-time restart | temporal order O(Δt²) via time-MMS; convected vortex; oscillating-airfoil / cylinder shedding Strouhal |
| M9 | Post & robustness | Forces/moments by family, Cp/Cf, sectional cuts, restart (steady restart done early, M6v9), convergence monitors, memory budget report | force integration on analytic surfaces; restart bitwise continuation |
| M10 | Applications | DPW-8 CRM WB (Re sweep, buffet URANS) and HLPW-6 CRM-HL: grid ingestion, memory sizing, AWS run scripts, comparison with workshop data | ingest + 1-iteration smoke tests on coarse grids; full runs on AWS |

### Adjoint, shape design and aeroelasticity (plan of 2026-12-23)

User decision: production URANS is postponed in favor of the discrete adjoint and the linearized frequency domain (LFD). One exact linearization of the residual serves both:

- adjoint: `J^T lambda = (dC/dU)^T`, gradient `dC/dD = (partial C/partial D) - lambda^T (partial R/partial D)`;
- LFD: `(J + i omega M) U_hat = F_hat`, with `M` the consistent SUPG mass matrix and `F_hat` from the mesh motion.

Order of work: M7 leftovers in "Baseline", then M11 to M13; M14 and M15 are independent of each other after that; M16 needs M15.

| # | Milestone | Main content | Exit gate |
|---|---|---|---|
| Baseline | Close the steady solver | W1 L1 and L2 from the free stream with `jfnk_norm = "scaled"`; NACA 0012 validation (first design case) and bump-in-channel (from M6) | converged runs; TMR reference values |
| M11 | Exact linearization | `J^T w` by reverse mode with all coefficients differentiated (**done**); exact *assembled* Jacobian on the existing sparsity (**done**, `exact_jacobian`; needs `viscous_strong_residual = false` and RC off, as in the W1 and turbulent ONERA M6 cases; not yet an option of the steady solver, where it could replace JFNK); force derivatives; transposed solves: transposed ILU, reverse halo exchange (halo contributions added to the owner), transposed Schwarz | derivative tests of every kernel; `w.Jv = v.J^T w` to round-off, serial and partitioned; **linear solves of `J x = b` and `J^T x = b` without the time term (infinite CFL) to 1e-8 on ONERA M6 and W1**. If the last one fails: ILU(k) or Krylov recycling before M12 |
| M12 | Steady adjoint | Euler, then RANS-SA adjoint for lift, drag and moment. The wall forces are the discrete reaction (unreplaced wall rows of the residual), so their derivative includes those rows | adjoint sensitivities (angle of attack, Mach) against finite differences of converged runs; second-order Taylor remainder |
| M13 | Mesh derivatives and motion | `(dR/dx)^T lambda` and `(dR/dx) x_hat` for all terms, including the wall distance, the open-boundary face gradients and cell widths now precomputed on the host; RBF or elastic mesh motion and its transpose | finite differences in the node positions; motion keeps positive volumes |
| M14 | Shape design | FFD; thickness and volume constraints; IPOPT/SNOPT driver. (a) airfoils: NACA 0012, RAE 2822; (b) ONERA M6 | total gradients against finite differences; lift-constrained drag minimization |
| M15 | LFD | Consistent SUPG mass matrix, ALE fluxes and mesh-velocity terms; complex GMRES with the real preconditioner applied to the real and imaginary parts (the real 2x2 block form often needs more iterations). **Minimal M8 as its reference**: BDF2 with rigid mesh motion, verification only | uniform flow preserved on a moving mesh (GCL); omega to 0 gives the steady dCL/dalpha; pitch/plunge loads and phase against small-amplitude BDF2 |
| M16 | Aeroelasticity | Structural modes mapped to the wall with conserved virtual work; generalized aerodynamic force matrices over frequency; external p-k flutter solution | AGARD 445.6; Benchmark Supercritical Wing, starting with the attached Mach 0.74, 0 deg case (LFD is not reliable with large separation, as at Mach 0.85, 5 deg) |

Postponed: production URANS (rest of M8) and with it the buffet cases of M10.

**Rule for new residual kernels.** Warp's reverse mode is silently wrong for some ways of writing a kernel (`docs/developer_guide/warp_usage.rst`). Every new residual term needs a case in `tests/discretization/test_linearization.py`.

**Memory / risk notes for the user**
- **Jacobian memory.** A 6×6 float64 block is 288 B. P1 element stencils give ~15 blocks/row for tets and ~27 for hexes, i.e. ~4–8 KB/node for J plus a similar amount for ILU. 8×80 GB GPUs can then hold roughly 40–80 M nodes. Mitigations: float32 preconditioner storage, or JFNK with a lower-order preconditioner.
- **Pyramid P1 basis.** It is rational, so a dedicated quadrature is needed; it is tested in M1.
- **Line-implicit and ILU on GPU.** Both are inherently sequential. Level scheduling or iterative ILU are the GPU-friendly substitutes; quality vs CPU ILU is to be measured in M4.
- **warp internal APIs.** We use public APIs only; pin `warp-lang>=1.19,<2`.

## Packages to install in the `pyvista` env (will confirm before installing, at M0)
- `sphinx`, a theme (`pydata-sphinx-theme` or `furo`), `sphinxcontrib-bibtex`, `myst-parser` (optional).
- Later: `pymetis` (optional, M7).
- The CGNS tools (`adf2hdf`) are only needed if ADF grids are used, via `conda install -c conda-forge cgns`.

## Verification of the plan's execution (per milestone)
- `conda activate pyvista && pytest -m "not gpu and not multigpu and not slow"` on the Mac (CPU).
- `pytest -m "gpu or multigpu"` on the AWS machine.
- `sphinx-build -W -b html docs docs/_build/html`: the docs build with no warnings, and the API pages cover every public class/function.
- Order-of-accuracy scripts (MMS) produce a convergence table + plot, embedded in `docs/verification/`.

## Change log
- 2026-12-05: M0 done. SU2 native mesh format added to M1 scope (user request).
- 2026-12-05: M1 done (mesh, CGNS/SU2/VTK I/O, geometry, sparsity, CLI). Element-to-block map via binary search instead of warp's BsrTripletMap (memory).
- 2026-12-05: M2 done (scalar SUPG on mixed meshes, Dirichlet row replacement, GMRES wrapper, MMS tools, `scripts/verify_scalar_supg.py`). Matrix equals warp.fem's on tet/hex to 1e-13; MMS order 2 on all cell types in the advective and diffusive regimes. Warp's GMRES is slow on CPU (tile kernels, ~30-60 ms/iteration): GPU is the target; on CPU tests keep meshes small.
- 2026-12-05: M3 done (Euler SUPG with matrix tau and YZbeta shock capturing (user choice), weak far-field/slip/supersonic BCs, hand Jacobian with frozen tau/nu, PTC with SER + clean-step CFL floor, update limiter and line search, hybrid assembled/JFNK Newton, TOML case files, `rans-warp run`). Own FGMRES replaces warp's GMRES as default (user choice; ~120x faster on CPU). ONERA M6 inviscid uses the SU2 tutorial grid, downloaded by `scripts/download_onera_m6.py` and kept out of git (user choice).

- 2026-12-05: YZbeta beta=1 term regularized, nu1 = nu2/sqrt(d^2 + kappa^2) with kappa = `sc_smoothing` = 0.01 (removes the Newton stall on smooth flows; shocks unchanged). M4 started: block ILU(0) with level scheduling (exact) and Chow-Patel fine-grained variant (experimental), `linalg/precond`, now the PTC default. Fixed operators reading uninitialized `y` when beta = 0 (sporadic NaN linear solves).

- 2026-12-05: M4 done. Geometric lines (user choice: geometry, not matrix coupling) with line Jacobi and multicolor line Gauss-Seidel (`line`, `line_gs`); ILU(0) stays the default (2-5x fewer iterations than line GS on inviscid stretched-cell systems; lines to be re-evaluated with viscous terms and on GPU). PTC: a rejected JFNK step is retried with the assembled Jacobian.

- 2026-12-05: M5 done (laminar Navier-Stokes): Galerkin viscous terms with hand Jacobian (checked against FD and against warp.fem's Stokes matrix), Sutherland/constant viscosity, strong no-slip walls (adiabatic, isothermal, moving) by row replacement with no pseudo-time term, `[walls.<marker>]` in case files, wall forces from the discrete reaction (skin friction output). The SUPG strong residual includes the divergence of a reconstructed viscous flux (after Jansen et al. 1999, but least-squares patch recovery from cell centroids, two rings at boundary nodes, instead of the lumped projection, which was first order at walls). Added `dirichlet` (verification) and `pressure_outlet` (the characteristic far field distorts boundary layers leaving the domain: Blasius Cf +46 % downstream, within 2.4 % with pressure outlets). Shock capturing is off for subsonic viscous runs (stalls in low-Mach boundary layers); `line_gs` converges the flat plate where ILU(0) did not.
- 2026-12-06: M6 part 1 in progress (SA-neg). Done: SA-neg "all terms" with ft2 (FUN3D nondimensionalization, chi_inf = 3) and its exact Galerkin linearization, turbulent viscous/heat/SA diffusion fluxes, SA terms in tau and in the reconstructed SUPG strong residual, strong nu_tilde = 0 at walls, wall distance (float32 wp.Mesh BVH to pick the face, float64 distance), force/moment coefficients and run summary JSON, `[turbulence]`/`[reference]` case sections, own pure-Python ADF reader for CGNS/ADF grids (user choice), RCM node ordering. Verified: MMS order 2.06-2.20 on every cell type with positive and sign-changing nu_tilde (1.71 on hexes without the viscous reconstruction, so it stays on by default, user choice). TMR flat plate: Cf(0.97) = 0.002669 (TMR SA about 0.00271, -1.5 %), converged to 1e-9 in 102 steps; it needs the CFL ramp through the start-up transient (cfl_growth_min 1.2, cfl_floor_above 1e-7) and RCM node order for ILU(0) (the plane-by-plane order stalled GMRES). Found on DPW-8 OAT15A (Level-1, symmetry side walls, user choice) and W1: shock capturing blew up at the impulsive start (fixed: no viscosity where the density is uniform; adiabatic walls start at the free-stream pressure), but neither case converges: weakly determined wall-node density (cold walls, a collapsing node at the blunt trailing edge) and SUPG cancelling the viscous term on coarse boundary layers. Open, see Known risks.
- 2026-12-06: M6 part 2 in progress. Pressure-primitive unknowns (p, u, T, nu_tilde) as an option (`[discretization] variables = "primitive"`, after Kamenetskiy et al. 2014): U = U(Q) at quadrature points, Jacobian chain rule with the M'[grad Q] term, primitive strong wall rows (u, T, nu_tilde), PTC time term with M(Q), limiter on p and T. MMS order 2 kept for Euler, NS, Couette and SA-neg; TMR flat plate unchanged (Cf(0.97) = 0.002669, 115 steps). It fixes the wall-node density on OAT15A Level-1 (8 orders in 150 steps, CL 0.792, CD 0.0214, wall at recovery temperature); W1 wall recovers after cooling in the first steps (30 steps run). Shock capturing re-tested: rejected from the free stream; started from the converged solution it nearly doubles CD (0.0214 to 0.0389) and is large in far-field cells, so the case files turn it off; a BL-quiet sensor is needed. OAT15A Level-3 stalls (residual dominated by far-field turbulence rows; nu_tilde -67 above the near wake). Reference PDFs kept out of git, cited in docs/references.bib.
- 2026-12-06: M6 part 3 in progress (after Anderson et al. 2018, FUN3D SFE). Larsson dilatation-vorticity shock capturing (`sc_method = "larsson"`, nu = C (|u| + c) h_s psi(xi), h_s = V/S, smooth ramps and max; acts on the conservative gradient like YZbeta): quiet in boundary layers, accepted from the free stream, removes the Cp oscillations at the OAT15A Level-3 shock, but the solver stalls at 0.4 of the initial residual and the sensor fires in large smooth-compression cells (coarse grids; Level 1: CL -7 %). Turbulence scaling (`turbulence_scale`, nu_tilde = C eta, similarity transform D^-1 J D, all norms weight the SA residual by 1/C): same Level-1 solution, faster; on OAT15A Level 3 removes the stall (mean-flow residuals 2.5 orders down, CL 0.8131, CD 0.01549), SA residual still slow, ILU(0) hits the GMRES limit. Case files use turbulence_scale = 1000 and keep shock capturing off.
- 2026-12-08: M6 part 5. First A10G run (scripts/results/gpu.log): GPU matches the CPU to round-off; the two failed prism RANS consistency items were a test artifact (no-slip walls on adjacent faces gave corner prisms with zero wall distance everywhere; walls now on ymin/ymax). OAT15A is 3-5x slower on the GPU than on the Mac (level-scheduled ILU(0) has about 4 rows per level on the one-cell-thick grid), W1 is 11x faster; W1 after 60 steps is still in the transient at CFL 84. Added a simplified version of the Ahrabi-Mavriplis (2020) PTC controller, off by default: `cfl_omega_keep` (hold the CFL number when the limiter relaxation is above omega_min) and `line_search_residual = "unsteady"` (line search on the pseudo-transient residual). OAT15A L1: same solution, no gain (only 3 limited steps there); to be tested on W1. ilu0_iterative fails on L1 above CFL ~13 (iterated ILU unstable without a capped-CFL preconditioner matrix). gpu_check.py: `--solver key=value` overrides.
- 2026-12-10: M6 part 6. Solver strategy of Ahrabi and Mavriplis (CMAME 2020) reproduced (single block): `controller = "ahrabi"` (cubic line search on the pseudo-transient residual, rho/T bound, CFL x beta / hold / / beta^3 with rejection, tol_a = 0.5), dual-CFL preconditioner matrix (`cfl_cap`), ILUB (`preconditioner = "ilub"`: damped Richardson on ILU(0) of the capped matrix), implicit residual smoothing (`irs_coefficient`), the paper's pressure shock switch with rho h_t dissipation (`sc_method = "pressure"`), `[mesh] reorder = "rcm"`, `scripts/jacobian_check.py`. ONERA M6 RANS (46k nodes) converges to 1e-10 in 72 steps without shock capturing and in 61 with the pressure switch (the case default now; previous settings: 2.5e-4 drop in 100 steps). JFNK from step 1 not needed (70 steps without); IRS c = 5 failed. Defaults unchanged (SER), OAT15A L1 unchanged. Next: multi-block ILUB for the GPU; faster Jacobian assembly (the element Jacobian kernels recompute per node pair, 25 s of a 40 s step on the CPU); W1 and OAT15A L2/L3 with the new controller.
- 2026-12-20: M6v7-v9 (GPU triangular solves with six threads per row and graph replay, PTC rejection diagnostics, steady restart files) recorded in the git log. Multi-block ILUB for the GPU and faster Jacobian assembly moved from M6 to M7 (user choice). M6 remaining: DPW-8 W1 convergence, RC/QCR2000/CC, bump-in-channel and NACA 0012 validation, OAT15A L2/L3 and shock-capturing convergence.
- 2026-12-20: M6 part 10. SA-neg-RC (Shur et al. 2000) and SA-neg-QCR2000 (Spalart 2000), as TMR defines them, switchable and combinable (`SAModel.rc`, `SAModel.qcr2000`; case files accept `model = "sa-neg-rc"`, `"sarc"`, `"saqcr"`, `"sa-rc-qcr"`, `"SA-neg-RC-QCR2000"` and other spellings, or the `rc`/`qcr2000` keys; the run summary records the model name). QCR2000 modifies the turbulent stress inside the viscous flux (exact Jacobian; the reconstructed strong residual and wall forces include it). RC multiplies the positive-branch production by f_r1; DS/Dt = u_k d_k S_ij uses a nodal velocity Hessian from a weighted least-squares quadratic fit over the node's neighbors (two rings at boundary nodes and small rings; exact for quadratics, first order on every cell type), interpolated to the quadrature points (steady, non-rotating frame; the time term is for M8), frozen per Newton step in `CellCoefficients.rc_hessian` and in the Jacobian, which is otherwise exact (FD-checked). Differentiating the patch-recovered velocity gradient was tried first and rejected: it does not converge on pyramids (MMS order 1.7 there). Checks: f_r1 limits (uniform 1, plane shear 1, solid rotation -1, pure strain 3) and the polar swirl form of r~ (sign follows the Rayleigh criterion); QCR normal stresses in plane shear; MMS second order with RC, QCR2000 and both.
- 2026-12-21: DPW-8 W1 Levels 1 and 2 on one A10G (user runs, SA-neg, 150 steps, neither converged): L1 (150k nodes) residual 4.2e-6 of initial, CL 0.46682, CD 0.021066, CM -0.065321, 4255 s; L2 (603k nodes) 1.9e-9, CL 0.47263, CD 0.020541, CM -0.066311, 12229 s. Accuracy accepted (user); W1 convergence and the L3 grid moved to M7 (multi-GPU, user choice). Their CY (-0.0025, 0.0217) held the pressure on the symmetry plane: forces were integrated over all slip and no-slip walls. Forces now default to the no-slip walls (slip walls only when there is none) and `[reference] markers` selects others; CL, CD and CM are unchanged (the symmetry plane carries a y force only).
- 2026-12-21: M7 part 1 (multi-GPU building blocks). `mesh/partition.py`: RCB (any number of parts) or METIS (`pymetis`, optional) node partitions; each partition holds a local mesh of `overlap` cell layers around its owned nodes (owned first, then halo nodes by level), boundary faces with their owning cell, send/receive lists. Owner computes with the unchanged serial kernels: owned rows equal the serial rows with 1 layer for Euler and 3 for Navier-Stokes/RANS (the reconstructed viscous flux uses two-ring patches at boundary nodes; 1-2 layers give 1e-2 to 1e-4 errors). `linalg/distributed.py`: halo exchange (`wp.copy` between devices, stream waits on CUDA), distributed vectors (consistent halos, owned-only inner products), row-distributed BSR product, distributed FGMRES (the serial Arnoldi loop, now `fgmres_core` over a `VectorSpace`), restricted additive Schwarz around the serial preconditioners with 0..k levels of overlap. `discretization/distributed.py`: one serial discretization per partition, global wall distance. Verified on simulated ranks: residual and J·v bitwise equal to serial on the CPU, unpreconditioned FGMRES takes the serial iterations, Schwarz with one partition is serial ILU(0); one overlap level recovers the serial ILU(0) iteration count on 8 partitions of an Euler system. Next: partitioned PTC (time term, limiter and line search on distributed vectors, dual CFL), `[parallel]` case section, multigpu runs and scaling on AWS.
- 2026-12-21: M7 part 2 (partitioned PTC). `solve_ptc` does its vector work through a backend (`solver/backend.py`): the serial one issues the same launches as before (bitwise-identical histories, SER and Ahrabi controllers); the distributed one launches element-wise kernels on every partition (local nodes; volumes, nodal time scales and strong-condition masks are exchanged so every input is consistent), reduces limiter bounds, admissibility flags and norms over partitions, and uses distributed matrices, additive Schwarz (`[solver] schwarz_overlap`, default 1) and the distributed FGMRES. Found: Schwarz subdomains must not include the outermost node level (rows lacking cells, Neumann-like): with k = L = 1 the Euler MMS linear solves hit 300 iterations, with k = 1, L = 2 at most 21; the overlap is capped at L - 1 and the driver builds partitions with max(L_req, k + 1) layers. `[parallel]` case section (partitions, method, devices, overlap); the distributed discretization offers the serial attributes the driver and force integration use (global mesh, wall forces, eddy viscosity, restart in global numbering). Verified: one partition = serial steps; Euler MMS 9 steps on 4 partitions (8 serial); SA-neg flat plate with the M6 strategy (ILUB, dual CFL, JFNK, primitive, turbulence scale) 22 steps serial and on 2/4 partitions, linear iterations 104 serial, 149/229 with k = 1; laminar plate run case on 3 partitions gives the serial forces to 1e-7. IRS not available on partitions. Next: multigpu tests and ONERA M6 / W1 strong scaling on AWS.
- 2026-12-22: M7 first multi-GPU run (user, 4x A10G): the three multi-GPU solver tests failed with CUDA error 700. Cause found by reading the Warp sources: `warp.utils.array_inner` runs in the current CUDA context and Warp 1.19.0 (the version on that node, identified from the traceback line number) does not switch to the arrays' device; 1.20 does. All inner products now go through `linalg/reductions.py`, which sets the device; `multigpu` tests use Warp's strict launch-array check. Confirmed by the user the same day: all multi-GPU tests pass. Next: DPW-8 W1 on several GPUs (correctness and strong scaling).
- 2026-12-22: Scaling script `scripts/gpu_scaling.py`: one case on 1, 2, 4 GPUs in separate processes, forces against the first run, steps, Krylov vectors, speedup of the solver time and per Krylov vector, halo-exchange time. DPW-8 W1 is the default case (user choice; the ONERA M6 grid is too small to judge speed). To be run on the 4x A10G node.
- 2026-12-22: First multi-GPU timings (user, 4x A10G, W1 L1, 30 steps): `ilub` 522/504/500 s on 1/2/4 GPUs (no speedup: Krylov vectors 229/365/529 cancel the time per vector), `ilu0` with the same dual-CFL matrix 435/214/136 s (879/483/457 vectors; different nonlinear paths, so not a clean efficiency). Forces not comparable after 30 steps. Next: full `ilu0` run on 4 GPUs against the known W1 L1 forces; then `ilu0` as the W1 default, or multi-block ILUB.
- 2026-12-22: W1 L1 over 150 steps with `ilu0` (user, 4x A10G): forces equal on 1, 2 and 4 GPUs (6e-6 relative) and equal to the earlier 1-GPU `ilub` run; 3464/2397/1800 s, speedup 1.44/1.92. `ilu0` is now the W1 case default. No run met the tolerance in 150 steps (drop 3-4e-6). Time per Krylov vector limits the scaling (estimated 70 % JFNK residual and orthogonalization, 30 % ILU solve). Next: assembled Jacobian products instead of JFNK, W1 L2 on 4 GPUs.
- 2026-12-22: W1 L1 without JFNK (user, 4x A10G, `ilu0`, 150 steps): 601 s instead of 1800 s, but a residual drop of only 1.8e-4 (3.2e-6 with JFNK). With `jfnk_below = 1e-3`: 1e-4 in 713 s against 1071 s, 3.4e-5 after 150 steps (917 s). All were still converging at the step limit. Next: continue them (`gpu_scaling.py --resume`) to choose the operator; then the rejected steps (JFNK linear solves fail, assembled retries fail in the line search). `scripts/compare_histories.py` tabulates steps and time to given residual drops and the reasons of rejected steps.
- 2026-12-22: W1 L1 continued (user, 4x A10G): `jfnk_below = 1e-3` reaches 1e-5 in 1234 s, 1e-6 in 1689 s and 1.6e-8 after 300 steps (3333 s), the deepest W1 L1 run so far; assembled only: 1e-5 in 1384 s, 4.2e-6 after 450 steps. `jfnk_below = 1e-3` is now the W1 case default. 106 JFNK linear solves were not accepted: next, cut that cost, and W1 L2 on 4 GPUs.
- 2026-12-22: W1 L1, `jfnk_below = 1e-3`: 45 % of the Krylov vectors go into failed attempts (CFL 657 and above; true linear residual 0.5-2.2, some after GMRES had stopped on its own estimate), so the JFNK products are inconsistent there. New setting `jfnk_epsilon` (default unchanged) and `scripts/jfnk_step_check.py` to find the cause: round-off or a residual that is not smooth.
- 2026-12-22: cause found (user, W1 L1, step 300, CFL 985): round-off. True linear residual 1.86 with the default `jfnk_epsilon` 1.5e-8, 0.13 with 1.5e-7, 0.016 with 1.5e-6 (full Newton step accepted), 0.83 with 1.5e-5. The W1 case now uses 1.5e-6; next, a full L1 run with it, then decide the solver default and run L2.
- 2026-12-22: W1 L1 full run with `jfnk_epsilon = 1.5e-6` (user, 4x A10G): 1e-5 in 932 s (1234 s with the default), 1e-6 in 1223 s (1689 s), 1e-8 in 1655 s (not reached in 3333 s); vectors in failed attempts 4,808 instead of 10,539. The residual then stays near a drop of 1.1e-9 (updates solved well, but no decrease along them, down to CFL 3.4), cause open. Next: W1 L2 on 4 GPUs.
- 2026-12-22: W1 L2 with the L1 settings (user, 4x A10G) crawls: CFL 292, every JFNK solve ends inconsistent (true linear residual 1.7-2.8 after about 50 vectors), assembled retries relaxed to 0.25. ILU(0) is not the cause (assembled solves take 27 vectors). Suspect: `jfnk_epsilon = 1.5e-6` too large there. New option `jfnk_norm = "scaled"` (step measured in the scaled unknowns); `jfnk_step_check.py --norms` compares both on the L2 restart file.
- 2026-12-22: confirmed on the L2 state (user, step 300, CFL 292): `jfnk_norm = "state"` 1.5e-6 ends at 2.88, best 0.055 (1.5e-8); `"scaled"` meets the 1e-3 tolerance with 1.5e-6 and gives full Newton steps from 1.5e-8 to 1.5e-6. Next: the same check on the late L1 state, then full L2 and L1 runs; then make it the default.
- 2026-12-23: W1 L2 converged on 4 GPUs (user): 39 steps, 1679 s from the stuck state at step 300; CL 0.472635, CD 0.020541, CM -0.066311, equal to the 1-GPU ILUB run. Next: L1 and L2 from the free stream with `jfnk_norm = "scaled"`, then make it the W1 setting. Remaining cost: above CFL 2000 JFNK solves reach the 100-vector limit unconverged.
- 2026-12-23: Roadmap revised (user): adjoint and LFD before production URANS, milestones M11-M16; M8 reduced to a verification tool of M15. M11 started: `discretization/linearization.py`, `ResidualTape`, gives `J^T w` of the full residual (tau, shock capturing, reconstructed viscous divergence, SA source and RC Hessian differentiated) by Warp's reverse mode through the residual kernels. The kernels as written gave wrong derivatives (14-40 % off, NaN with tau) without any message, for four reasons: sums accumulated in a dynamic loop and used nonlinearly in the same function, components of a local vector or matrix written twice, Warp's `inverse_qr` (same reason; now with an analytic adjoint), and the bisection loop of `find_block` (did not terminate). Rewritten; residual and Jacobian unchanged (bitwise, or 1e-16 relative with the reconstructed viscous flux). Checked on a 33-node mixed mesh, CPU, Warp 1.19.0 and 1.20.1: transpose of the assembled Jacobian to round-off with frozen coefficients, finite differences to 1e-8 or better otherwise, for Euler, Navier-Stokes and RANS with every option. The derivative with respect to the node positions is right for the Euler kernels only. Not run on a GPU yet. Next: exact assembled Jacobian, then the infinite-CFL linear solves.
- 2026-12-23: M11, exact assembled Jacobian: `linearization.exact_jacobian` adds the derivatives through tau, the shock-capturing viscosity and the SA source of the strong residual to the frozen Jacobian, on the same sparsity; serial and partitioned. The state-dependent coefficients moved from the coefficients kernel into functions that the residual and `wp.grad` share (residual and frozen Jacobian bitwise unchanged). Equal to the reverse-mode products entry by entry to 1e-14 or better for all supported options, on Warp 1.19.0 and 1.20.1 (CPU). Assembly takes 1.4 (hex) to 1.6 (tet) times the frozen one, about 30 residual evaluations on a CPU. Newton without the time term on a 630-node turbulent plate (sparse LU, from a residual of 2e-8): machine precision after 1 step, against 4 to 5 with the frozen Jacobian. Found: in Warp 1.19 `wp.grad` in a kernel with `enable_backward=False` silently gives zeros through nested functions (developer guide). Next: the infinite-CFL iterative solves of J and J^T.

## Open decisions to confirm at M0 (defaults in parentheses)
- Package name (`rans_warp`); case file format (TOML); docs theme (pydata-sphinx-theme).
- Variable set (conservative U by default; pressure-primitive (p, u, T, nu_tilde) available since M6 and needed for RANS airfoils/wings).
- AWS instance type for multi-GPU testing (e.g. p4d / g5.48xlarge).
