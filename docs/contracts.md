# Proposed component contracts

[Plan](plan.md) · [Work packages](work-packages.md) · [Verification](verification.md)

The [D1–D5 decisions](plan.md) set the required behavior. The runtime uses nanobind. Concrete signatures and the kernel buffer layout remain under review.

The [adaptive runtime contract](adaptive-contract.md) specifies the proposed M6 API,
owner checks, array conventions and step-6 assembly paths.

## 1. Python objects and ownership

| Object | Symbolic responsibility | Native responsibility |
| --- | --- | --- |
| Triangulation | Retain one private UFL domain with the coordinate element for the native reference cell | Own the grid and its generation, expose boundary IDs and provide the default mapping |
| Function space | UFL space with a field element and value shape | Retain triangulation, finite element, DoFHandler and layout |
| Function | UFL coefficient with stable identity | Retain space and vector, expose current values and a mutation counter |
| Constant | Domain-bound UFL constant with a fixed shape | Mutable numerical storage independent of compiled code |
| Boundary condition | Describe a space, value and boundary selection | Resolve marker IDs and construct constraints for state and updates |
| Bound form | Match symbolic operands to runtime resources | Retain the loaded kernel and referenced objects until the last use |

Populate a `Triangulation` with `GridGenerator` before symbolic use. Support `FunctionSpace(tria, "Lagrange", k)`, with explicit `"Q"` on quadrilaterals, and `FunctionSpace(tria, fe, dh)` with the supplied element already distributed on the supplied handler. Validate triangulation and element identity and the current DoF layout. Both paths use the same domain in `ufl.SpatialCoordinate(tria)`, `ufl.dx(domain=tria)`, `ufl.TrialFunction(V)`, `ufl.grad(u)` and `ufl.derivative(Pi, u, v)`. Assembly and solve get the default geometry from `tria.get_default_mapping()`.

Scalar discontinuous spaces use `FE_DGQ` on tensor-product cells and
`FE_SimplexDGP` on planar triangles. Construct either with
`FunctionSpace(tria, "DG", k)` or `"Discontinuous Lagrange"` for a supported
nonnegative degree. The triangle element supports degrees 0 through 3.
The explicit `"DGQ"` spelling selects tensor-product cells. The explicit
`FunctionSpace(tria, fe, dh)` path accepts the same element on a current
distributed layout. The field uses an L² UFL element with the identity
pullback. The mesh keeps its continuous coordinate element. Each active cell
owns its own DoFs, even when support points coincide across a face. DG uses
weak boundary data and requires no automatic hanging-node relations.

Planar quadrilateral Raviart–Thomas spaces retain the native nonprimitive
vector element. `FE_RaviartThomas(order)` and the `"RT"` family accept
deal.II orders 0 and 1. The symbolic vector uses H(div) and the
contravariant Piola map, with subdegree `order` and superdegree `order + 1`.
The native basis, DoF numbering, and face orientations determine
physical values and divergence in cell and face evaluators. Boundary flux
uses the current cell's outward normal. RT DoFs are moments. Pointwise
support-point operations and nodal boundary interpolation require
primitive nodal elements.

The space must keep its mesh and other native dependencies alive. Calling `u.assign(u_new)` copies compatible values into the existing field. Keep its UFL identity and compiled kernel. Invalidate samples of the old values. Allow direct writes only through controlled access that records mutations and excludes assembly during a write. Distinct functions with identical values must remain distinct coefficients. Reject stale layouts and incompatible domains before entering a native loop. Release Python's interpreter lock only after validating and retaining all handles. Prevent concurrent mutation while assembly reads them.

Implement a descriptor against UFL's [AbstractFiniteElement](https://docs.fenicsproject.org/ufl/main/_modules/ufl/finiteelement.html) interface. Record cell, degree, shape, Sobolev space and pullback. Test equality, hashing and form signatures. deal.II determines basis functions, support points, component numbering and local DoF order. A UFL descriptor alone establishes none of these.

### Group independently numbered fields

`BlockFunctionSpace([V, Q])` retains existing scalar spaces with separate
DoF handlers in their supplied order. For example, on one quadrilateral
mesh use two ordinary scalar spaces and pass the resulting
`block_sizes` to a block algebra consumer. No numbering changes on either
handler. `block_offsets` describes logical concatenation, including the
terminal offset, and `domains` exposes the original UFL domains.

The group may keep fields on unrelated grids of the same dimensions.
Create UFL trial and test functions on its individual spaces. Grouping
does not define a product element, a shared quadrature, or a transfer
between grids. Use a single-handler mixed product when one native
DoFHandler and mixed UFL arguments are required.

An individual block remains accessible after another block's numbering
changes. Access to an invalidated block or to aggregate layout metadata
raises until the affected FunctionSpace and group are rebuilt.

### Multigrid level layouts

In the planar serial scalar Q1 space, each mesh level has native deal.II
numbering after `DoFHandler.distribute_mg_dofs()`. Level cells carry the
handler, mesh generation and level-numbering generation. A cell used for a
level matrix exposes only indices into that level's vector or matrix.
Level-only distribution preserves the active layout generation. Mesh changes,
active layout changes and level redistribution invalidate existing level
views, traversals, cells and bound evaluator data. Volume `FEValues` can use
level cells for geometry and basis quantities, including inactive parents.
Active field sampling requires an active `DoFCell`.

Multigrid constraints and sparsity retain the originating handler, level and
level-numbering generation. An `IndexSet` snapshot from a multigrid level
requires `validate_for(dh, level=level)` when used with that handler.
A level correction snapshot contains homogeneous boundary and refinement-edge
rows. Active inhomogeneous and hanging-node constraints use active numbering.
The interface predicate follows deal.II's directed edge-row to interior-column
test, excluding both endpoints on selected Dirichlet boundaries.

### Nodal expression interpolation

A planar scalar destination obtains its interpolation points in native
local DoF order. At each point, source coefficients use the active cell
with the same mesh cell identity, even when the source and destination
have different DoF handlers. The source operands are snapshotted before
traversal. All finite samples and hanging-node relations are
resolved before publishing the replacement destination vector. Independent
shared DoFs require consistent cell traces within floating-point roundoff.

### Boundary DoF snapshots

`DoFTools.extract_boundary_dofs(dh)` returns a native-backed `IndexSet`
with all boundary DoFs in ascending global index order. Pass
`boundary_ids=[0, 2]` to select a union of boundary IDs. An omitted filter
or `None` selects the whole boundary, and an empty iterable selects no DoFs.
A valid ID missing from the mesh contributes no indices.

`indices.size` is the number of DoFs in the ambient layout and
`len(indices)` counts the selected DoFs. Use `if indices:` before
reading `indices[0]`. Slices and `np.asarray(indices)` produce independent
integer arrays at the native global index width. The set remains readable as
a snapshot after redistribution, renumbering, refinement or owner deletion.
A consumer that uses a set with a DoF handler should call
`indices.validate_for(dh)` first to check layout provenance whenever available.

Component-wise and block-wise renumbering return an old-to-new snapshot
and advance the same layout generation as Cuthill–McKee. A component
group table can combine repeated scalar components into one logical
field. Native FE blocks remain inspectable through their own count and
local indices. Use component selection to obtain an `IndexSet` of unique
parent DoFs for a logical field, and validate it against the current
handler before reuse. A field selection must keep the components of a
nonprimitive DoF together. Its size comes from the unique parent indices.

### Sample prescribed vector boundary data

On a continuous vector Q space, `DirichletBC` and
`VectorTools.interpolate_boundary_values` sample a vector UFL expression,
a batched NumPy callable or a continuous vector Function on the same
mesh. The supplied mapping determines physical boundary node coordinates.
For example, the Step-22 horizontal lid data can be written as
`ufl.as_vector((ufl.sign(x[0]), 0))`. The value is zero at `x[0] == 0`.

A callable receives an array of shape `(n, spacedim)` of distinct physical
support points and must return finite real values of shape
`(n, n_components)`. Empty traces produce no values and do not call the
sampler. A discrete source on the same handler uses its current nodal
coefficients. A different compatible nodal layout on the same mesh is
evaluated at the target support points with the same mapping. Component
selection restricts the resulting DoFs after the full vector data is
validated. Callbacks that mutate the target mesh geometry or DoF layout
invalidate the evaluation.

### Sample a discrete solution at physical points

Use `u.at((x, y))` or `VectorTools.point_value(u, (x, y))` to sample a
committed scalar or vector finite element solution. An array with shape
`(n, spacedim)` evaluates the whole batch against one field snapshot.
Results keep the input order and repeats. The mesh's default mapping applies
unless an explicit mapping is supplied. Numerical point location uses a
reference-cell tolerance of `1e-10` and also checks the physical mapping
residual. A point outside the mapped mesh raises an error with its input index.

For a discontinuous field, a point on more than one active cell requires a
trace selection. Pass an active triangulation or DoF cell with `cell=` to
choose a side where those cell handles are available. The point must lie in
that mapped cell, and a DoF cell must come from the field's layout.
`traces="all"` returns an array with one row per incident active cell in
ascending `active_cell_index` order, with one array per point for a batch.
To identify a particular row, check the candidate cells in that order using
`cell=` and retain the ones that contain the point. `traces="average"`
returns the componentwise arithmetic mean with the ordinary value shape.
Shared points on continuous fields still return a single value by default.

`Function.at` is separate from analytic `SpatialFunction` evaluation and
from `FEValues` sampling on a cell's quadrature points.

### Sample a discrete solution on a known reference cell

Construct `FEPointEvaluation(V, flags, mapping=mapping)` on a planar
quadrilateral scalar or homogeneous vector Q space. Call
`reinit(cell, reference_points)` with an active DoF cell from the same
layout and points of shape `(n, dim)` in the reference square. Points
on an interface use the trace from the supplied cell. Empty batches
produce empty arrays with the usual axes.

With the values and gradients flags, `evaluate(u)` captures a snapshot
of the current Function. `evaluate_local(coefficients)` accepts values
in the cell's local DoF order. Values are ordered by point and then by
component for vector fields, and gradients add a final physical
coordinate axis. Previously returned arrays are independent snapshots.
Reinitialize after a pure geometry change and construct a new evaluator
if the DoF layout changes.

### Deferred UFL constraint equations

A planar affine-constraint object can retain rank-one UFL forms as queued
linear equations on its exact DoF layout. At closure it captures all form
operands once, uses raw assembly to form the global coefficient vectors and
resolves them alongside queued algebraic rows. A failed sampling or
elimination leaves the original open object usable. Once closed, the
result contains ordinary affine rows and no live UFL operands.

### Apply serial multigrid components

`MGCoarseGridHouseholder(matrix)` factors a dense snapshot of the coarsest
sparse matrix. Call `initialize(matrix)` to use new entries. The factorization
and the solution returned by `solve(rhs)` own their values.

`MGSmootherRelaxation(matrices, smoother="sor", steps=2, symmetric=True)`
keeps the original sparse matrices alive and accepts a contiguous mapping of
level numbers or a sequence starting at zero. `apply(level, rhs)` starts at
zero. `smooth(level, initial, rhs)` smooths a copy of the input iterate.
Both follow the native deal.II sweep order and return independent arrays.
The smoother observes edits to the retained matrices and rejects stale DoF
layouts. Pass `MGSmootherRelaxation.AdditionalData(relaxation=1.2)` at
initialization to set SOR relaxation. `additional_data` returns the effective
settings as a copy. `steps`, `symmetric` and `transpose` can be changed on
the initialized smoother.

## 2. UFL to a pointwise representation

1. Read the actual UFL domain, arguments, coefficients, constants and integral metadata. Check rank 0, 1 or 2, test argument 0 and trial argument 1 where present. Reject unsupported integrals, mixed domains, complex data and unsupported elements with a diagnostic identifying the offending form or terminal.
2. Expand derivatives and tensor algebra in real mode. Keep gradients in physical coordinates on the integration domain. For hyperelasticity these are reference-body coordinates. Leave geometric pullbacks and integration weights to deal.II. Isolate version-sensitive [UFL processing](https://docs.fenicsproject.org/ufl/main/_modules/ufl/algorithms/compute_form_data.html) in one adapter.
3. Produce an ordered list of required inputs. Each entry describes source,
   symbolic operand number, sampled quantity, shape and scalar offset.
   Physical gradients record one axis. Coefficient Hessians record the inner
   and outer physical axes in that order. Record coordinates only where used.
   Preserve a deterministic map back to the original operands after UFL
   renumbering.
4. Factor test and trial components out of the expression graph. Propagate sums and products by argument dependence. Verify linearity separately in each argument. Denominators and nonlinear functions may depend on coefficients. Reject nonlinear dependence on a form argument. Report unsupported nodes instead of silently evaluating them in Python.
5. Produce scalar expression graphs for the outputs. Share common subexpressions within each kernel. Preserve the full logical output layout even when expressions vanish. Keep a readable dump of terminal mappings, required flags and generated expressions.

### Ordering and contractions

For a field w with m components in d dimensions, define B(w) to contain the requested values first, then gradients in component-major order. If both are needed for a two-component 2D field the order is `[w0, w1, dx(w0), dy(w0), dx(w1), dy(w1)]`, where the last four entries denote partial derivatives. Use an explicit list of slots in the manifest. The test and trial lists may differ.

| Form | Pointwise result | Runtime contribution before weighting |
| --- | --- | --- |
| Functional | Scalar density ψ | ψ |
| Linear form | Coefficients r for test slots | B(test)ᵀ r |
| Bilinear form | Dense row-major D, test rows and trial columns | B(test)ᵀ D B(trial) |
| Action | Test coefficients from the direction as a discrete field | B(test)ᵀ [D B(direction)] |

For scalar Poisson with gradient-only slots, D is the identity. For the energy example, the first variation yields the first Piola stress and the second yields the derivative of that stress with respect to the deformation gradient. Generate the action directly from `ufl.action(K, direction)` to avoid forming a fourth-order tensor inside every matrix-free application.

**Shared asymmetric fixture.** Fix the scalar slot order to value, x derivative, y derivative for both arguments. Use the integrand `2*v*p + 3*v*p.dx(0) - 5*v.dx(1)*p + 7*v.dx(0)*p.dx(1)`. The agreed matrix and sample vectors are

```text
D = [[ 2, 3, 0],       B(v) = [1, 2, 3]
     [ 0, 0, 7],       B(p) = [4, 5, 6]
     [-5, 0, 0]]
D B(p) = [23, 42, -20]
B(v)^T D B(p) = 47
```

This fixture catches transposed arguments and lost cross terms that symmetric diffusion cannot reveal. Keep a separate test for different test and trial slot counts.

## 3. Compiler and runtime boundary

The compiler accepts UFL forms independently of the runtime bindings. Emit a manifest and a C++ header with the pointwise expression templated on `Number`. A standalone C++ consumer can instantiate the header with `double` or `dealii::VectorizedArray<double>`. Keep deal.II-specific includes and type selection in the consumer. Use the same expression for the JIT wrappers and direct inclusion. Check scalar and vector overloads of mathematical functions, especially the logarithm.

For the JIT, a kernel artifact pairs a manifest with a loadable function and owned library handle. The manifest declares its format version, scalar type, dimension, integral kind, ordered inputs and outputs, required evaluation flags and supported batch layout. For the first scalar interface, use read-only input buffers, writable output buffers and a status return. Every call overwrites all declared outputs. Accumulation belongs to the caller. No C++ exception may cross the binary boundary.

The point function reads field samples, constants and requested coordinates. Exterior facet groups can also request components of the physical outward unit normal. It has no mesh, quadrature weight, basis index, global vector, Python object or deal.II header. Provide both scalar and batched entry points from M1. Each active lane must give the scalar result for its inputs. Prevent invalid operations in inactive lanes before evaluating nonlinear functions. A failure in an active lane must identify that lane. Measure packing and call overhead with FEValues and MatrixFree before choosing a permanent layout.

- Generate source from supported expression nodes and controlled symbols. Compile with an explicit argument list. Keep source and compiler diagnostics available on failure.
- Include the normalized expression, manifest, generator and UFL versions, compiler identity, flags, target and ABI in the cache key. Exclude coefficient values, DoF numbering and mesh size. Rebind per execution. Cache symbolic artifacts separately from mesh-dependent assembly data.
- Use a user-owned cache with per-key exclusion and atomic publication. Validate the manifest on load. A failed or interrupted build must leave no usable partial entry. Explicitly test simultaneous first use from two processes.
- Identify failures by stage. Reject incompatible manifests before dispatch. Report non-finite results and invalid constitutive states with cell and point context. A rejected Newton trial may be retried at a smaller step. Compiler or binding errors must propagate.

## 4. Numerical runtime

### Coefficient layouts on a common mesh

Cell and exterior groups can read scalar Q and DGQ coefficients from
independent current DoF handlers of the identical mesh. The test and trial
layout determines the local tensor and scatter. Each coefficient snapshot
retains its ordered vector and handler generation. Native sampling maps the
integration cell to the coefficient handler by mesh identity, level and
cell index, then resolves local DoF indices in that handler. Auxiliary
FEValues use the same mapping and reference quadrature as the test and
trial evaluation. Coefficient order continues to follow the compiler's
operand numbering.

For paired interior traces, a future consumer can resolve each side's
coefficient cell from that side's geometry, including the selected
coarse cell or fine neighbor. The face/subface quadrature and ordering
belong to the paired integration consumer.

**MPI communicators.** Install mpi4py with the MPI library used to build
deal.II. An MPI-aware constructor or assembly operation accepts a live
`mpi4py.MPI.Comm` intracommunicator through the keyword `comm`.
`Dimensions(dim, spacedim, comm=comm)` supplies the default to its
communicator-aware operations. Explicit `comm=None` selects serial operation
and an explicit communicator overrides the context. Assembly without an
explicit or context communicator inherits its mesh's communicator. All
participating owners must agree on membership and rank order. MPI
`IDENT` and `CONGRUENT` comparisons are accepted, while `SIMILAR` and
`UNEQUAL` comparisons fail before work begins.

The triangulation retains the original Python communicator. It borrows
the native communicator for operation-level checks, with ownership left
to mpi4py or the application. Keep the communicator live and MPI active
until the last operation completes. A plain import of `dealii` is safe before
or after importing mpi4py. MPI must be active before passing a communicator.
The runtime leaves MPI initialization and finalization to mpi4py or the
application. Use the same MPI implementation and shared library for
deal.II, mpi4py, the process launcher and any future PETSc or notebook
worker. Linux and macOS builds verify library identity before interpreting
an MPI handle.

A plain `Triangulation` is serial and replicated on every rank, including
when attached to an MPI communicator. Cell ownership and the results of
serial assembly remain local to each rank. PETSc and distributed operations
must use the retained communicator and its rank order when they perform
collectives.

**Replicated mesh partitioning.** `GridTools.partition_triangulation(n, tria)`
uses the installed deal.II METIS path and
`GridTools.partition_triangulation_zorder(n, tria)` uses its built-in Z-order
path. `GridTools.available_partitioners()` reports the methods in the installed
build. The operations assign integer `cell.subdomain_id` on active cells.
Boundary and material tags and deal.II's serial `cell.is_locally_owned()`
behavior are preserved. Use `cell.subdomain_id == rank` to choose which
replicated cells to assemble. `GridTools.get_subdomain_association()` returns
the active-cell assignments in native order.

After distributing DoFs, `DoFRenumbering.subdomain_wise(dh)` groups the global
numbering by the deal.II subdomain assignment and invalidates prior spaces,
functions and DoF snapshots. Recreate spaces and fields from the renumbered
handler. `DoFTools.locally_owned_dofs_per_subdomain(dh)` returns one disjoint
global `IndexSet` per partition. A DoF shared by adjacent subdomains still
has one associated owner. An empty partition retains its index space with no
indices. Repartition after adaptation, redistribute DoFs, and rebuild
ownership snapshots. Repartitioning alone invalidates ownership snapshots
and retains the current DoF numbering. For a live mpi4py intracommunicator,
`tria.partition(comm)` uses its size to apply the same partitioning and returns
a rank-specific view. Query `partition.locally_owned_dofs(dh)` on a current DoF
handler. The view becomes stale after repartitioning or adaptation. Native MPI
cell ownership is unchanged.

### Point-source loads

`VectorTools.create_point_source_vector(W, x0)` returns the raw global
vector with entries φᵢ(x₀) for a current continuous scalar space. It uses
physical coordinates and the grid's default mapping unless a mapping is
supplied. The vector remains writable and independent after the mesh changes.

For a homogeneous Dirichlet adjoint, assemble the constrained matrix with a
zero linear form, then transform the point load exactly once before solving.
Here `v` is the adjoint test function and `z` is a Function on `W`.

```python
zero = d.Constant(W.triangulation, 0.) * v * ufl.dx
system = d.assemble_system(ufl.adjoint(a), zero, homogeneous_bcs)
system.rhs[:] = d.VectorTools.create_point_source_vector(W, x0)
system.constraints.condense(system.rhs)
d.solve(system, z, solver="cg")
```

The assembled matrix has the constrained couplings. The solver uses the
prepared right-hand side and reconstructs the constrained field.

**Quadrature.** For polynomial integrands on affine cells select a rule from the polynomial degree in each reference direction. For nonpolynomial forms, nonaffine mappings or inconclusive degree estimates, expose the chosen fallback and document its limits. Accept `quadrature=d.QGauss(n)` in assembly and solve calls, with n points per direction. For comparisons and differentiation tests use a common rule for the energy, residual, tangent and action. Include the rule in any cache of quadrature samples.

**Assembly.** Set up `FEValues` using the union of required flags. Evaluate discrete coefficients once per point for each requested quantity. Compute the kernel result once per point outside basis loops. Use extractor views for vector fields, respect the element's local numbering and contract against test and trial slots. Multiply by `JxW` once. Reuse scratch storage. Combine local contributions with `AffineConstraints` as appropriate.

**Boundary selection.** Use integer `boundary_id` values assigned by the mesh generator or `"on_boundary"` for all boundary faces. The mesh generator is responsible for marking faces. The runtime dispatches both `ds` and every matching `ds(id)` group on each active exterior face, using the same boundary numbering. See the [compiler's group and input contract](reference/ufl.md#exterior-facet-dispatch).

**Scalar boundary trace.** The internal
`assembly::scalar_boundary_support_points` in
[`boundary_trace.h`](../runtime/cpp/assembly/boundary_trace.h) returns one
physical point for each selected global DoF in ascending DoF order. The
selector is a numeric boundary ID or an empty optional for the exterior.
The points use the operation's mapping and the handler's current numbering.
Batch evaluation can use the points in iteration order and scatter to the
corresponding keys. Discrete data can be gathered using those keys on the
same layout. The trace includes hanging DoFs. Constraint preparation
applies hanging-node precedence when installing prescribed values.

**Boundary conditions.** Define the mathematical reference through u = C y + g, where C injects free DoFs and g carries prescribed data. Raw `assemble` returns the unconstrained functional, vector or matrix. The free system for a linear problem is Cᵀ A C y = Cᵀ (b − A g). Use joint matrix and right-hand-side assembly for inhomogeneous data. The equations above describe the free part of the system. The public `A, b = d.assemble_system(a, L, bcs)` retains all DoFs and follows the deal.II `AffineConstraints` convention for constrained rows. Make the constraint object available to callers. After solving, distribute the constraints to reconstruct the physical field, including prescribed values and hanging nodes.

**Explicit affine constraints.** Bind an open object to a single current
DoF layout at construction or on its first successful population, including
a layout with zero hanging rows. The layout-bound constructor starts empty.
Caller-defined rows coexist with explicitly populated hanging and boundary
relations. Reject duplicate constrained DoFs, repeated masters, self-references
and cycles before committing any change. Boundary population and automatic preparation share trace
interpolation, conflict handling and hanging-node precedence. deal.II closes
the rows and eliminates their constrained masters. Require a closed, current
layout for inspection and distribution. Inspect the same rows on
`system.constraints`. Distribution into a field validates exact layout
ownership and commits through the field's edit interface.

**Algebra storage.** Sparse construction and assembly accept
`backend="dealii"` for the default serial deal.II implementation. The
matrix exposes its storage identity, and an assembled system derives
the same identity from its matrix. Real NumPy arrays retain the public
serial RHS contract. A UFL equation uses normal assembly defaults.
A solve uses its operator's storage and checks operand compatibility
before updating the field. `solver=` and `linear_solver=` select the
algorithm for that algebra.

**Linear solver.** Use serial UMFPACK by default for Poisson and Newton
corrections. GMRES defaults to a zero initial guess, identity
preconditioning, 1000 iterations and the target
`max(1e-14, 1e-12 * ||rhs||₂)`. When configured, GMRES uses identity
or Jacobi and checks the true residual against the requested target.
For a symmetric positive definite linear system, select `solver="cg"`
with identity or SSOR preconditioning.
CG uses the target `max(atol, rtol * ||rhs||₂)` on the lifted algebraic
system. It starts from zero by default. With `initial_guess="current"`,
it keeps the free values of the destination field and solves each
eliminated slot's diagonal equation to initialize that slot. Report the
initial algebraic residual for either start. Recompute the algebraic residual before
distributing constraints and measure the free residual after distribution.
Only publish the reconstructed field after the solve and finite-value
checks succeed. Missing UMFPACK and numerical failures raise
`LinearSolveError` with a report. See the
[solver reference](reference/python.md#solves-and-reports) for defaults and diagnostics.

**BlockSSOR.** Use linearly ordered, equal-size algebraic blocks. Infer
cell blocks only for a current discontinuous layout whose active cells
cover all global DoFs in disjoint, aligned contiguous blocks. Keep the
matrix alive and validate every value within the diagonal blocks on
reuse. Reject singular blocks before native inversion. Store effective
preconditioner options separately from the solver's stopping behavior.

**Newton.** Enforce state constraints before evaluating the residual. Use homogeneous increment constraints and solve Cᵀ K C δy = −Cᵀ R. Build trial states separately from the last accepted field. Restore prescribed values and check the deformation determinant at every active point before evaluating the logarithm. Backtrack on the free residual norm, reducing the step for inadmissible states or insufficient decrease. Keep the last accepted state on failure.

**Result.** Both solve paths update the supplied `u` and return a `SolveReport`. Include convergence status, iteration count, residual history, accepted step lengths and termination reason. A failed solve raises an exception carrying the report by default. Distinguish invalid trial states, exhausted backtracking, linear solve failure and the iteration limit.

**Matrix-free.** Evaluate state and direction separately. Feed pointwise outputs to `submit_value` and `submit_gradient` before integration and scatter. Let `FEEvaluation` handle weights and mappings. Compare on the same free space. Invalidate cached state samples after mutation. No global sparse matrix may be needed for the action itself.

Useful native starting points include deal.II [step-4](https://github.com/dealii/dealii/blob/master/examples/step-4/step-4.cc), [step-15](https://github.com/dealii/dealii/blob/master/examples/step-15/step-15.cc), [step-22](https://github.com/dealii/dealii/blob/master/examples/step-22/step-22.cc) and [step-66](https://github.com/dealii/dealii/blob/master/examples/step-66/step-66.cc). Check names against the selected installed release.

### Interior face and trace evaluation

Use `space.interior_faces()` for a restartable traversal of physical
interior faces. A conforming face has the smaller active cell index on its
plus side. On a hanging interface, each fine face contributes one record and
the coarse cell is plus. A subface number is an index on the coarse face.
`None` means a whole face. For an explicit orientation, pass the two
`(cell, face, subface)` triples to `reinit` in the desired order.

```python
interface_values = d.FEInterfaceValues(space, d.QGauss(2))
for interface in space.interior_faces():
    interface_values.reinit(interface)
    trace_jump = interface_values.get_jump_in_function_values(u)
    points = interface_values.plus.quadrature_points
    weights = interface_values.plus.JxW
```

The two scalar traces use the same physical quadrature order, with outward
normals on their respective sides. Joint indices deduplicate shared
continuous DoFs. Indices missing from a side are marked `None` in the
joint-to-local map. The traversal and side views check their layout.
Reinitialization retires previous side views, while returned arrays remain
independent read-only snapshots.

### Serial iterative stopping

`SolverControl(max_iterations, tolerance)` uses an absolute residual
target. `ReductionControl(max_iterations, tolerance, reduction)` also
accepts a residual at or below the requested fraction of the initial norm.
`IterationNumberControl(max_iterations, tolerance)` can accept a finite
iterate at its cap and reports `accepted_iteration_limit` when the residual
target is still unmet. A normal tolerance check may stop it earlier.
A standard control still reports exhaustion as failure.

Pass a control to `SolverCG` or `SolverGMRES`, or use `control=` on the
serial `solve` route. The keyword form
`max_iterations=30, accept_max_iterations=True` selects cap acceptance.
Do not combine a control object with explicit tolerance, reduction, cap
or history keywords. Algorithm-specific settings remain in
`AdditionalData`.

Set `record_residual_history=True` to capture a detached tuple of the
native solver's monitored norms, including its initial sample. This norm
depends on the solver's residual and preconditioning settings. The
reported algebraic and free residual norms are recomputed independently
from the assembled equations. Each application starts with fresh history.
Set the option to false for an empty history. Omitting it retains the
existing standalone report containing only the final algebraic norm.

## 5. Dimension contexts

The [proposed dimension context API](dimensions-contract.md) specifies how
serial operations select a `(dim, spacedim)` specialization. It defines
the module-level 2D compatibility contract after the
[triangulation migration](https://github.com/dealii/py-dealii/issues/48),
reference and physical array axes, registration boundaries and acceptance
tests. The adaptive step-6 path continues independently with the
`(2, 2)` module API and quadrilateral reference problem.

## Quadrature resolver

The [Python prescriptions](reference/python.md#quadrature-constraints-and-assembly)
are immutable values. Named rules carry their order or base and repeat
count. Explicit rules carry the integration dimension and an owned float64
snapshot in point order. Use the descriptor together with the actual
integration reference cell in cache keys for reference quadrature data.
A point count alone cannot identify points or weights. A cache of physical
samples also needs the geometry and the lifetime or generation of its inputs.

For Python-to-native calls, convert the selected prescription with
`dealii.quadrature._native_quadrature(rule)` and accept the result as
`const py_dealii::QuadratureRule &` in the nanobind entry point. The
conversion creates an owned native value. It needs no mesh and can be
reused on entities with compatible reference cells. Select any automatic
rule in the consumer before conversion.

Include [quadrature_rule.h](../runtime/cpp/discretization/quadrature_rule.h)
for these C++ calls:

```cpp
auto volume_rule = py_dealii::resolve_quadrature(cell.reference_cell(), rule);
auto face_rule = py_dealii::resolve_face_quadrature(
  cell.reference_cell(), face_index, rule);
```

If the caller already has an entity's own `ReferenceCell<dim>`, pass it
directly to `resolve_quadrature`. The template dimension belongs to that
entity. A face or subface on a 2D cell requires `Quadrature<1>`, the same
native type as a line volume quadrature. The face helper checks the index
and obtains the face's own reference cell, including the triangle and
quadrilateral faces of a wedge. Subface placement and Jacobian factors
are handled by the integration consumer. The result owns its reference
points and weights. Invalid counts, shapes and entity combinations raise
`std::invalid_argument`. Native count and order overflow raises
`std::overflow_error`.

Quadrature extrema use the volume `FEValues` point order on the supplied
cell selection. The serial selection is all active cells and the cellwise
result is indexed by `active_cell_index`. Each sample combines the current
physical coordinates and the captured field values or gradients in the
compiler's component order. A scalar field has no component axis. A vector
field places its physical component before the gradient axis. Mixed subfield
sampling will use the same expression interface and must preserve physical
component selection within a common native layout. Extrema need neither
quadrature weights nor physical measure factors.

The grouped UFL assembly path uses `dealii.assembly._integration_rules`
to select a prescription for each group of the bound forms.
`BoundForm.prepare_groups()` shares one snapshot of each form's operands
across its groups. `dealii.assembly._native_integral_batches` packs prepared
groups that share a rule and integration kind. Each entry carries the form
index, optional boundary ID and pointwise kernel.
[`IntegralBatch`](../runtime/cpp/kernel/integral_batch.h) resolves its rule
against the active cell or exterior face and passes each matching group
tensor to the caller's accumulation callback. The point samples, basis
values and physical weights share the evaluator's quadrature order.

`LocalAssembler.assemble_workstream` takes a compiled rank-(2, 1) pair and
closed constraints for its exact DoF layout and mapping. Keep Python's GIL
on the calling thread from native validation through the join. The mesh,
layouts and mapping are read-only during that interval. Native workers use
private `GlobalCellIntegrals` scratch and read immutable kernel and coefficient
snapshots. They never acquire the GIL or call Python. Each active cell's copy
data contains its summed volume and exterior contributions and native DoF
indices. A serial copier scatters into a private system with the supplied
constraints. Record worker and copier errors in the native loop and propagate
them after the join. Publish the completed system only after validation.
