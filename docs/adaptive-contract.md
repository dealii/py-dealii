# Proposed adaptive runtime contract

[Component contracts](contracts.md) · [M6 work packages](work-packages.md#m6-adaptive-step-6-and-the-manual) · [M6 tracker](https://github.com/dealii/py-dealii/issues/11)

This contract coordinates implementation of the serial, two-dimensional deal.II
step-6 example. The table covers implemented grid operations and proposed M6
extensions. The [triangulation ownership decision](https://github.com/dealii/py-dealii/issues/48)
applies to the quadrilateral and triangular paths. See
[triangular adaptation](triangle-amr.md) for the verified operations and
the upstream coarsening limitation.

## Public surface

In the signatures below, `d` is the package `dealii`. `Triangulation` is the
public grid owner and `GridGenerator` populates it. Space traversal validates
the space before delegating to `V.dof_handler`.

| Object | Surface |
| --- | --- |
| Triangulation | `tria = d.Triangulation()`, `tria.ufl_domain()`, `tria.get_default_mapping()`, `tria.n_active_cells()` and `tria.refine_global(steps)`. Use `tria.active_cells()` or `tria.cells()` for geometric traversal. |
| Grid generation and adaptation | `d.GridGenerator.subdivided_hyper_rectangle(tria, repetitions, p1, p2, *, colorize=False)` for quadrilaterals, `d.GridGenerator.hyper_ball(tria, center=(0., 0.), radius=1.)`, `tria.prepare_coarsening_and_refinement()` and `tria.execute_coarsening_and_refinement()`. |
| Triangulation cell | Properties `id`, `level`, `active_cell_index`, `center`, `vertices`, `diameter`, `measure`, `material_id`, `has_children`, `refine_flag`, `coarsen_flag`; methods `children()`, `faces()`, `face(f)`, `neighbor(f)`, `neighbor_is_coarser(f)`, `neighbor_face_no(f)`, `neighbor_of_coarser_neighbor(f)`, `neighbor_child_on_subface(f, s)`, `set_refine_flag()`, `clear_refine_flag()`, `set_coarsen_flag()`, `clear_coarsen_flag()`. |
| Triangulation face | Properties `center`, `at_boundary`, `n_children` and `boundary_id` on boundary faces. |
| Space and DoF handler | `d.FunctionSpace(tria, "Lagrange", degree)` with explicit `"Q"` for quadrilaterals and `"P"` for triangles. `d.FunctionSpace(tria, fe, dh)` uses a handler already distributed with `fe`. `d.VectorFunctionSpace(tria, "Q", degree, *, components=None)` constructs a repeated scalar Q space. `V.triangulation is dh.triangulation is tria`. Use `V.active_cells()`, `dh.active_cells()`, `dh.cells()`, existing `dh.n_dofs()` and `dh.distribute_dofs(fe)`. |
| DoF cell | The geometric cell interface and, on active cells, property `dof_indices` and method `get_dof_values(u)`. |
| Evaluators | `d.FEValues(V, quadrature, *, flags=...)` or `d.FEValues(mapping, element, quadrature, *, flags=...)`. The same constructors apply to `d.FEFaceValues` and `d.FESubfaceValues`. Use `reinit(cell)`, `reinit(cell, face_no)` or `reinit(coarse_cell, face_no, subface_no)`, respectively. |
| Cell evaluator data | Properties `quadrature_points`, `JxW`, `shape_values`, `shape_gradients` and opt-in `shape_hessians`; methods `quadrature_point_indices()`, `dof_indices()`, `quadrature_point(q)`, `shape_value(i, q)`, `shape_grad(i, q)`, `get_function_values(u)` and `get_function_gradients(u)`. Vector scalar accessors require a component index after `q`. |
| Face and subface data | Same shapes and field samples as the volume evaluator, plus `normal_vectors`. Use outward unit normals for the cell passed to `reinit`. See [face and subface evaluation](reference/python.md#face-and-subface-evaluation) for neighbor traversal and point matching. |
| Constrained assembly | `builder = d.SystemAssembler(V, bcs=())`, `builder.add(cell, A, b)`, and `system = builder.finalize()`. The returned `AssembledSystem` exposes `matrix`, `rhs`, `constraints` and supports `A, b = system`. |
| Raw local UFL assembly | `d.LocalAssembler(form, *, mapping=None, quadrature=None, cache_dir=None, compiler="c++")` or `d.LocalAssembler(a, L, *, mapping=None, quadrature=None, cache_dir=None, compiler="c++")`. `local.assemble(cell)` yields a scalar, vector, matrix or matrix/vector pair according to form rank. |
| Solve | `d.solve(system, u, *, backend="umfpack", ...)` adds an assembled-system entry point; retain `d.solve(a == L, u, bcs=(), ...)` and `d.solve(R == 0, u, ...)`. The planned linear controls for CG are `backend="cg", preconditioner="ssor", omega=1.2, rtol=1e-6, atol=0.0, max_iterations=1000`. |
| Cell data and marking | `d.CellData(tria, values=None)`; `len(eta)`, array conversion and `eta[cell]` or `eta[index]` reads and writes. `d.GridRefinement.refine_and_coarsen_fixed_number(tria, eta, *, refine_fraction, coarsen_fraction)` and `refine_and_coarsen_fixed_fraction` with the same arguments. |
| Estimation | `d.KellyErrorEstimator.estimate(u, *, mapping=None, quadrature=None)` returns `CellData`. The default is `QGauss(degree + 1)` on faces. |
| Transfer | `transfer = d.SolutionTransfer(u)`, `transfer.prepare()`, `transfer.interpolate(V_new, *, bcs=())`. Uses the retained handler across one prepared adaptation. |
| Output | `d.write_vtu(path, **fields)` for named `Function` and `CellData` fields on one current mesh, using a compatible layout for all functions. |

An empty triangulation requires population before UFL domain or default
mapping lookup. A populated triangulation supplies one stable private UFL
mesh that retains the triangulation. Use `ufl.SpatialCoordinate(tria)` and
`ufl.dx(domain=tria)`. The default mapping comes from the actual native
reference cell. Global variational assembly selects the simplex or tensor-cell
quadrature and accepts a compatible per-operation mapping. The adaptive
evaluators and local paths use the same geometry contract.

Traversal is lazy. Each traversal has an independent cursor, and each yielded
handle keeps its owner alive. `cells()` includes inactive parents.
Both traversals follow the actual cell and face ranges on triangular and
quadrilateral grids. `cell.id` is the deal.II `CellId::to_string()` representation. Use it to compare
cells by name within a mesh or a controlled replay. The zero-based
`active_cell_index` addresses the current active-cell array and is defined only
on active cells. `neighbor(f)` returns `None` on boundary faces,
`neighbor_is_coarser(f)` returns `False` there and subface traversal requires
a finer neighbor on the given face. Interior faces have no public
`boundary_id`. Assign `face.boundary_id` or call `face.set_boundary_id(id)`
for a boundary face. See [boundary marking](reference/python.md#boundary-ids)
for all-level traversal and trace snapshot semantics. Refinement flags are
readable and editable on active cells. A cell cannot
carry both flags. Traversals, cells and faces require the triangulation generation
in which they were created. Create a fresh traversal after refinement.

For example, mark the cells on the left half of a square for refinement:

```python
import dealii as d

tria = d.Triangulation()
d.GridGenerator.subdivided_hyper_rectangle(tria, [2, 2], (0., 0.), (1., 1.))
for cell in tria.active_cells():
    if cell.center[0] < 0.5:
        cell.set_refine_flag()
```

Marking records a choice on the current cell. It preserves geometry, DoF
layouts and cell handles until adaptation changes the grid.

## Owners, generations and mutation

Arrows point from a dependent to owners it retains. A snapshot of evaluation
data owns its memory separately.

```text
Triangulation ←──→ private UFL domain
FunctionSpace ──→ Triangulation and DoFHandler
DoFHandler ──→ Triangulation and finite element
TriangulationCell / face / geometric iterator ──→ Triangulation
DoFCell / DoF iterator ──→ DoFHandler
Function ──→ FunctionSpace
FEValues / face / subface evaluator ──→ Mapping, finite element, bound cell on reinit
SystemAssembler / AssembledSystem ──→ FunctionSpace and constraint/sparse storage
LocalAssembler ──→ bound forms, kernel, spaces and numerical operands
Kelly estimate ──→ Function snapshot and FunctionSpace during evaluation
CellData (including Kelly result) ──→ Triangulation
SolutionTransfer ──→ source FunctionSpace, DoFHandler, element, prepared vectors
```

All live access checks the identity of the native triangulation and its
generation before advancing or dereferencing. DoF-aware access additionally
checks handler identity and layout generation. Equal counts, element families,
CellIds or generation numbers from different owners cannot establish
compatibility. Evaluators created from an explicit mapping and element bind to
the current cell on reinit. Evaluators created from a space also check that
space's layout. Field access requires a DoF cell whose handler and layout match
the field. The checked geometric view of a DoF cell shares the implementation
used by triangulation cells.

| Operation | Affected state |
| --- | --- |
| Generate, refine globally with positive steps, execute local adaptation | Advance the triangulation generation before native topology mutation can invalidate a handle. Once native execution starts, invalidate conservatively even if it leaves the active-cell count unchanged or throws. |
| Distribute DoFs | Advance the handler's layout generation before replacing its layout. Geometric traversal and cell data from the same triangulation generation stay usable. The handler itself persists and needs redistribution after topology changes. |
| Assign boundary or material metadata, where supported | Leave geometry and DoF generations intact. Invalidate or rebuild dependent boundary constraints, sparsity or material-derived data that consumed the previous tags. |
| Set/clear flags, mark or prepare adaptation | Change marking or preparation state. Existing geometry, layouts and field values remain usable. Preparation may adjust flags for mesh regularity and sibling coarsening. Editing flags after preparation invalidates that preparation, including any associated transfer. |
| Edit or assign a field or constant | Advance the operand's value revision on success without changing its UFL identity, topology, layout or compiled kernel. Refresh cached samples that consumed the old revision. |

`GridGenerator.hyper_ball` populates an empty triangulation. Its boundary ID
is zero and its spherical boundary manifold places newly refined boundary
vertices on the circle. The default linear integration mapping still uses
straight cell edges.

Call `execute_coarsening_and_refinement()` directly for a marked
quadrilateral grid.
deal.II smooths the flags and coarsens only complete groups of siblings
that satisfy its mesh regularity rules. To inspect the smoothed flags first,
call `prepare_coarsening_and_refinement()`. It returns whether preparation
changed any flags and leaves existing topology and DoF layouts usable.
Execution prepares the current flags again. If you edit flags after preparing
data for transfer, prepare that transfer again before execution.
An execution with no effective flags still advances the mesh generation.
Rebuild function spaces before assembling or solving again. A retained
DoF handler can be redistributed and passed to a new space.

Use `ValueError` for foreign, stale or incompatible mesh and layout inputs,
invalid shapes, inaccessible interior boundary IDs and inactive-cell
operations. Use `IndexError` for out-of-range indices and `RuntimeError` for
missing update flags, reads before evaluator reinit, invalid lifecycle
transitions and conflicting native reads and writes. Check these conditions in
Release builds before reaching deal.II. An iterator's normal exhaustion raises
`StopIteration`.

Native code that releases the interpreter lock retains every owner and holds a
read guard for as long as it uses shared geometry, layout, metadata or vector
storage. Mutations of guarded storage fail while a reader is active and
reads fail during a conflicting edit. Access to an independently owned field
snapshot is safe after the guard is released. Take coherent snapshots at the
documented pass boundary or refresh on operand revision changes. In particular,
gathering one cell must not copy the full global vector per call.

## Arrays and flags

Return real evaluation data in `float64`, with quadrature first and native
deal.II local DoF order. Use zero-based indices throughout, including native
face and subface order. Points and derivatives are physical, and `JxW`
includes the mapping Jacobian and quadrature weight. Here `q` is the number of
quadrature points, `i` and `j` count local DoFs, `c` counts field components,
and `s` is the physical space dimension.

| Quantity | Scalar shape | Vector shape |
| --- | --- | --- |
| Points and outward normals | `(q, s)` | `(q, s)` |
| Full weights | `(q,)` | `(q,)` |
| Shape values | `(q, i)` | `(q, i, c)` |
| Shape gradients | `(q, i, s)` | `(q, i, c, s)` |
| Shape Hessians | `(q, i, s, s)` | `(q, i, c, s, s)` |
| Field values | `(q,)` | `(q, c)` |
| Field gradients | `(q, s)` | `(q, c, s)` |
| Gathered DoF values | `(i,)` | `(i,)`, with components interleaved as defined by the element |
| Local RHS and matrix | `(i,)` and `(i, j)` | Same, with component DoFs in native order |

The default flags are `d.update_values | d.update_gradients |
d.update_quadrature_points | d.update_JxW_values`, plus
`d.update_normal_vectors` for faces and subfaces. Explicit flags may request
a subset or include `d.update_hessians`. Face and subface rules are
one-dimensional. A geometric cell is sufficient for geometry and basis
values. Only a DoF cell can provide discrete field samples.

Evaluation arrays and gathers are independently owned, read-only snapshots.
Their contents survive reinit, owner destruction and mesh changes. DoF
indices use a native-width integer type and are also independent snapshots.
Local tensors are independent writable buffers, with test rows and trial
columns. `SystemAssembler.add` accepts finite real numeric arrays of the
documented shapes, including strided arrays converted to contiguous doubles
before native scatter.

`CellData` is generation-bound storage. Array conversion returns an independent
snapshot. A request requiring `copy=False` raises when ownership cannot be
preserved. Native Kelly indicators may use deal.II's float storage through
marking so that promoting to double for Python consumers preserves the observed
native precision and marking outcomes.

## Assembly and one adaptive cycle

All assembly paths use the same local order, numerical quadrature and
[constraint lifting](contracts.md#4-numerical-runtime). For a supplied
`AssembledSystem`, `solve` rejects assembly options such as boundary conditions,
quadrature and a variational tangent. The solve checks provenance, reconstructs
constraints once, and publishes values to `u` only after a successful linear
solve. Solver failures keep the existing `LinearSolveError.report` interface.

The builder retains its sparse pattern with the matrix, combines hanging and
Dirichlet constraints, and uses joint local matrix/RHS scatter. Repeated
successful additions intentionally accumulate. Validate every contribution
before mutating the system. If native scatter fails after touching state,
discard the builder's partial system. Finalize once and reject subsequent
additions. Local UFL assembly reuses the compiled form, observes field and
constant revisions, and returns unconstrained contributions. Global UFL
assembly keeps its native traversal.

In these proposed snippets `mode` selects one of the four comparable paths.
The strict comparison evaluates the jump at each integration point.

```python
import numpy as np
import ufl
import dealii as d

tria = d.Triangulation()
d.GridGenerator.hyper_ball(tria)
tria.refine_global(1)
V = d.FunctionSpace(tria, "Q", 2)
u = d.Function(V)
bc = d.DirichletBC(V, 0.0, 0)
rule = d.QGauss(3)

p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
x = ufl.SpatialCoordinate(tria)
k = ufl.conditional(ufl.lt(ufl.dot(x, x), 0.25), 20.0, 1.0)
a = k * ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
L = v * ufl.dx

if mode == "global-ufl":
    system = d.assemble_system(a, L, [bc], quadrature=rule)
else:
    builder = d.SystemAssembler(V, bcs=[bc])
    if mode == "local-ufl":
        local = d.LocalAssembler(a, L, quadrature=rule)
        for cell in V.active_cells():
            A, b = local.assemble(cell)
            builder.add(cell, A, b)
    else:
        fe = d.FEValues(V, rule)
        n = V.finite_element.n_dofs_per_cell()
        A, b = np.zeros((n, n)), np.zeros(n)
        for cell in V.active_cells():
            fe.reinit(cell)
            if mode == "loops":
                A.fill(0.0)
                b.fill(0.0)
                weights = fe.JxW
                for q in fe.quadrature_point_indices():
                    point = fe.quadrature_point(q)
                    kq = 20.0 if np.dot(point, point) < 0.25 else 1.0
                    for i in fe.dof_indices():
                        b[i] += fe.shape_value(i, q) * weights[q]
                        for j in fe.dof_indices():
                            A[i, j] += kq * weights[q] * np.dot(
                                fe.shape_grad(i, q), fe.shape_grad(j, q)
                            )
            else:  # mode == "numpy"
                points, weights = fe.quadrature_points, fe.JxW
                kq = np.where((points * points).sum(axis=1) < 0.25, 20.0, 1.0)
                g = fe.shape_gradients
                A = np.einsum("qid,qjd,q->ij", g, g, kq * weights)
                b = fe.shape_values.T @ weights
            builder.add(cell, A, b)
    system = builder.finalize()

report = d.solve(system, u, backend="cg", preconditioner="ssor",
                 omega=1.2, rtol=1e-6, atol=0.0, max_iterations=1000)
```

On the first seven of eight solves, estimate on the constraint-distributed
field, save output before adaptation, and mark on the same active mesh. The
tutorial uses native Kelly with an empty Neumann map, default weighting and
no diffusion coefficient, followed by fixed-number marking with fractions
0.30 and 0.03. Fixed-fraction marking instead targets a fraction of the
accumulated indicator. Coarsening additionally requires eligible siblings and
mesh regularity. Users can inspect and edit flags between marking and execution.

```python
eta = d.KellyErrorEstimator.estimate(u, quadrature=rule)
d.write_vtu(f"solution-{cycle}.vtu", solution=u, error=eta)
d.GridRefinement.refine_and_coarsen_fixed_number(
    tria, eta, refine_fraction=0.30, coarsen_fraction=0.03
)
tria.execute_coarsening_and_refinement()
V_next = d.FunctionSpace(tria, "Q", 2)
u_next = d.Function(V_next)
```

After execution the triangulation, its UFL domain, the finite element and
the retained handler survive. An evaluator's saved
arrays survive. Old cells, iterators, cell data, constraints, assembled
systems, bound runtime operands and old fields cannot be used against the
changed mesh. The old space remains stale even after the retained handler is
redistributed. Rebuild the boundary condition, forms and evaluators for
`V_next` on every cycle. Skip adaptation after the final solve.

## Optional solution transfer

The tutorial solves from scratch each cycle. For callers transferring a field,
use exactly one matching preparation, adaptation and redistribution of the
same handler and element. Prepare snapshots the source values. Interpolation
rebuilds hanging constraints and applies optional Dirichlet conditions that
belong to the new space. Coarsening can discard finer detail.

```python
# Mark cells on the current mesh before preparation.
element, dh = V.finite_element, V.dof_handler
transfer = d.SolutionTransfer(u)
tria.prepare_coarsening_and_refinement()
transfer.prepare()
tria.execute_coarsening_and_refinement()
dh.distribute_dofs(element)
V_next = d.FunctionSpace(tria, element, dh)
bc_next = d.DirichletBC(V_next, 0.0, 0)
u_next = transfer.interpolate(V_next, bcs=[bc_next])
```

The transfer goes from created to prepared, then to the matching post-mesh
layout, and is consumed when native interpolation starts. Require the exact source
identity and generations, the matching executed preparation and one subsequent
DoF distribution. A replacement handler, skipped or unrelated generation,
changed flags after prepare, failed native adaptation or repeat interpolation
cannot satisfy this sequence. The serial native implementation keeps its
prepared data without attaching callbacks to the mesh. This permits dropping
one prepared transfer while continuing with another on the same adaptation.
See the [Python reference](reference/python.md#solution-transfer) for the
runnable example and supported elements.

## Extension registration

Keep one `NB_MODULE(_native, module)` in
[`pairs/module.cc`](../runtime/cpp/pairs/module.cc).
Use small feature-owned registration functions following the existing
`register_assembly_2_2(module)` pattern. A translation unit extending an existing
class can accept the registered `nb::class_` handle. Register prerequisite
types before extensions and list new sources in
[`runtime/CMakeLists.txt`](../runtime/CMakeLists.txt). Each feature registers
its working types, with no placeholder exports.

Add Python adapters to their relevant runtime modules and re-export their
public names from [`dealii/__init__.py`](../runtime/python/dealii/__init__.py).
For native-only public types, including `TriangulationCell` and
`TriangulationFace`, use the existing lazy `__getattr__` pattern. Keep a plain
`import dealii` free of native extension loading. The standalone
`dealii_ufl` distribution retains its separate installation and imports.

## Deferred

- MPI triangulations, distributed vectors, parallel constraints and solvers.
- hp-adaptation and multiple active finite elements.
- Three-dimensional runtime support.
- Compiler support for facet integrals and forms using `ds` or `dS`. Native face evaluation remains in M6.
