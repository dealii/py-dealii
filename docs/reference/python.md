# Python API

Import the runtime as `import dealii as d`. The real-double serial runtime
supports scalar P1/P2 on triangles and positive-degree FE_Q tensor elements on the grids
listed under [Dimension contexts](#dimension-contexts). Vector Q spaces
use repeated scalar elements with Cartesian components. See the [installation guide](../installation.md)
for dependency requirements and the [Poisson](../tutorials/poisson.md) and
[hyperelastic](../tutorials/hyperelastic.md) tutorials for complete programs.

## Dimension contexts

```text wrap
d.Dimensions(dim, spacedim=None)
```

`dim` is the topological dimension and `spacedim` is the physical coordinate
dimension. The second argument defaults to `dim`. The two properties are
read-only and contexts compare by pair. Use `d.Dimensions(2)` for the
same numerical operations available on the module. For example, use
`s.Triangulation()`, `s.GridGenerator`, `s.FunctionSpace` and `s.solve`
with `s = d.Dimensions(2)`. A quadrature descriptor such as `d.QGauss(3)`
can be shared across contexts.

The runtime includes all six pairs satisfying `1 <= dim <= spacedim <= 3`.
Calls requiring an unavailable operation raise `NotImplementedError`. A mismatched operand's
dimensions raise `ValueError` with the expected and actual pair. See the
[dimension contract](../dimensions-contract.md) for the shapes and the
[capability matrix](../development-status.md#dimension-capabilities) for tested operations.

## Parameter files

`ParameterHandler` stores typed configuration validated by native deal.II
`Patterns`. Declare defaults and optional descriptions before reading a
file. Subsection contexts scope declarations and single-entry reads and
writes. Dictionary import and export use the whole configuration tree.

```python
import dealii as d

parameters = d.ParameterHandler()
parameters.declare("Finite element degree", 2, d.Patterns.Integer(1, 8))
parameters.declare("Number of energy groups", 2, d.Patterns.Integer(1, 8))
parameters.declare("Power iteration tolerance", 1e-12, d.Patterns.Double(0, 1))
parameters.declare("Refinement cycles", 5, d.Patterns.Integer(0, 12))

parameters.parse("project.prm")
settings = parameters.to_dict()
```

The four declarations match the [step-28 parameter file](https://github.com/dealii/dealii/blob/v9.8.0/examples/step-28/project.prm).
`parse` retains values for omitted entries. Its optional `overrides` mapping
is applied after the file. An unknown entry, a type mismatch or a value
outside its declared pattern leaves the previous configuration intact.
Use `format()` to obtain native `.prm` text and `write(path)` to save it.

## Triangulation and function spaces

```text wrap
d.Triangulation()
d.Triangulation.active_cells(self)
d.Triangulation.cells(self)
d.Triangulation.n_levels(self)
d.Triangulation.mark_boundary(self, predicate, *, boundary_id)
d.GridGenerator.subdivided_hyper_rectangle(tria, repetitions, p1, p2, *, colorize=False)
d.GridGenerator.subdivided_hyper_rectangle_with_simplices(tria, repetitions, p1, p2, *, colorize=False)
d.GridGenerator.hyper_ball(tria, center=(0.0, 0.0), radius=1.0)
d.GridGenerator.hyper_cube(tria, left=0.0, right=1.0, *, colorize=False)
d.GridGenerator.hyper_shell(tria, center, inner_radius, outer_radius, n_cells=0, *, colorize=False)
d.DoFHandler(triangulation)
d.DoFHandler.active_cells(self)
d.DoFHandler.cells(self, level=None)
d.DoFHandler.n_dofs(self, level=None)
d.DoFHandler.distribute_mg_dofs(self)
d.FunctionSpace(triangulation, element, degree_or_handler)
d.FunctionSpace.active_cells(self)
d.FunctionSpace.levels(self)
d.VectorFunctionSpace(triangulation, family, degree, *, components=None)
d.TensorFunctionSpace(triangulation, family, degree, *, shape=None)
```

Create a `Triangulation` and populate it with `GridGenerator` or `GridIn`.
For a rectangular domain, `repetitions` gives the cell counts along each axis and
`p1` and `p2` give the lower and upper corners. Set `colorize=True` to
assign different boundary IDs by side. The simplex variant splits each
rectangle into two triangles. The [Poisson example](../tutorials/poisson.md)
builds a unit square this way. For UFL coordinates, pass
`tria.ufl_domain()` to `ufl.SpatialCoordinate`. The triangulation chooses the
default linear geometry mapping, available through `tria.get_default_mapping()`.

`hyper_cube` creates one square cell from finite scalar bounds with
`left < right`. `hyper_shell` creates a 2D quadrilateral annulus with
`0 < inner_radius < outer_radius`. Pass its center as a finite real sequence
or a one-dimensional NumPy array of length `tria.spacedim`. The generator
copies the coordinates and attaches a spherical manifold so refinement places
new boundary vertices on the two circles. With `n_cells=0`, deal.II chooses
the circumferential cell count. Specify an integer of at least three for an
explicit count. `colorize=True` labels the inner and outer boundaries 0 and 1.
Both generators require an empty triangulation and reject invalid geometry
and counts before population.

For `s = d.Dimensions(1, 2)` or `s = d.Dimensions(1, 3)`, use
`s.GridGenerator.line_segment(tria, start, end)` on an empty triangulation.
Pass distinct endpoints with `s.spacedim` finite coordinates. Boundary IDs
0 and 1 follow `start` and `end`. See the
[embedded interval examples](../dimensions-contract.md#embedded-interval-reactiondiffusion).

For `s = d.Dimensions(2, 3)`, use
`s.GridGenerator.parallelogram(tria, origin, edge_u, edge_v)` to create one
flat surface cell from a three-dimensional origin and two independent edge vectors.
`s.GridGenerator.hyper_sphere(tria, center=(0.0, 0.0, 0.0), radius=1.0)`
creates a closed quadrilateral surface. Both take an empty triangulation.
The sphere generator attaches a spherical manifold so global refinement
places new vertices on the sphere. The default mapping uses bilinear cells
between those vertices. See the [surface example](../dimensions-contract.md#surface-reactiondiffusion).

`FunctionSpace(tria, "Lagrange", degree)` selects P on triangles and Q on
quadrilaterals. Use `"P"` or `"Q"` to require one family. For example,
`FunctionSpace(tria, "Q", 5)` uses the native degree-five tensor-product
element. The explicit `FE_Q(5)` and convenience paths accept the same
positive integer degree. The explicit form
`FunctionSpace(tria, fe, dh)` retains an already distributed handler and the
element it was distributed with. On quadrilaterals,
`VectorFunctionSpace(tria, "Q", degree)` or `"Lagrange"` uses the physical
dimension for the component count. Set `components=1` for a singleton vector
with UFL shape `(1,)`. Use the actual space in UFL arguments
and fields. `V.triangulation`, `V.n_dofs`, `V.dof_handler` and
`V.finite_element` expose the runtime layout.

On tensor-product cells, `VectorFunctionSpace(tria, "DG", degree)` builds
independent discontinuous component bases. Use
`TensorFunctionSpace(tria, "DG", degree, shape=(rows, columns))` for a
rank-two UFL field. The default tensor extents are both `tria.spacedim`.
The native component index is `row * columns + column`. DoF numbering
remains independent of this value ordering. Planar DG forms can use these
spaces for trial, test and discrete coefficient fields on `dx`, `ds` and `dS`.

Automatic polynomial quadrature uses the degree of the bound space. A
cached pointwise kernel can be shared by forms with the same arithmetic
and slot layout. Each assembly still evaluates the basis and quadrature for
its own space.

The mapping, finite element and geometric handle types below are lazy native exports.
Importing `dealii` loads the Python module, while requesting one of these
symbols loads `dealii._native`.

```text wrap
d.TriangulationCell
d.TriangulationFace
d.TriangulationFace.set_boundary_id(boundary_id)
d.DoFCell
d.Mapping
d.MappingQ(degree)
d.MappingQCache(degree)
d.MappingQCache.initialize(self, mapping, triangulation)
d.MappingQ1()
d.FE_Q(degree)
d.FE_RaviartThomas(order)
d.FE_SimplexP(degree)
d.FE_SimplexDGP(degree)
d.FESystem(base_element, multiplicity)
d.FE_Q(degree) ** multiplicity
d.FESystem(base_element, multiplicity, other_element, other_multiplicity, ...)
```

`Mapping` is the native mapping base type. `MappingQ(degree)` supplies a
tensor-product polynomial geometry map with a positive integer `degree`.
On planar quadrilaterals pass it explicitly to
`FEValues(V, rule, mapping=mapping)` or `FEFaceValues(V, rule, mapping=mapping)`
to sample manifold geometry independently of the field degree. The evaluator
retains the mapping. The triangulation still selects its default map
independently, and `MappingQ1()` remains the degree-one constructor.
See [UFL assembly](#quadrature-constraints-and-assembly) for curved geometry integrals.

On planar quadrilaterals, `d.FunctionSpace(tria, "RT", order)` uses
`d.FE_RaviartThomas(order)` for orders 0 and 1. The constructor also works
in `d.Dimensions(2, 2)`. To build the space explicitly, distribute the
element on a `DoFHandler` for the same mesh and pass both to
`d.FunctionSpace(tria, element, handler)`.

The native `element.order` uses the deal.II Raviart–Thomas index. The
native `element.degree` and the UFL superdegree equal `order + 1`.
The UFL subdegree equals `order`. The element has two physical
components, H(div) continuity, and the contravariant Piola pullback.
The native element owns the coupled vector basis and local face
orientation. Its DoFs encode flux moments, so support-point extraction
and nodal Dirichlet interpolation are unavailable. Use cell and face
evaluators for manual numerical integration. Symbolic RT variational
assembly requires the separate H(div) kernel support.

`FE_SimplexP` creates a scalar P1
or P2 triangle element handle. With the explicit space construction path, distribute the selected element with `dh.distribute_dofs(fe)` and
inspect the layout with `dh.n_dofs()`. The handler and space retain the same
triangulation. The space checks the identity of the triangulation and the
element the handler was distributed with.

On planar triangles, `FunctionSpace(triangulation, "DG", degree)` and
`"Discontinuous Lagrange"` select `FE_SimplexDGP` of degree 0 through 3.
The explicit `"DGQ"` family selects tensor-product cells. You can also
distribute `FE_SimplexDGP(degree)` explicitly and pass that element and handler
to `FunctionSpace`. Triangle DG uses the default linear simplex mapping and
keeps neighboring cell DoFs independent, including at coincident trace
points. Its scalar UFL element uses L² with the identity pullback.
Cell and exterior facet evaluators and assembly select quadrature for the
reference cell or face. DataOut preserves separate triangle patches for degrees 0
through 2. Cubic simplex VTU, adaptive triangular coarsening, and
tensor-product operator kernels for these elements are unavailable.

Power is equivalent to repeating a single FE_Q base with the two-argument
`FESystem` constructor. A single `FE_DGQ` base with a multiplicity creates
a homogeneous discontinuous system. For multiple FE_Q bases, supply consecutive pairs with
positive integer multiplicities. deal.II copies each base, retains the
supplied order and assigns components in that order. For example,
`d.FESystem(d.FE_Q(2), 2, d.FE_Q(1), 1)` has three components and 22 local
DoFs on a quadrilateral. Its read-only `base_elements` property gives the
ordered `(degree, multiplicity)` pairs, and `system_to_component_index(i)`
returns the native `(component, component_local_index)` pair for local DoF
`i`. The same constructors work in explicit `Dimensions` contexts and all
bases must belong to that context.

`is_mixed` identifies systems that combine different FE_Q degrees. You can
distribute these elements with `DoFHandler` and inspect their native DoF
layout. `FunctionSpace` and the cell, face and subface evaluators explicitly
reject mixed elements. Mixed UFL spaces, per-subspace boundary conditions,
block operators and mixed solvers remain outside this interface.

Use `MappingQCache` to reuse physical support points for repeated geometric
evaluations on one planar quadrilateral triangulation. Initialize it with a
`MappingQ` of the same degree. Pass the cache wherever a checked explicit
mapping is accepted for that mesh.

```python
mapping = d.MappingQ(3)
cache = d.MappingQCache(3)
cache.initialize(mapping, V.triangulation)
values = d.FEValues(V, d.QGauss(4), mapping=cache)
```

The cache retains the source mapping and triangulation and stores support
points on all mesh levels. Memory grows with the number of cells and with the
number of polynomial support points per cell. Initialize the cache after
refinement, coarsening or changing manifolds. Then reinitialize existing
evaluators on a current cell before reading their samples. A layout invalidated
by adaptation requires a new evaluator and DoF layout.

The triangulation supplies `n_active_cells()`, `boundary_ids()` and
`refine_global(steps)`, and its `dim`, `spacedim` and `generation`
properties are read-only. `tria.active_cells()` and `tria.cells()` return
restartable traversals of `TriangulationCell` handles. `cells()` includes
inactive parents. These traversals and `DoFHandler.active_cells()` and
`DoFHandler.cells()` are available for planar and hexahedral grids. A cell's
`dim` and `spacedim` identify its context. In the planar runtime, a cell's
`faces()` returns its `TriangulationFace` handles in local order. See the
[adaptive contract](../adaptive-contract.md#public-surface) for neighbor
queries and a refinement-flag example.

Use `V.active_cells()` to traverse the current DoF layout. A `DoFCell` has the
geometric interface of a `TriangulationCell`. `cell.triangulation_cell()`
converts it to a geometric handle, which stays usable after redistribution
or renumbering if the mesh generation is unchanged. Geometric traversal
through neighbors, children or faces returns geometric handles.

`cell.dof_indices` is an owned NumPy array in deal.II's local DoF order,
including the element's component interleaving. `cell.get_dof_values(u)`
returns an owned vector in the same order and accesses only the cell's DoFs.
The field must use this handler and the current layout. Both accesses
require an active cell. DoF redistribution and renumbering invalidate old
DoF cells and traversals.

### Hyper-L meshes and active refinement levels

`d.GridGenerator.hyper_L(tria, left=-1.0, right=1.0, *, colorize=False)`
fills an empty planar triangulation with the native three-cell L mesh.
The square is `[left, right]²` with its upper-right quadrant removed.
Set `colorize=True` to use the native boundary IDs, starting with zero
on the left boundary. The ordinary quadrilateral mapping applies.

Use `tria.active_cells_on_level(level)` for a restartable range containing
only active leaves at the given level. An existing level can have no
active cells. Validate optional levels against `tria.n_levels()` and
rebuild ranges and handles after mesh adaptation. Multigrid cells are
available through the separate DoF handler level API.

The level filter can be applied after native marking and before mesh
preparation. Here `indicator` contains one value per current active cell.

```python
d.GridRefinement.refine_and_coarsen_fixed_fraction(
    tria, indicator, refine_fraction=0.6, coarsen_fraction=0.4,
)
if tria.n_levels() > 6:
    for cell in tria.active_cells_on_level(6):
        cell.clear_refine_flag()
if tria.n_levels() > 2:
    for cell in tria.active_cells_on_level(2):
        cell.clear_coarsen_flag()
tria.prepare_coarsening_and_refinement()
tria.execute_coarsening_and_refinement()
```

### Multigrid level DoFs

For a planar scalar `FE_Q(1)` space on a serial quadrilateral mesh, call
`V.dof_handler.distribute_mg_dofs()` after distributing the active DoFs. The
mesh exposes the number of levels through `tria.n_levels()`. Each level has
its own numbering in `[0, dh.n_dofs(level))` and `dh.cells(level)` traverses
its cells, including parents that have been refined. The view from
`V.levels()[level]` exposes `level`, `n_dofs()` and a restartable `cells()`.

```python
tria = d.Triangulation()
d.GridGenerator.hyper_ball(tria)
tria.refine_global(2)
V = d.FunctionSpace(tria, "Q", 1)
V.dof_handler.distribute_mg_dofs()
assert [level.n_dofs() for level in V.levels()] == [8, 25, 89]

fe = d.FEValues(V, d.QGauss(2))
for level in V.levels():
    for cell in level.cells():
        indices = cell.dof_indices
        fe.reinit(cell)
        gradients = fe.shape_gradients
```

A `DoFLevelCell` provides geometry and both `dof_indices` and
`get_mg_dof_indices()`, which return the cell's level-local indices in basis
order. Volume `FEValues` accepts these cells for geometry and basis
quantities. Evaluating an active `Function` on a level cell raises an error.
Redistributing level DoFs invalidates existing level views, traversals, cells
and evaluator state. Any mesh or active layout change requires refreshing
the level numbering. A level-only redistribution preserves active DoF
indices and existing fields.

### Multigrid correction constraints and patterns

After distributing the active and level DoFs of a serial planar scalar Q1
space, use `MGConstrainedDoFs` to collect the refinement edges and the
homogeneous Dirichlet boundaries of each level.

```python
dh = V.dof_handler
dh.distribute_mg_dofs()
mg_constraints = d.MGConstrainedDoFs()
mg_constraints.initialize(dh)
mg_constraints.make_zero_boundary_constraints(dh, {0})

level = 1  # Use an existing mesh level.
size = dh.n_dofs(level)
level_pattern = d.DynamicSparsityPattern(size, size)
interface_pattern = d.DynamicSparsityPattern(size, size)
d.MGTools.make_sparsity_pattern(dh, level_pattern, level)
d.MGTools.make_interface_sparsity_pattern(dh, mg_constraints, interface_pattern, level)
level_constraints = mg_constraints.level_constraints(level)
```

`get_boundary_indices(level)` and `get_refinement_edge_indices(level)`
return owned `IndexSet` snapshots sized to the level DoF count. Call
`indices.validate_for(dh, level=level)` before using them with a handler.
`is_interface_matrix_entry(level, i, j)` follows the native directed
refinement-edge row to interior column test and excludes selected
Dirichlet indices. The patterns use the same orientation as
[deal.II step-16](https://github.com/dealii/dealii/blob/v9.8.0/examples/step-16/step-16.cc).
Compress a filled dynamic pattern with `SparsityPattern.copy_from`.

`level_constraints(level)` returns a closed affine snapshot with zero
lines on the union of those boundary and edge indices. Distributing this
snapshot over a sequence uses the level's numbering. An active solution
uses its own hanging-node relations and may have inhomogeneous boundary
data. Reinitialize after a mesh change or redistribution. `clear()` drops
the current selection and handler.

### Meshes with cells removed

`d.GridGenerator.create_triangulation_with_removed_cells(source, cells, destination)`
fills a distinct, empty planar triangulation with the retained cells of
a quadrilateral source. All active source cells must be on the same
refinement level. Pass active handles from that source in any iterable.
The destination has one level, even when the source has undergone global
refinement.

```python
source = d.Triangulation()
d.GridGenerator.subdivided_hyper_rectangle(source, (4, 4), (-1., -1.), (1., 1.))
mesh = d.Triangulation()
removed = (cell for cell in source.active_cells()
           if any(sum(x * x for x in vertex) < 0.1 for vertex in cell.vertices))
d.GridGenerator.create_triangulation_with_removed_cells(source, removed, mesh)
```

The native operation preserves retained cell material IDs and reconstructs
the boundary with default ID zero. It uses flat geometry for the destination.
The source and its handles remain valid. Populate the destination before
creating its UFL domain or distributing its DoFs.

### Boundary IDs

In the `(2, 2)` runtime, assign `face.boundary_id` or call
`face.set_boundary_id(boundary_id)` to label one boundary face. Both spellings
accept integer IDs from zero up to the reserved interior ID, exclusive.
Booleans, out-of-range IDs, interior faces and stale faces raise an exception.
The setter edits the selected face and preserves its manifold ID.

To label the geometry of one face, assign `face.manifold_id` or call
`face.set_manifold_id(manifold_id)`. Both accept integers through the native
flat manifold ID and preserve the face's boundary ID. Attach a manifold to
that ID with `tria.set_manifold` before refinement to apply its geometry to
new face vertices. For example, on a five-by-five unit square, the following
curves the central segment on the bottom edge.

```python
for cell in tria.active_cells():
    for face in cell.faces():
        if face.at_boundary and np.allclose(face.center, (0.5, 0.0)):
            face.set_manifold_id(1)
tria.set_manifold(1, dealii.SphericalManifold((0.5, 0.3)))
tria.refine_global(1)
```

The read and write operations raise if a face handle became stale after a
triangulation change.

`tria.mark_boundary(predicate, boundary_id=...)` passes the physical center of
each boundary face in the all-level traversal to `predicate`, including
inactive parent faces. A match updates that face alone. For a predicate that
splits a coarse face, the parent and its children keep their own center-based
labels, and later coarsening exposes the parent's stored ID. New children
inherit their parent's marker during refinement. This follows the all-level
labeling used by [deal.II step-7](https://github.com/dealii/dealii/blob/v9.8.0/examples/step-7/step-7.cc#L938-L979).

The helper evaluates every predicate before applying any label. A predicate
exception discards the selection. Boundary writes to the same triangulation
from inside a predicate raise `ValueError`. A callback that changes the
triangulation's topology invalidates the traversal and aborts the selection.

```python
import dealii as d

s = d.Dimensions(2)
tria = s.Triangulation()
s.GridGenerator.hyper_cube(tria, -1.0, 1.0)
tria.refine_global(3)


def left_or_bottom(x):
    return abs(x[0] + 1.0) < 1e-12 or abs(x[1] + 1.0) < 1e-12


tria.mark_boundary(left_or_bottom, boundary_id=1)
assert tria.boundary_ids() == [0, 1]
```

Relabeling preserves the geometry generation and the DoF numbering. Existing
cell and face handles stay usable, and face getters, new boundary traces, and
new constraint or tagged-facet assembly use current IDs. Previously returned
boundary trace values, prepared constraints, and assembled numerical systems
keep their original selections and values. Reprepare these snapshots to use
new markers. Facet assembly should read current IDs when selecting faces for
an assembly pass.

### Independent triangulation copies

Use `mesh2 = mesh.copy()` to create a new serial planar quadrilateral
triangulation. Use `mesh2.copy_triangulation(mesh)` when the destination
already exists and is empty. A new copy inherits the source's borrowed
communicator. An explicit destination keeps its communicator and requires
the same ranks in the same order as the source.

The native copy preserves vertices, the refinement hierarchy, boundary and
material IDs, manifold IDs and cloned manifold objects, and cell flags.
Native cell user flags and indices follow deal.II's copy rules. Native
user-pointer values still refer to the same user-owned objects. Signal subscriptions
stay with the triangulation on which they were registered.

The destination receives its own generation and UFL domain. Distribute
DoFs on it and construct its fields and constraints with that new layout.
Either mesh can then be adapted independently.

## DoF renumbering

```text wrap
d.DoFRenumbering.Cuthill_McKee(dh)
```

Apply deal.II's default Cuthill–McKee ordering to the distributed handler
in place. The result is an independent, one-dimensional NumPy array
with the native global DoF index type. `p[old_index]` is the new index,
so transfer an old field snapshot with `new_values[p] = old_values`.
For support-point coordinates in global DoF order, the same correspondence
gives `x_after[p] == x_before`. Each call maps the numbering at the start
of that call to its result. The handler keeps the same element, DoF count
and triangulation.

The operation is also available as
`d.Dimensions(2).DoFRenumbering.Cuthill_McKee`. An undistributed handler or
one made stale by a mesh change raises `ValueError` without changing the
layout. Passing an object other than a DoFHandler raises `TypeError`.

## Component numbering and field maps

```text wrap
d.DoFRenumbering.component_wise(dh, target_component=None)
d.DoFRenumbering.block_wise(dh)
d.DoFTools.count_dofs_per_fe_component(dh, vector_valued_once=False, target_component=None)
d.DoFTools.count_dofs_per_fe_block(dh, target_block=None)
d.DoFTools.extract_dofs(dh, *, components=None, component_mask=None)
```

Component-wise and block-wise numbering use the native deal.II order
inside each group. They return a detached NumPy permutation with
`p[old_index]` giving the new index, using the same layout invalidation
rules as Cuthill–McKee. For component-wise grouping, pass one destination
group index per component. For a two-component velocity and scalar
pressure, `target_component=[0, 0, 1]` groups velocity before pressure.
Block-wise ordering uses the finite element's native blocks.
Inspect their number with `fe.n_blocks` and inspect a local shape's
native `(block, index_within_block)` with `fe.system_to_block_index(i)`.

The component counter follows the native treatment of nonprimitive
elements such as Raviart–Thomas. It counts a shared DoF under every
associated component by default. With `vector_valued_once=True`,
deal.II counts it only in its first associated component. The component
and block counters can combine counts by their respective target
indices. Native blocks count each DoF once.

Use `DoFTools.extract_dofs(dh, components=[0, 1])` to map a logical
velocity field into its parent numbering, including a noncontiguous
layout. You can instead provide a `ComponentMask`. The selection must
include every component of each selected nonprimitive DoF. The result
is an `IndexSet` containing sorted, unique global DoF indices. Use
`indices.validate_for(dh)` before consuming a stored field map. For a
logical field's size, use `len(indices)`.

## DoF support points

```text wrap
d.DoFTools.map_dofs_to_support_points(dh, *, mapping=None)
```

Distribute the element on `dh` before calling this operation. The result is
a read-only NumPy `float64` array with shape `(dh.n_dofs(), spacedim)`.
Row `i` gives the physical position of global DoF `i`. Repeated components
each have their own row, including when their coordinates coincide.
The array owns a snapshot of the coordinates and remains valid after mesh
changes, DoF redistribution, or deletion of the handler.

The default is `dh.triangulation.get_default_mapping()`. Pass a compatible
`mapping=` to override it for one call. In 2D the operation supports
scalar FE_Q and P1/P2, and repeated Q elements constructed with
`FESystem`. It is also available as
`d.Dimensions(2).DoFTools.map_dofs_to_support_points`.

An empty or undistributed handler, a layout made stale by mesh changes,
an element without primitive nodal support points, or an incompatible
mapping raises `ValueError`. A non-handler or a non-mapping argument
raises `TypeError`. Incomplete global index coverage raises `RuntimeError`.

## Cell evaluation

```text wrap
d.FEValues(space_or_mapping, element_or_rule=None, quadrature=None, *, mapping=None, flags=None)
```

Construct with `s.FEValues(V, rule)` or `s.FEValues(mapping, element, rule)`
in `d.Dimensions(2)` or `d.Dimensions(3)`. The module shorthand
`d.FEValues` selects the planar context.
The first form uses `V.triangulation.get_default_mapping()` by default.
Pass `mapping=` to override it for one evaluator. The explicit form can bind
any compatible active cell. On a DoF cell its element must be the element
used to distribute the layout. The space form also checks the triangulation
and, for a DoF cell, the handler and layout of `V`.

For geometry alone, use `s.FEValues(mapping, rule)` or
`s.FEValues(mapping, s.FE_Nothing(), rule)`. Both constructors use the native
zero-DoF element and accept a geometric cell directly. The face equivalents
are `s.FEFaceValues(mapping, rule)` and
`s.FEFaceValues(mapping, s.FE_Nothing(), rule)`.

```python
import dealii as d

tria = d.Triangulation()
d.GridGenerator.hyper_ball(tria)
fv = d.FEValues(d.MappingQ1(), d.QGauss(4), flags=d.update_JxW_values)
area = 0.0
for cell in tria.active_cells():
    fv.reinit(cell)
    area += fv.JxW.sum()
```

Geometry-only defaults enable quadrature points and JxW, plus outward
normals on faces. Basis and field evaluation require an element with DoFs.
The [Step‑10 tutorial](https://dealii.org/9.8.0/doxygen/deal.II/step_10.html)
uses mapped area and boundary measurements to illustrate geometry order.

Call `fe.reinit(cell)` before accessing data. Both geometric cells and DoF
cells provide points, weights and shapes. For `fe.get_function_values(u)`
or `fe.get_function_gradients(u)`, bind a DoF cell from the current layout of
`u`. Each call reads the current cell's coefficients and reflects committed
updates to the field.

Both constructors accept standard, iterated and explicit
[quadrature prescriptions](#quadrature-constraints-and-assembly).
`reinit` resolves the rule on the active cell's reference entity. In
`Dimensions(2)` and `Dimensions(3)`, an explicit cell rule has points of
shape `(q, 2)` and `(q, 3)`, respectively. A wrong
point dimension or a tensor-product rule on a triangle raises `ValueError`
at reinitialization. Passing an object that is not a prescription raises
`TypeError` at construction.

The default flags are `d.update_values | d.update_gradients |
d.update_quadrature_points | d.update_JxW_values`. Pass a subset when only a
few quantities are needed. For example, `flags=d.update_JxW_values` enables
weights alone. Include `d.update_hessians` to enable `fe.shape_hessians`.
Reading a disabled quantity or accessing an evaluator before reinit raises
`RuntimeError`. A stale cell or incompatible layout raises `ValueError`.

NumPy results are read-only `float64` snapshots and can be kept across
reinitialization, mesh changes and deletion of the evaluator. Here `q` is
the actual quadrature size, `i` counts local DoFs, `c` counts components,
and `s` is the physical coordinate dimension. With `QGauss(3)`, for
example, `q` is seven on triangles, nine on quadrilaterals and 27 on hexahedra.

| Quantity | Scalar shape | Vector shape |
| --- | --- | --- |
| `fe.quadrature_points` | `(q, s)` | `(q, s)` |
| `fe.JxW` | `(q,)` | `(q,)` |
| `fe.shape_values` | `(q, i)` | `(q, i, c)` |
| `fe.shape_gradients` | `(q, i, s)` | `(q, i, c, s)` |
| `fe.shape_hessians` | `(q, i, s, s)` | `(q, i, c, s, s)` |
| `fe.get_function_values(u)` | `(q,)` | `(q, c)` |
| `fe.get_function_gradients(u)` | `(q, s)` | `(q, c, s)` |
| `fe.shape_divergences` | unavailable | `(q, i)` |
| `fe.get_function_divergences(u)` | unavailable | `(q,)` |
| `fe.evaluate(expression)` | `(q,)` | `(q,)` |

Points and derivatives use physical coordinates. `JxW` includes the mapping
Jacobian and quadrature weight, so its sum integrates cell measure. Indices
are zero-based. `fe.dof_indices()` iterates local basis indices in deal.II
order. Use `cell.dof_indices` on a DoF cell for the corresponding global
numbers. `fe.quadrature_point(q)`, `fe.shape_value(i, q)`, and
`fe.shape_grad(i, q)` provide individual entries. For vector shapes, supply
`component=c` to the shape accessors, including for a one-component vector.
An out-of-range index raises `IndexError`.

Divergence access requires `update_gradients` and one vector component
per physical dimension. `fe.shape_divergence(i, q)` gives one scalar
entry. Cell and face evaluators use the same physical divergence.
For RT normal traces, project `fe.get_function_values(u)` onto
`fe.normal_vectors` at each face quadrature point. On a shared face,
the two outward normals reverse the sign of a continuous normal flux.

This example computes the mass matrix, Laplace stiffness matrix and
unit-source load on a single cell, first in loops and then with NumPy.

```python
import dealii as d
import numpy as np

s = d.Dimensions(2)
tria = s.Triangulation()
s.GridGenerator.hyper_cube(tria)
V = d.FunctionSpace(tria, "Q", 2)
fe = d.FEValues(V, d.QGauss(3))
fe.reinit(next(iter(V.active_cells())))

n = len(fe.dof_indices())
mass, stiffness, load = np.zeros((n, n)), np.zeros((n, n)), np.zeros(n)
weights = fe.JxW
for q in fe.quadrature_point_indices():
    for i in fe.dof_indices():
        phi_i = fe.shape_value(i, q)
        grad_i = fe.shape_grad(i, q)
        load[i] += weights[q] * phi_i
        for j in fe.dof_indices():
            mass[i, j] += weights[q] * phi_i * fe.shape_value(j, q)
            stiffness[i, j] += weights[q] * np.dot(grad_i, fe.shape_grad(j, q))

phi, grad = fe.shape_values, fe.shape_gradients
np.testing.assert_allclose(mass, phi.T @ (weights[:, None] * phi), atol=1e-12)
np.testing.assert_allclose(stiffness, np.einsum("q,qid,qjd->ij", weights, grad, grad), atol=1e-12)
np.testing.assert_allclose(load, phi.T @ weights, atol=1e-12)
```

### Evaluate a UFL coordinate expression

Call `fe.evaluate(expression)` after `fe.reinit(cell)`. Coordinate inputs
require `d.update_quadrature_points`. The result is a read-only
`float64` snapshot of shape `(q,)` in `fe.quadrature_points` row order,
using the evaluator's current mapping and cell. The expression must use the
active cell's UFL mesh domain or be a domain-free UFL scalar literal.
Real scalar coordinate arithmetic, dot products and supported UFL
conditionals use the checked pointwise JIT. Vector and tensor expressions,
free indices, discrete fields, UFL constants, test and trial arguments,
and integrals are unsupported. Invalid expressions raise `ValueError`.
Invalid values during evaluation raise `FloatingPointError` with the
failing quadrature row. Apply weights and basis contractions separately.

```python
import dealii as d
import numpy as np
import ufl

s = d.Dimensions(2)
tria = s.Triangulation()
s.GridGenerator.hyper_cube(tria)
V = s.FunctionSpace(tria, "Q", 1)
x = ufl.SpatialCoordinate(tria)
k = ufl.conditional(ufl.lt(ufl.dot(x, x), 0.25), 20.0, 1.0)
fe = s.FEValues(V, s.QGauss(2))
fe.reinit(next(iter(V.active_cells())))

kq = fe.evaluate(k)
G = fe.shape_gradients
A_cell = np.einsum("q,qid,qjd->ij", kq * fe.JxW, G, G)
```

## Face and subface evaluation

```text wrap
d.FEFaceValues(space_or_mapping, element_or_rule=None, quadrature=None, *, mapping=None, flags=None)
d.FESubfaceValues(space_or_mapping, element_or_rule=None, quadrature=None, *, mapping=None, flags=None)
```

Both constructors follow the [cell evaluator](#cell-evaluation) conventions
for mappings, flags, shapes, discrete field samples, and read-only snapshots.
In `Dimensions(2)`, `QGauss(n)` provides `n` points on each face or subface.
An explicit rule has points of shape `(q, 1)` on the reference line of
either a triangle or a quadrilateral. For subfaces, use the same reference
line coordinates and weights. deal.II maps them onto the selected child.
`normal_vectors` has shape `(q, s)` and contains outward unit normals.
It requires `d.update_normal_vectors`, which is enabled by default in both
facet evaluators along with values, gradients, points and weights. The sum
of `JxW` gives the mapped length of the selected face or subface.

`fv.reinit(cell, f)` evaluates the whole face of an active cell.
`sv.reinit(coarse, f, s)` evaluates subface `s` of an active coarse cell
at a hanging interface and uses the coarse cell's outward normal.
Face and subface numbers are zero-based. Invalid indices raise `IndexError`.
Subface evaluation requires a refined neighbor across the selected face.
An incompatible or stale cell raises `ValueError`.

After `fv.reinit(cell, face_no)`, call `fv.evaluate(expression)` to sample
a real scalar UFL expression of `ufl.SpatialCoordinate(tria)` and
`ufl.FacetNormal(tria)` on the current cell's face. These inputs require
`d.update_quadrature_points` and `d.update_normal_vectors`, respectively.
The result is an independent read-only `float64` snapshot of shape `(q,)`
in the evaluator's face quadrature order. Apply weights and basis
contractions separately. The [cell expression restrictions](#evaluate-a-ufl-coordinate-expression)
also apply here. `FacetNormal` requires a face evaluator. Access before
`reinit` or with a required flag missing raises `RuntimeError`.

The following notebook cell samples a mapped rectangle at the iterated
trapezoid nodes and integrates a function along its left edge with a custom
rule. The physical points and weights use the same row order.

```python
import dealii as d
import numpy as np
import ufl

s = d.Dimensions(2)
tria = s.Triangulation()
s.GridGenerator.subdivided_hyper_rectangle(tria, [1, 1], (1, -3), (3, 3))
degree = 2
V = s.FunctionSpace(tria, "Q", degree)
cell = next(iter(V.active_cells()))

fe = s.FEValues(V, s.QIterated(s.QTrapezoid(), 2 * degree + 1))
fe.reinit(cell)
x, y = fe.quadrature_points.T
samples = x**2 + y
np.testing.assert_allclose(fe.JxW.sum(), 12)

face = next(f for f, side in enumerate(cell.faces()) if side.center[0] == 1)
fv = s.FEFaceValues(V, s.Quadrature([[0.2], [0.8]], [0.4, 0.6]))
fv.reinit(cell, face)
np.testing.assert_allclose(fv.quadrature_points, [[1, -1.8], [1, 1.8]])
np.testing.assert_allclose(fv.JxW, [2.4, 3.6])
edge_integral = fv.JxW @ (1 + fv.quadrature_points[:, 1])
np.testing.assert_allclose(edge_integral, 8.16)

x = ufl.SpatialCoordinate(tria)
n = ufl.FacetNormal(tria)
u_exact = x[0]**2 + x[1]
gq = fv.evaluate(ufl.dot(ufl.grad(u_exact), n))
b_face = fv.shape_values.T @ (gq * fv.JxW)
np.testing.assert_allclose(b_face.sum(), -12)
```

- At a conforming interior face, use `cell.neighbor(f)` for the opposite
  cell and `cell.neighbor_face_no(f)` for its face number.
- From the fine side, `fine.neighbor_is_coarser(f)` is true.
  `fine.neighbor(f)` gives the coarse cell and
  `fine.neighbor_of_coarser_neighbor(f)` returns its `(face_no, subface_no)`.
- From the coarse side, iterate `range(coarse.face(f).n_children)` and use
  `coarse.neighbor_child_on_subface(f, s)` to find the opposite fine cell.
  Its corresponding face has a coarser neighbor with the coarse cell's ID
  and returns `(f, s)` from `neighbor_of_coarser_neighbor`.

These neighbor methods return geometric cells. For field samples, recover the
matching DoF cell from `V.active_cells()` using the active cell index within
the current mesh generation.

The [flux-jump example](../../examples/flux_jump/flux_jump.py) aligns the two
quadrature orders by physical position, adds the two outward normal derivatives,
and integrates the squared sum. It visits each conforming face or hanging
subface once and assigns half its integral to each adjoining active cell.
With the runtime installed, run `python examples/flux_jump/flux_jump.py` from
the repository root. The example uses explicit evaluator calls and NumPy.

## Face piece and cell-side data

`d.FaceData(tria, values=None, include_boundary=False, association="piece")`
stores real scalar, vector or tensor data on a serial planar mesh. Its first
axis follows the physical piece order. Interior faces use the same traversal
as `space.interior_faces()`. A coarse face at a hanging interface has one
piece per active fine face. Set `include_boundary=True` to append exterior
pieces in active-cell and local-face order. `values` defaults to zeros and
an input array of shape `(n_pieces, *value_shape)` is copied.

```python
data = d.FaceData(tria, include_boundary=True)
for piece in data.pieces:
    data[piece] = piece.length

for face in space.interior_faces():
    length = data[face]
```

Each piece has a zero-based `index`, its physical `face`, current `length`
and `boundary_id` (`None` on interior pieces). `piece.incidences` gives the
incident cell IDs, local face numbers, optional coarse-side subface numbers,
and orientations. The canonical first side has orientation +1. It is the
coarse side at a hanging interface and the smaller active-cell index at a
conforming interior face. The opposite side has orientation -1. A boundary
piece has one incidence. These signs describe the side ordering and do not
alter the stored values.

Read or assign by integer row, piece, native triangulation face, interior
interface or `data[cell, local_face]`. Enumerate a coarse face with
`data.pieces_for(cell, local_face)` or `data.pieces_for(face)`. Select a
particular coarse subface with `data[cell, local_face, subface]`. An access
that matches several rows requires a subface or an explicit reducer over
the rows returned by `data.indices(...)`.

With `association="side"`, each incidence has a separate value row. Read
it by its `index` or by cell, local face and, when needed, subface. The
detached integer array `data.side_offsets` gives the start and end offsets
for every piece in side-associated data. A boundary piece contributes one
row and an interior piece contributes two. Dense cell-by-face arrays
require a caller-selected reducer where one local face spans several pieces.

`np.asarray(data)` and individual vector or tensor reads return detached,
writable copies. `data.component(i, ...)` selects leading value axes.
Reductions over value axes keep the piece or side association. Reductions
that include the first axis return NumPy results. Mesh topology changes
invalidate the layout and its pieces, while detached arrays remain usable.

## Interpolation on the same mesh

```python
z_low = d.interpolate(z, V)
z_back = d.interpolate(z_low, W)
weight = d.FETools.interpolation_difference(z, V)
u_high = d.FETools.interpolate(u, W)
```

Here `z` belongs to `W`, a scalar Q2 space, and `u` belongs to
`V`, a scalar Q1 space on the same current triangulation.
`d.interpolate` and `d.FETools.interpolate` return a new field on
the target space. `interpolation_difference` returns the field
represented by `z - z_back` on `W`, with its own coefficient storage.
The expression `z - z_back` also remains usable directly as UFL.
Both `u_high` and `weight` can be used as coefficients on the same
higher-order layout.

These operations use native deal.II interpolation and build the appropriate
hanging-node constraints. They reconstruct a private copy of the input
at hanging nodes and leave the caller's coefficients untouched.
Only scalar continuous Q1 and Q2 spaces are supported. Both handlers must
be distributed on the same mesh and have current DoF numbering.
The operations are also available through `d.Dimensions`. Use
[SolutionTransfer](#solution-transfer) when the mesh itself changes.

### Interpolate UFL expressions into scalar fields

Pass a real scalar UFL expression to `Function.interpolate` to update an
existing field, or pass it to `d.interpolate(expression, V)` to create a
new field. These entry points support scalar nodal elements on serial
planar meshes, including `DGQ(0)`. Field operands can have independent
DoF handlers on the same mesh. An optional `mapping=` sets the physical
sample points and gradient transformation.

```python
mobility = d.Function(M)
inverse_mobility = 1.0 / (1.0 + saturation**2)
mobility.interpolate(inverse_mobility)
new_mobility = d.interpolate(inverse_mobility, M)
```

Each call captures the current committed operands before evaluating the
expression. The destination is assigned only after all cells succeed,
including when it also appears in the expression. Existing output values
are independent of later operand edits. Build a new interpolation to
reflect those edits.

Each destination cell is sampled at its native support points. DG DoFs
use the source trace from that same cell. Different traces at a shared,
independent continuous DoF raise `ValueError`. Continuous hanging values
are reconstructed from the independent destination values. Moment elements
and vector destinations require another transfer method.

Nodal interpolation matches the sampled values at the independent nodes.
For a function outside the target finite element space, interior values
carry interpolation error. An L² projection would instead impose a
variational condition on the error.

## Solution transfer

```text wrap
u_new = d.adapt(u)
u_new, v_new = d.adapt(u, v)
```

Set the refinement and coarsening flags before calling `adapt`. For serial
scalar FE_Q fields sharing one DoF layout, it snapshots all the fields,
prepares and executes the triangulation once, and redistributes the same
DoF handler once. The result fields share one rebuilt space and retain
their argument order. The original triangulation object now contains the
adapted mesh. Use the rebuilt space, fields and iterators afterward.

The compact path restores hanging-node constraints. Supply a boundary
factory as `bcs=` when the values depend on the destination space.

```python
u_new = d.adapt(u, bcs=lambda space: [d.DirichletBC(space, 0.0, 0)])
```

With no marked cells, the returned copies use the current space. A failed
input preflight leaves the mesh unchanged. A failure during
post-execution transfer raises an error with the cause attached and the
mesh in its advanced state.

For explicit control of preparation and when to construct destination
boundary data, use the split transfer API:

```text wrap
d.SolutionTransfer(source)
d.SolutionTransfer.prepare(self)
d.SolutionTransfer.interpolate(self, space, *, bcs=())
```

`d.SolutionTransfer(u)` transfers a serial scalar FE_Q field across
one local adaptation of a quadrilateral mesh, or a P1 or P2 field across
one local refinement of a triangular mesh. The same constructor is
available as `d.Dimensions(2).SolutionTransfer(u)`. See the
[triangular adaptation report](../triangle-amr.md).

Retain the source `DoFHandler` and element. Mark cells, call
`tria.prepare_coarsening_and_refinement()`, and call `transfer.prepare()`
to snapshot the field. Edits committed before preparation are included.
Later edits have no effect on the snapshot. Execute the local change,
redistribute the retained handler once with the same element, then construct
`V_new = d.FunctionSpace(tria, fe, dh)`. Creating the destination via
`d.FunctionSpace(tria, "Q", degree)` allocates a different handler and is
unsupported for transfer.

`transfer.interpolate(V_new, bcs=())` returns a new `Function` in the
destination space. The old space and field stay stale. Interpolation rebuilds
hanging-node constraints and can apply `DirichletBC` values defined on the
current layout, including scalar coordinate expressions. deal.II uses
pointwise interpolation for these nodal elements. Coarsening can discard
fine-scale detail.

Each prepared transfer can be used once or dropped at any point. To transfer
several fields, prepare one object per field against the same marked mesh
and interpolate each on the matching redistributed layout. Every object
stores its own snapshot and native interpolation data. Flag edits before
execution invalidate any earlier transfer preparation.

Run the [affine field tutorial](../../examples/solution-transfer/solution_transfer.py)
from the repository root with
`python examples/solution-transfer/solution_transfer.py`.

## UCD mesh input

```text wrap
d.GridIn(triangulation=None)
d.GridIn.attach_triangulation(self, triangulation)
d.GridIn.read_ucd(self, path)
```

Use `d.GridIn(tria)` or `d.Dimensions(2).GridIn(tria)` to populate an empty
serial `Triangulation` from an AVS UCD file. You can also create the reader
without a triangulation and call `attach_triangulation(tria)` before reading.
A retained reader keeps the attached triangulation alive until the reader is
discarded or successfully attached to another empty triangulation. Pass a
string or a text path-like object such as `pathlib.Path`.

```python
from pathlib import Path

import dealii as d

tria = d.Triangulation()
reader = d.GridIn(tria)
reader.read_ucd(Path("examples/step5/circle-grid.inp"))
space = d.FunctionSpace(tria, "Q", 1)
```

The supported files contain quadrilaterals in the xy plane, with optional
`line` records for mesh boundary edges. Cell tags become material IDs and
line tags become boundary IDs. The imported cells use the default linear
quadrilateral mapping and a quadrilateral UFL domain. The read advances
`tria.generation` once. To curve the boundary during later refinement,
assign a manifold separately. See [spherical boundary refinement](#spherical-boundary-refinement).

Reading before attachment, reading into a populated triangulation, or
reading malformed or unsupported UCD raises `ValueError`. Unsupported
records include other element types, out-of-plane coordinates and UCD
node, cell or model data. Unreadable paths raise `OSError` or one of its
subclasses. These failures preserve the destination mesh and its generation.
After a successful read, attach a new empty triangulation to reuse the
reader.

## VTK grid files

```text wrap
d.GridIn.read_vtk(self, path)
d.GridIn.read_vtu(self, path)
d.GridOut.write_vtk(self, tria, path)
d.GridOut.write_vtu(self, tria, path, *, serialize_triangulation=False)
```

These methods accept a string or `pathlib.Path` and use native deal.II for
serial meshes in `Dimensions(2)`. The reader needs an [empty attached
triangulation](#ucd-mesh-input). A successful read advances its generation once
and makes the default mapping available for its cell type.

```python
from pathlib import Path

import dealii as d

tria = d.Triangulation()
d.GridGenerator.subdivided_hyper_rectangle(
    tria, [2, 1], (0., 0.), (2., 1.)
)
out = d.GridOut()
out.write_vtk(tria, Path("grid.vtk"))
out.write_vtu(tria, "grid.vtu", serialize_triangulation=True)

flat = d.Triangulation()
flat_reader = d.GridIn(flat)
flat_reader.read_vtk("grid.vtk")
restored = d.Triangulation()
archive_reader = d.GridIn(restored)
archive_reader.read_vtu("grid.vtu")
```

Legacy VTK input accepts ASCII `UNSTRUCTURED_GRID` version 3.0 or 5.1 with
linear triangles or quadrilaterals in the xy plane. Choose one cell type per
file and put the cells before any tagged lines. Use VTK perimeter order for
quadrilaterals. Optional `CELL_DATA` consists of scalar `int` arrays named
`MaterialID` and `ManifoldID`. `MaterialID` specifies material IDs on cells
and boundary IDs on boundary lines. An interior line carrying a manifold ID
uses `MaterialID=-1`. The manifold ID `-1` denotes the flat manifold.
Omitted IDs use deal.II's defaults.

`write_vtk` writes active cells and lines with non-default IDs using ASCII
version 3.0 and full coordinate precision. The exported grid is a single
level of cells when read back. For a mesh with hanging nodes use serialized
VTU to preserve its refinement hierarchy. Legacy VTK export requires a
conforming mesh.

`write_vtu` defaults to `serialize_triangulation=False`, the native default
for a visualization VTU. With the flag enabled, the file also embeds the
native deal.II triangulation. `read_vtu` restores this archive, including
the hierarchy, coordinates, connectivity and IDs. Read only trusted
archives produced by a compatible deal.II build for the same dimensions and
triangulation settings. The files preserve manifold IDs. If your mesh uses
custom manifold objects, attach them again with
[`set_manifold`](#spherical-boundary-refinement) before refinement.

An ordinary visualization VTU raises `ValueError` with a missing
`dealiiData` diagnostic. To import an external conforming linear VTU, open it
with `vtkXMLUnstructuredGridReader` or `pyvista.read` and pass the result to
[`read_vtk`](#vtk-and-pyvista-objects).

Binary legacy VTK, unsupported cells and malformed arrays also raise
`ValueError`. Input failures preserve the target and its generation.
Unreadable input paths raise `OSError`. Output file open and write failures
raise `RuntimeError` with the path. For field values, use
[`DataOut`](#function-output).

## VTK and PyVista objects

```text wrap
d.GridOut.to_vtk(self, tria)
d.GridOut.to_pyvista(self, tria)
```

`to_vtk` returns a `vtkUnstructuredGrid` and requires the optional `vtk`
package. `to_pyvista` returns a `pyvista.UnstructuredGrid` and requires
`pyvista`. Install the package for the interface you use with
`pip install vtk` or `pip install pyvista`. Missing packages raise
`ImportError` on export. Both object types can be read with `read_vtk`.

```python
import dealii as d

tria = d.Triangulation()
d.GridGenerator.hyper_cube(
    tria, colorize=True,
)
out = d.GridOut()
grid = out.to_vtk(tria)

copy = d.Triangulation()
reader = d.GridIn(copy)
reader.read_vtk(grid)
space = d.FunctionSpace(copy, "Lagrange", 1)
```

Exports take a snapshot of the active cells and their shared vertices before
any DoFs are needed. Refinement of the triangulation leaves existing grids
unchanged. Imports populate an empty attached triangulation and copy the
mesh and labels into native storage.

Both VTK interfaces use linear triangle or quadrilateral records in VTK
perimeter order, with line records for tagged faces. The scalar integer
`MaterialID` array stores material IDs on bulk cells, boundary IDs on
exterior lines and `-1` on interior lines. `ManifoldID` stores the manifold
ID of each record, with `-1` for the flat manifold. Exports place bulk cells
first and include faces with nondefault boundary or manifold IDs. In-memory
imports also accept interleaved records. Missing arrays use native defaults
and unrelated data arrays are ignored.

`GetNumberOfCells()` and PyVista's `n_cells` count bulk and line records
together. Use cell types to select the bulk or face records for plotting.

```python
import pyvista

view = out.to_pyvista(tria)
is_line = view.celltypes == pyvista.CellType.LINE
bulk = view.extract_cells(~is_line)
tagged_faces = view.extract_cells(is_line)
```

The object methods support serial meshes in `Dimensions(2)` with finite
points in the xy plane, shared point indices, a single linear bulk cell type
and conforming connectivity. Invalid connectivity, tag shapes or ranges,
hanging nodes and unsupported cell types raise `ValueError`. Tag arrays with
a noninteger dtype and input objects of an unsupported type raise `TypeError`.
Discontinuous [`DataOut`](#function-output) patches can contain coincident
point IDs and are unsuitable for mesh import. For curved geometry, the
export contains the straight cell edges and manifold IDs. Reattach any
custom manifold objects before refinement. Use [serialized VTU](#vtk-grid-files)
to retain the native refinement hierarchy.

## Mesh export

```text wrap
d.GridOut()
d.GridOut.write_svg(self, tria, path)
d.GridOut.write_gnuplot(self, tria, path, *, mapping=None)
```

Use `d.GridOut()` or `d.Dimensions(2).GridOut()` for serial meshes with
`dim=spacedim=2`. Both methods accept a string or `pathlib.Path` and
return `None`. They replace existing files at the given path. Create the
parent directory before exporting.

`write_svg` draws active triangular or quadrilateral cells using their
vertices. `write_gnuplot` writes active quadrilateral cell edges as
coordinate pairs followed by the refinement level and material ID. For
boundary geometry it uses `tria.get_default_mapping()` by default, or a
compatible explicit `mapping`. Empty meshes and incompatible mappings
raise `ValueError`. Gnuplot export of a triangle mesh also raises
`ValueError`. File open and write failures raise `RuntimeError` with
the output path.

The same calls work from a Python script or notebook without display or
plotting packages. In a notebook, the files are saved relative to the kernel's
working directory. Download them from Jupyter's file browser.

```python
from pathlib import Path

import dealii as d

tria = d.Triangulation()
d.GridGenerator.subdivided_hyper_rectangle(
    tria, [1, 1], (0., 0.), (1., 1.)
)
tria.refine_global(1)
out = d.GridOut()
out.write_svg(tria, "grid.svg")
out.write_gnuplot(tria, Path("grid.gnuplot"))
```

## Gmsh MSH files

```text wrap
d.GridIn.read_msh(self, path)
d.GridOut.write_msh(self, tria, path)
```

Both methods accept a string or `pathlib.Path` and return `None`. Use the
module-level classes or their `d.Dimensions(2)` equivalents. File reads and
writes use deal.II streams and work without the Gmsh Python wrapper. They
can also run while a Gmsh model is live.

```python
from pathlib import Path

import dealii as d

tria = d.Triangulation()
reader = d.GridIn(tria)
reader.read_msh(Path("tagged.msh"))
writer = d.GridOut()
writer.write_msh(tria, "legacy.msh")
```

`read_msh` also works after explicit [attachment](#ucd-mesh-input). On
success it populates the attached empty triangulation in place, advances its
generation once and sets the reference cell used for the default linear
mapping and the UFL domain. After an input error, the same empty
triangulation can be used to retry. Unreadable paths raise `OSError` or a
subclass. Invalid or unsupported meshes and invalid attachment state raise
`ValueError` with the path and cause.

The reader accepts ASCII MSH 2.2 and 4.1 files, as well as the legacy
`$NOD`/`$ELM` files produced below. Meshes must lie in the xy plane and
contain either first-order triangles or first-order convex quadrilaterals.
The numeric physical tag of a surface becomes the material ID of its
cells. The numeric physical tag of a curve becomes the boundary ID of its
exterior edges. Cells and exterior edges without a physical tag have ID
zero. Entity tags identify geometry in the file. The optional physical
display names are metadata and are ignored.

The reader rejects binary files, higher-order or mixed cells, partition
and parametric node blocks, internal or detached lines, physical point
groups on point elements, ambiguous physical groups, and additional
sections such as periodic constraints or field data.

`write_msh` writes active triangles or quadrilaterals to legacy ASCII MSH
version 1 with `$NOD` and `$ELM` sections. It preserves vertex coordinates,
material IDs and nonzero boundary IDs. Edges with boundary ID zero are
implicit. Refinement history, manifolds and physical display names are
absent from the output. Empty meshes and meshes with hanging nodes raise
`ValueError` before the file is opened. File errors raise `RuntimeError`
with the output path.

### Generate a tagged ASCII mesh with Gmsh

In a standalone script with the optional Gmsh Python wrapper installed,
add one physical group per tagged entity, including every surface you
want to export. The physical numbers in this example are 41 and 73.
Use `gmsh.write` to create a modern 4.1 file. See the
[Gmsh file format reference](https://gmsh.info/doc/texinfo/gmsh.html#MSH-file-format).

```python
import gmsh

gmsh.initialize(readConfigFiles=False)
try:
    gmsh.model.add("tagged-rectangle")
    surface = gmsh.model.occ.addRectangle(0, 0, 0, 2, 1)
    gmsh.model.occ.synchronize()
    curves = [
        tag for dim, tag in gmsh.model.getBoundary([(2, surface)], oriented=False)
    ]
    gmsh.model.addPhysicalGroup(1, curves, 41)
    gmsh.model.addPhysicalGroup(2, [surface], 73)
    gmsh.option.setNumber("Mesh.ElementOrder", 1)
    gmsh.option.setNumber("Mesh.Binary", 0)
    gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
    gmsh.model.mesh.generate(2)
    gmsh.write("tagged.msh")
finally:
    gmsh.finalize()
```

## Live Gmsh models

```text wrap
d.GridIn.read_gmsh(self, model)
```

Pass `gmsh.model` from the optional [official Gmsh Python wrapper](../installation.md#tagged-meshes-with-gmsh).
It denotes the current model in the caller's initialized Gmsh session. The
caller creates and synchronizes the geometry, assigns physical groups,
generates the mesh and selects the current model before reading. The call
works with constructor or explicit attachment to an empty serial
`Dimensions(2, 2).Triangulation()`. It returns `None` and advances the
triangulation's generation once. The result owns its mesh, default linear
mapping and UFL domain.

The adapter reads the model in memory without writing a file or changing
the current model, mesh, options or session. The triangulation remains
usable after the source model is removed or Gmsh is finalized. Use a fresh
empty triangulation when rerunning the import cell. Serialize the call
with any other activity that changes the Gmsh session.

The mesh must have finite coordinates in the xy plane (`z = 0`) and contain
a single family of linear triangles or convex linear quadrilaterals. P2 and
Q2 fields work on the corresponding linear geometry. Node tags can be
sparse or unordered. Numeric physical tags on meshed surfaces become
material IDs, and those on meshed curves become boundary IDs where their
segments coincide with exterior cell edges. A group can label several
entities and retains its numeric tag when it has a name. Untagged cells and
exterior edges get ID zero. Point elements and curve segments outside the
exterior edge set contribute no boundary labels.

A missing wrapper raises an import error, and an argument other than
`gmsh.model` raises `TypeError`. An uninitialized session, missing model,
missing 2D elements, unsupported geometry, or missing or incompatible
attachment raises `ValueError`. Ambiguous physical groups on a meshed
surface or exterior curve and conflicting tags on an exterior edge raise
`ValueError`. Failed imports leave an empty target reusable.

This standalone example owns its Gmsh session and finalizes it before
creating the function space. In an existing notebook session, use just
`reader.read_gmsh(gmsh.model)` on its generated current mesh.

```python
import dealii as d
import gmsh

s = d.Dimensions(2)
tria = s.Triangulation()
reader = s.GridIn(tria)

if gmsh.isInitialized():
    raise RuntimeError("Run this example in a fresh Gmsh session")
gmsh.initialize(readConfigFiles=False)
try:
    gmsh.model.add("live-rectangle")
    surface = gmsh.model.occ.addRectangle(0, 0, 0, 2, 1)
    gmsh.model.occ.synchronize()
    curves = [
        tag for _, tag in gmsh.model.getBoundary([(2, surface)], oriented=False)
    ]
    gmsh.model.addPhysicalGroup(1, curves, 41)
    gmsh.model.addPhysicalGroup(2, [surface], 73)
    gmsh.model.mesh.generate(2)
    reader.read_gmsh(gmsh.model)
finally:
    gmsh.finalize()

V = s.FunctionSpace(tria, "Lagrange", 2)
```

## Function output

```text wrap
d.DataOut(**fields)
d.DataOut.attach_dof_handler(self, dh)
d.DataOut.add_data_vector(self, field, name)
d.DataOut.build_patches(self, n_subdivisions=None, *, mapping=None, invalid="raise")
d.DataOut.write_vtu(self, path, *, invalid="raise")
d.DataOut.to_pyvista(self, *, invalid="raise")
d.DataOut.time_series(self, path, *, n_subdivisions=None, mapping=None, invalid="raise")
d.write_vtu(path, **fields)
```

Attach a distributed DoF handler and register the Functions to write. Each
Function must use that handler and its current layout. The named-field forms
infer the handler from the first Function. Scalar Q1 VTU output is verified
for `d.Dimensions(1)` intervals, `d.Dimensions(2, 3)` quadrilateral surfaces,
and `d.Dimensions(3)` hexahedra. Surface patches keep all three physical
coordinates. The embedded interval contexts `(1, 2)` and `(1, 3)` do not
expose `DataOut`. Names must be unique and contain only ASCII letters,
digits and underscores.

```python
import dealii as d
from dealii import write_vtu

tria = d.Triangulation()
d.GridGenerator.subdivided_hyper_rectangle(
    tria, [2, 1], (0., 0.), (1., 1.)
)
space = d.FunctionSpace(tria, "Q", 2)
dh = space.dof_handler
x, y = d.DoFTools.map_dofs_to_support_points(dh).T
u = d.Function(space).assign(x * (1 - x))

out = d.DataOut()
out.attach_dof_handler(dh)
out.add_data_vector(u, "solution")
out.build_patches()
out.write_vtu("solution.vtu")

compact = d.DataOut(solution=u)
compact.write_vtu("solution.vtu")
write_vtu("solution.vtu", solution=u)
```

`add_data_vector`, the named fields in `DataOut`, and `write_vtu` also
accept real UFL expressions without a measure. Results can be scalars,
vectors with `spacedim` components, or square tensors of shape
`(spacedim, spacedim)`.
An expression can infer the handler from a referenced `Function`. Attach
a handler or register a Function first for expressions made only of
coordinates, constants or literals. Expression coefficients must be scalar
or spatial vector runtime Functions on the same current DoF handler.
Incompatible layouts, unsupported result shapes, trial or test arguments,
and symbolic fields or constants without runtime values raise an error.

```python
import ufl

x = ufl.SpatialCoordinate(tria)
k = ufl.conditional(ufl.lt(ufl.dot(x, x), 0.25), 20.0, 1.0)
gradient = ufl.grad(u)
flux = -k * gradient
out = d.DataOut(solution=u, gradient=gradient, flux=flux)
out.write_vtu("fields.vtu")
```

In the flux expression, `k` can also be a number, a `d.Constant` or a scalar
`d.Function` on the same handler. DataOut uses the mapping to sample values
and physical gradients at each cell's patch points and runs the expression
kernel on that batch. The output is a sampled representation. A nonpolynomial
expression or a material interface inside a cell may not be represented
exactly by the visualization basis. Each cell retains its own samples at
shared coordinates, so a gradient jump appears as distinct traces. Spatial
vectors use physical component order and one named array each. VTU pads
two-component vectors with a zero third component.

The following UFL expressions compute the deformation gradient and its
in-plane determinant from a two-component displacement Function.

```python
displacement_space = d.VectorFunctionSpace(tria, "Q", 2)
displacement = d.Function(displacement_space)
F = ufl.Identity(2) + ufl.grad(displacement)
J = ufl.det(F)
out = d.DataOut(displacement=displacement, F=F, J=J)
out.write_vtu("deformation.vtu")
grid = out.to_pyvista()
F_physical = grid.point_data["F"].reshape(-1, 3, 3)[:, :2, :2]
```

VTU and PyVista each expose a single named array with nine row-major
components per tensor. A two-dimensional tensor occupies the upper-left
block, with rows `[xx, xy, 0]`, `[yx, yy, 0]`, and `[0, 0, 0]`.
The ordering preserves nonsymmetric tensors such as the deformation gradient
and first Piola stress. Compute invariants from the intrinsic tensor in UFL.
Padding is a visualization convention. For example, the undeformed state
has `J = 1` even though the padded array is singular.

`build_patches()` captures the current field values and mapped points.
After a Function assignment, a Function edit or a Constant assignment, call
`build_patches()` again to update an explicitly built output. An output that
has no explicit build samples current values on each write or conversion.
Both paths reuse the compiled expression kernels. Adding a field invalidates
the previous build. Active field edits, foreign triangulations, incompatible
handlers, and layouts invalidated by refinement, redistribution or
renumbering raise an error. Create a fresh output with the current fields
after a layout change.

The default `invalid="raise"` checks each expression at its actual patch
points. A numerical failure raises a `RuntimeError` with the field name,
active cell ID, physical point, failing operation and offending value.
The kernel checks the active branch of each UFL conditional. For example,
a negative determinant is valid in a determinant field and invalid as
an argument to `ufl.ln`. A failed build retains the previous explicit
snapshot. Failed sampling or writing preserves an existing destination file.

Use `invalid="mask"` to show where expressions fail. Both VTU and PyVista
retain all cells and points. Each expression field `name` gets a scalar
point array `name_valid`, with 1 for valid samples and 0 for invalid samples.
At each failed sample, the expression's physical components become NaN.
Structural vector and tensor padding stays zero, and each other field keeps
its own values and validity. Mask names must be distinct from all registered
field names, including cell fields. Layout, ownership, compilation and file
errors still raise exceptions.

```python
out = d.DataOut(J=J, log_J=ufl.ln(J))
out.build_patches(invalid="mask")
out.write_vtu("diagnostics.vtu", invalid="mask")
grid = out.to_pyvista(invalid="mask")
valid = grid.point_data["log_J_valid"] == 1
```

An export with a different policy from the explicit snapshot samples the
current fields using the same geometry and subdivision settings. The
standalone `d.write_vtu(path, **fields)` uses strict evaluation and accepts
`invalid` as a field name. Use the `DataOut` methods to request masks.

The default geometry is `tria.get_default_mapping()`. Pass a compatible
`mapping=` to `build_patches()`, such as `d.MappingQ(3)` on a curved disk,
to sample the field and map its coordinates with the same geometry.
Without a curved mapping the sampling order is the field degree, with a
minimum of one for constant `FE_DGQ(0)` fields. With a higher-order
`MappingQ` it defaults to the greater of the field and mapping degrees.
An explicit `n_subdivisions` can select coarser or finer sampling on the
curved path, with the greater of one and the field degree as its lower bound.
Sampling of order one produces linear VTK cells. Higher orders produce
one VTK Lagrange cell per active cell. On a quadrilateral sampled at order
`p`, each patch contains `(p + 1)**2` equispaced reference samples mapped
to physical coordinates. The exported values are evaluated at those
samples, which generally differ from the FE_Q DoF support points. For a
P2 triangle there are six samples.

VTU coordinates and point data use Float32. Each scalar Function produces
one array under its registered name. A full spatial vector uses one VTK
vector array under its name. For a planar two-component vector the third
VTK component is zero. A Function with more than one component and fewer
than the physical dimension has separate scalar arrays, such as
`solution_0` and `solution_1`. Each active cell owns its output points,
including samples that coincide with points on other cells. Scalar
`FE_DGQ` fields keep their two traces at a shared face in both output
formats. Constant DG fields repeat each cell value at its output
points, and `Function.plot()` renders these cell-local samples.

`write_vtu` accepts strings and `pathlib.Path` objects and returns `None`.
Create the parent directory before writing. The destination is replaced
after a successful write and close. File failures raise `OSError`. The
writer works without PyVista or Python VTK. Open the file in ParaView or use
`pyvista.read("solution.vtu")` with PyVista installed separately.

`to_pyvista()` supports Functions, expressions and CellData in both the explicit
and named-field forms. It returns an independent `pyvista.UnstructuredGrid`
directly from the native patches without creating files. It preserves the VTU
cell types, connectivity, Float32 mapped points and named field arrays. Samples at
coincident coordinates keep their cell-local point IDs and values. The grid
remains valid after field updates, mesh refinement or destruction of the output
and source objects. It can be edited independently of the source.

```python
grid = compact.to_pyvista()
grid.warp_by_scalar("solution").plot(scalars="solution", show_edges=True, cmap="viridis")
```

Install PyVista separately to use this method. If PyVista cannot be imported,
`to_pyvista()` raises `ImportError`. A new conversion requires a current DoF
layout and raises `ValueError` on a stale layout or `RuntimeError` during an
active field edit.

### VTU time series

Use `DataOut().time_series(path)` to write the fields from each accepted
time step into a portable PVD collection. Create the parent directory before
opening the writer. Pass the current fields with consistent names, shapes
and point or cell associations in each call. Every physical time must be
finite and greater than the preceding time.

```python
with d.DataOut().time_series("output/wave.pvd") as series:
    for time in accepted_times:
        advance_to(time)  # Update the existing displacement and velocity Functions.
        series.append(time, U=u, V=v)

frames = [{"time": frame.time, "path": frame.path} for frame in series.frames]
```

Each append writes an independent numbered VTU using the same mapping and
sampling options as `DataOut.build_patches()`. The context publishes the
PVD only after a successful exit with at least one completed frame. An
exception escaping the context discards its staged files. A successful rerun
replaces the collection and uses a new directory of frame assets.

After publication, `series.frames` lists the times and relative POSIX paths
in output order. For a download or a move to another machine, keep the PVD
and its referenced frame directory together. In ParaView, open `wave.pvd`,
choose **Apply**, then use the time controls to select a frame and color
by `U` or `V`. Writing the collection works with the native runtime alone.

### Active-cell indicators

Register a `CellData` field alongside Functions and UFL expressions using the
same triangulation and mesh generation. The point fields use the attached
DoF layout. A CellData field is a scalar in `cell_data` even when its size
equals the number of DoFs.
Cell values use Float64 in both VTU and PyVista. Each value follows its active
cell into the corresponding output cell, including on locally refined meshes.
For Q2 with `MappingQ1`, two intervals along each reference axis give nine
samples in one Lagrange quadrilateral on the original degree-one geometry.

```python
from pathlib import Path

import numpy as np
import pyvista as pv

# Use the constraint-distributed solution from the solve. For explicit
# constraints and a raw Function, distribute on a copy before exporting:
# u = d.Function(space).assign(raw)
# constraints.distribute(u)
eta = d.CellData(tria, np.arange(tria.n_active_cells(), dtype=float))
path = Path("solution-0.vtu")
write_vtu(path, solution=u, gradient=gradient, error=eta)

grid = pv.read(path)
for row, cell in enumerate(tria.active_cells()):
    assert grid.cell_data["error"][row] == eta[cell]

grid.plot(scalars="solution", preference="point", show_edges=True)
grid.plot(scalars="error", preference="cell", show_edges=True)
```

The named-field form is `d.DataOut(solution=u, gradient=gradient, error=eta)`. For explicit
registration, use `out = d.DataOut(solution=u)` followed by
`out.add_data_vector(eta, "error")`.

Output takes a snapshot of the supplied point and cell fields. Call
`build_patches()` again to refresh an explicitly built snapshot. Write each
cycle before adapting the mesh and construct a new CellData and DataOut
after adaptation. In ParaView, open the grouped `solution-*.vtu` file series
and click **Apply**. Use the time controls to select the cycle and the
coloring menu to choose the point solution or the cell indicator.

## Boundary interpolation

```text wrap
d.VectorTools.interpolate_boundary_values(dh, boundary_id, value, constraints=None, *, mapping=None)
```

Use a distributed serial scalar FE_Q or triangular P1/P2 handler. Pass a
finite real number, a scalar coordinate UFL expression such as
`ufl.dot(x, x)` with `x = ufl.SpatialCoordinate(dh.triangulation)`, or a
discrete `Function` whose space uses that exact handler, element and current
layout. Scalar [spatial callbacks](#spatial-functions) are also accepted.
The default mapping comes from
`dh.triangulation.get_default_mapping()`. Pass a
compatible `mapping=` to override it for one call. The `VectorTools`
namespace is available for supported scalar spaces in the native dimension
contexts, including embedded surfaces in `d.Dimensions(2, 3)`.

The three-argument call returns a read-only snapshot keyed by global DoF
index. It supports `len(values)`, iteration, `values[index]` and `dict(values)`. Pass one
numeric boundary ID. For example, ID `0` selects every side of an uncolored
square, while a colored side includes its own corners and any edge DoFs.
An absent ID raises `ValueError`.

Pass an open [`AffineConstraints`](#affine-constraints) object as the fourth
argument to add boundary prescriptions through the same mapped trace. This
form returns `None` and supports serial scalar FE_Q in two dimensions.

Use this snapshot to inspect prescribed values or when eliminating boundary
DoFs explicitly. Use `DirichletBC` for assembly and solves that prepare
constraints, including full-boundary selection and hanging-node relations.
Both APIs sample scalar expressions and callbacks at the same mapped support
points in global DoF order. A point callback receives one call per selected
DoF. A vectorized callback or overridden `SpatialFunction.value_list`
receives the whole selection in one call, including on a single-point trace.
For a `Function`, they gather its selected global DoF values directly.
See [constraints and assembly](#quadrature-constraints-and-assembly) for the
supported expression subset and how updates to a `Function` are captured.

The snapshot retains the exact handler and its triangulation and layout
generations. Access after mesh adaptation, DoF redistribution or renumbering
raises `ValueError`. Undistributed handlers and incompatible elements or
mappings also raise `ValueError`.

Use [explicit boundary elimination](#eliminating-prescribed-boundary-values)
on a conforming mesh or after [condensing homogeneous hanging relations](#condensing-an-assembled-system).
The [constrained assembly path](https://github.com/dealii/py-dealii/issues/19)
incorporates hanging relations and prescribed values together during assembly.

## Affine constraints

```text wrap
d.AffineConstraints()
d.DoFTools.make_hanging_node_constraints(dh, constraints)
constraints.close()
constraints.is_constrained(i)
constraints.entries(i)
constraints.inhomogeneity(i)
constraints.homogeneous()
constraints.distribute(values)
```

In the explicit step-6 path, start with an open object and populate it with
hanging relations and boundary values. The first successful population binds
it to the exact DoF handler and layout generation, even when it adds zero
rows. Populate both kinds of constraints in either order. Prescriptions
that meet at one DoF must agree, and hanging relations take precedence over
direct prescriptions. deal.II resolves chains and substitutes prescribed
masters into the offsets when you close. Closing again on the current layout
is harmless. Closing an unbound object or populating after close raises
`ValueError`, including for the closed constraints returned by assembly.

On a planar 2D space, `d.AffineConstraints(dh)` opens an empty object
on the current DoF layout. It retains the handler and lets you add
relations before closing, including when there are no hanging nodes.
For example, the following row sets `u[i] + u[j] + u[k] = 2`:

```python
constraints = d.AffineConstraints(dh)
constraints.add_constraint(i, [(j, -1.0), (k, -1.0)], inhomogeneity=2.0)
constraints.close()
```

On fresh constraints, `add_constraint(i, [j, k], weights=-1.0, inhomogeneity=2.0)`
broadcasts a scalar and `add_constraint(i, [j, k], [-1.0, -1.0], inhomogeneity=2.0)`
uses one weight per index. The default inhomogeneity is zero.
An empty pair sequence prescribes a value. You can also explicitly
populate hanging nodes and Dirichlet values on the same open object.
A custom row cannot share its constrained DoF with an existing row,
including a pending Dirichlet value. Invalid indices, unequal array
lengths, non-finite coefficients, repeated masters, self-references and
cycles are rejected without changing the open object.

To impose one scalar equation of the form bᵀu = t, supply either a dense
NumPy vector in global DoF order or sparse global indices and coefficients.
Use one of these forms on a fresh object for the same equation:

```python
dense = d.AffineConstraints(dh)
dense.add_constraint(weights, value=target)
dense.close()

sparse = d.AffineConstraints(dh)
sparse.add_constraint(indices=ids, weights=coefficients, value=target)
sparse.close()
```

The inputs must be one-dimensional and finite. Sparse indices must be
unique and in range. The object owns the supplied coefficients and records
only nonzero entries. The optional `pivot=` selects a free global DoF to
eliminate. Equations are queued until `close()`, so hanging relations,
prescribed values and explicit affine rows can be added in either order.

With ordinary constraints written as u = Cy + g, the queued equations are
reduced to (Cᵀb)ᵀy = t − bᵀg. Closure reserves requested pivots first, then
chooses the largest available reduced coefficient for each automatic pivot,
breaking ties by the lowest global DoF index. Redundant equations,
inconsistent targets and unavailable or unsafe pivots raise `ValueError`
and leave the object open. The rank and pivot tests scale with the
coefficients and targets. The final rows participate in normal distribution,
condensation and sparsity expansion. A globally supported equation can
couple distant DoFs and make the reduced matrix substantially denser.

A real UFL form with one test argument also supplies the weights. Its test
space must use the constraint object's current DoF handler. Use `dx` for a
volume integral or `ds(id)` for an integral over a marked exterior boundary.
The target is the integral value. Coefficients and constants are sampled as
one committed snapshot during `close()`. Later field edits leave the closed
rows unchanged. Use `mapping=` and `quadrature=` to select the raw integration
geometry and rule for each equation.

```python
v = ufl.TestFunction(V)
constraints = d.AffineConstraints(V.dof_handler)
constraints.add_constraint(v * ufl.dx, value=0.0)
constraints.add_constraint(v * ufl.ds(1), value=1.0, pivot=i,
                           mapping=mapping, quadrature=d.QGauss(3))
constraints.close()

solution = d.Function(V)
d.solve(a == L, solution, constraints=constraints, mapping=mapping)
```

This example assumes boundary ID 1 is marked and `i` is an eligible pivot.
Mix form-based equations with dense and sparse equations on the same open
object. Closure resolves all equations together with the existing affine
rows. A boundary integral weights each degree of freedom by its basis
integral. An unweighted boundary sum instead uses explicit algebraic weights.

Before assembly, you can combine constraints on the same planar DoF
layout. The source remains available for reuse. An open receiver stays
open for further population, and a closed receiver stays closed.

```python
constraints = d.AffineConstraints(dh)
d.DoFTools.make_hanging_node_constraints(dh, constraints)
constraints.merge(extra)
constraints.close()
```

By default, `d.MergeConflictBehavior.no_conflicts_allowed` rejects a DoF
constrained by both operands. If both constrain DoF `i` to different
values, `left_object_wins` takes the receiver's row and
`right_object_wins` takes the source's row. Set
`allow_different_local_lines=True` to allow a union of the native locally
stored index sets. Both operands must still belong to the same current
DoF layout. An open receiver copies the source's pending equations and
eliminates them at closure. A closed receiver eliminates incoming equations
as part of the merge. A failed merge leaves the receiver unchanged.

`AssembledSystem` stores its own constraint snapshot for reconstructing
the solution. Merge into your caller-owned constraints before assembly.
The system's snapshot can be inspected and applied to fields.

On a closed layout, a row represents
`u[i] = offset + sum(weight * u[master] for master, weight in entries)`.
`entries(i)` returns `None` for a free DoF, `()` for a prescribed value with no
masters, or an independent immutable tuple of `(global_master, weight)` pairs.
`inhomogeneity(i)` returns the offset (zero for a free DoF). Invalid indices
raise `IndexError` when out of range and `TypeError` for nonintegers.
`homogeneous()` returns closed constraints with the same rows and zero offsets.

With an adaptive step-6 space `V` and boundary ID 0, inspect the closed rows and
distribute them into the field `u`.

```python
s = d.Dimensions(2)
dh = V.dof_handler
constraints = s.AffineConstraints()
s.DoFTools.make_hanging_node_constraints(dh, constraints)
s.VectorTools.interpolate_boundary_values(dh, 0, 0.0, constraints)
constraints.close()

for i in range(dh.n_dofs()):
    row = constraints.entries(i)
    if row:
        print(i, constraints.inhomogeneity(i), row)
constraints.distribute(u)
```

Use the same inspection and distribution methods on `system.constraints`.
`distribute(u)` updates a compatible `Function` in place, advances its revision
once and returns `None`. A sequence of DoF values still returns a distributed
list and leaves the input sequence untouched. Open constraints, an unrelated
handler, or a stale layout after mesh adaptation, DoF redistribution or
renumbering raise `ValueError`. Distribution during a field edit raises
`RuntimeError`. Failed population or distribution preserves the inputs.

### Condensing an assembled system

```text wrap
constraints.condense(dsp)
constraints.condense(matrix)
constraints.condense(rhs)
constraints.condense(matrix, rhs)
```

In the serial 2D context, populate and close the constraints on the same
DoF handler used to build the dynamic pattern. Condense that pattern before
copying it into a compressed pattern and assembling the raw cell and boundary
contributions. Pattern condensation adds couplings and keeps the original
entries available for assembly.

```python
import dealii as d
import numpy as np

s = d.Dimensions(2)
dh = V.dof_handler
c = s.AffineConstraints()
s.DoFTools.make_hanging_node_constraints(dh, c)
c.close()
dsp = s.DynamicSparsityPattern(dh.n_dofs(), dh.n_dofs())
s.DoFTools.make_sparsity_pattern(dh, dsp)
c.condense(dsp)
sp = s.SparsityPattern()
sp.copy_from(dsp)
A = s.SparseMatrix(sp)
b = np.zeros(dh.n_dofs())
# Assemble raw contributions into A and b.
c.condense(A)
c.condense(b)
```

The separate matrix and RHS calls apply homogeneous constraints. For
inhomogeneous constraints, use `c.condense(A, b)` on a fresh raw system so
deal.II can use the original matrix for lifting. The matrix-only overload
computes the same condensed matrix for either kind of constraint, but
discards the information needed to lift a later RHS. The vector-only
overload rejects inhomogeneous constraints.

All overloads update their arguments in place and return `None`. Matrices
and RHS arrays retain the full DoF count. On the free DoFs, the joint call
computes `C.T @ A @ C` and `C.T @ (b - A @ g)` for the extension
`u = C @ y + g`. deal.II fills constrained diagonals with the mean absolute
raw diagonal and zeros the corresponding RHS entries. After solving,
call `c.distribute(u)` to reconstruct the constrained values.

The native matrix must be square, use the same current numbering as the
constraints, and contain the required couplings. Complete raw assembly
before condensing. Matrices already condensed, boundary-eliminated, or
assembled through constrained scatter reject condensation. A RHS must be
an aligned, writable, C-contiguous NumPy array of native `float64` with
shape `(dh.n_dofs(),)` and finite entries. The caller supplies its DoF
ordering and uses each raw RHS for just one elimination path. Validation
or numerical failure leaves the destinations intact.

## Fields and mutation

```text wrap
d.Function(space)
d.Constant(triangulation, value)
```

A `Function` is a UFL coefficient with a stable symbolic identity. Its
`function_space` property returns the space that owns its layout.
`u.snapshot()` returns a revision and an independent NumPy copy.
`u.assign(values)` copies a compatible real array or a field on the same
space. Within `with u.edit() as draft:`, modify the temporary array and
commit by leaving the context normally. An exception discards the edit.
A read during the edit raises `RuntimeError`.

`u.swap(other)` exchanges the owned coefficient buffers of two serial
Functions on the same live DoF layout, without copying their entries. Each
field keeps its space and UFL identity, and advances its own revision.
Earlier snapshots and captured output retain their values. An active edit
or an incompatible layout prevents the exchange. A valid self-swap does
not advance the revision.

After accepting a time step, promote the completed field by exchanging it
with the previous state. If the next iterative solve should start from the
accepted state, copy it into the solve's initial guess explicitly.

```python
u_old.swap(u_next)
u_next.assign(u_old)  # Optional initial guess for the next solve.
```

```text wrap
d.Function.plot(self, *, show_edges=False, cmap="viridis", clim=None, title="solution",
                window_size=(600, 440), component=None, mode=None, scale=None, mapping=None)
```

`u.plot()` renders the current scalar field or vector magnitude and returns
a Pillow image. Put the call last in a notebook cell or pass the image to
`display()` to show it inline. In a script, call
`u.plot().save("solution.png")` to save the preview.
Use `u.plot(mapping=d.MappingQ(3))` to show the field on an explicitly curved mesh.
It renders off screen and closes its render window after each call.
The preview uses a top-down camera on planar meshes and an isometric
camera in three-dimensional space. Set `show_edges=True` to draw element
edges. `cmap`, `clim`, and `title` set the colormap, color limits, and color
bar label. `window_size` specifies the width and height in pixels.

For a vector `Function`, `u.plot(component=0)` colors the signed first
component. Indices count physical field components from zero. These scalar
views also work for fields with fewer components than physical dimensions.
For a displacement with one component per physical dimension, use

```python
u.plot(mode="warp", scale=10, show_edges=True)
u.plot(mode="arrows")
```

The warp displays positions $x + \mathrm{scale}\,u(x)$ and colors them by
the original displacement magnitude. Its label states the scale, which
defaults to one. Arrows retain the vector direction on the original mesh
and their display lengths are proportional to magnitude. Zero vectors
produce no glyph. The `scale` option applies only to the warp. The
component index cannot be combined with an explicit mode.

The preview samples the Lagrange surface for display and keeps the mesh and
field values intact. [`DataOut.to_pyvista()`](#function-output) and native VTU
preserve high-order connectivity.
Install PyVista with `pip install pyvista` if it is unavailable. Stale
layouts raise `ValueError`. Reading during a field edit raises `RuntimeError`.

Changing coefficients or constants preserves compiled artifacts while
refreshing sampled values. `c.value` and `c.snapshot()` return copies, and
`c.assign(value)` preserves the symbolic shape.

A space retains its triangulation generation and handler layout generation.
After a mesh change, DoF redistribution or DoF renumbering, old fields and
runtime operands reject operations that access the stale layout with
`ValueError`. Build a fresh space, reconstruct the boundary conditions
and UFL forms, and initialize its fields against the current DoF layout.
Spaces on other handlers stay valid after renumbering a handler on their
shared triangulation.

## Pointwise fields and expressions

```python
values = u.at(points)
gradients = u.gradient_at(points)
hessians = u.hessian_at(points)
energy = d.evaluate(ufl.inner(ufl.grad(u), ufl.grad(u)), points)
```

Use a physical point with shape `(spacedim,)` or an ordered batch with
shape `(n, spacedim)`. The methods accept a mapped geometry through
`mapping=` and default to the mesh mapping. An individual point returns
the field or expression shape, and a batch adds the leading point axis.
Gradients append one physical derivative axis. Hessians append two.
Vector components and tensor axes retain UFL order.

`evaluate` and `Dimensions(dim, spacedim).evaluate` accept supported UFL
expressions on a concrete deal.II triangulation. Use current Functions
and Constants from that domain. Each call samples committed operand
values and uses the existing pointwise compiler. `gradient_at` and
`hessian_at` read native physical derivatives directly, including
Hessians outside the symbolic expression subset.

At an interface, use `cell=` to select an incident active cell when the
field is discontinuous or the requested derivative may depend on the side.
With `traces="all"`, each point returns one row per incident active cell,
ordered by active cell index. A batch produces a list of these arrays.
With `traces="average"`, the result is the arithmetic mean of the traces.
For a nonlinear UFL expression, evaluate each side before taking the mean.
For example, the mean of the squared gradient norms uses both one-sided
norms. Use an explicit trace whenever no single default is available.
Missing facet data, outside points and stale layouts raise errors.

## Spatial functions

```text wrap
d.SpatialFunction()
d.SpatialFunction.from_ufl(expression, *, cache_dir=None, compiler="c++")
d.SpatialFunction.value(self, x, component=0)
d.SpatialFunction.value_list(self, X, component=0)
d.SpatialFunction.gradient(self, x, component=0)
d.SpatialFunction.gradient_list(self, X, component=0)
d.SpatialFunction.hessian(self, x, component=0)
d.SpatialFunction.hessian_list(self, X, component=0)
d.vectorized(callback)
```

Use plain Python functions or callable objects for pointwise scalar data.
For a reusable class, subclass `s.SpatialFunction` with
`s = d.Dimensions(dim, spacedim)`. The base class is available for every valid
pair, including contexts with no native mesh implementation. The module-level
names select `(2, 2)`. Use `d.Function(V)` for a discrete UFL coefficient.

Point evaluation receives a NumPy vector of shape `(spacedim,)` in physical
coordinates and returns a scalar. The inherited `value_list` calls `value` once
per row, passing along `component`. Override `value_list` to evaluate an entire
batch of shape `(n, spacedim)` in one call. A standalone batch function can use
`@s.vectorized` or `s.vectorized(callback)`. Both batch forms return one scalar
per row in input order, with shape `(n,)` even for one point.

```python
import numpy as np
import dealii as d

s = d.Dimensions(2)

def rhs(x):
    return 4 * np.sum(x**4)

@s.vectorized
def rhs_batch(X):
    return 4 * np.sum(X**4, axis=1)

def g(x):
    return x @ x

class BoundaryValues(s.SpatialFunction):
    def value(self, x, component=0):
        return g(x)

@s.vectorized
def g_batch(X):
    return np.sum(X**2, axis=1)
```

After reinitializing FEValues with quadrature points enabled, evaluate these
functions directly with `rhs(fe.quadrature_points[0])`,
`rhs_batch(fe.quadrature_points)`, `g_batch(fe.quadrature_points)` or
`BoundaryValues().value_list(fe.quadrature_points)`.

The batch adapter and the inherited `value_list` provide read-only
`float64` snapshots of the points that callbacks can retain. Inputs and
outputs must use real integer or floating dtypes and be finite as `float64`.
Invalid dtypes raise `TypeError`, and invalid shapes or nonfinite values
raise `ValueError`. A contextual evaluator also rejects mismatched pairs
with `ValueError` before invoking the callback. Exceptions from user code
propagate unchanged. See the [callback evaluator contract](../spatial-function-contract.md)
for runtime integrations.

For an analytic scalar field, implement `gradient` and `hessian` for the
physical Cartesian derivatives you need. The gradient has shape `(spacedim,)`
and the Hessian has shape `(spacedim, spacedim)`. Hessian entry `[i, j]` is the
mixed partial with respect to coordinate axes `i` and `j`. For an embedded
context such as `d.Dimensions(2, 3)`, both derivatives use all three physical axes.

```python
class ExactSolution(s.SpatialFunction):
    def value(self, x, component=0):
        return 2*x[0]**2 + 3*x[0]*x[1] + 9*x[1]**2

    def gradient(self, x, component=0):
        return np.array([4*x[0] + 3*x[1], 3*x[0] + 18*x[1]])

    def hessian(self, x, component=0):
        return np.array([[4., 3.], [3., 18.]])

exact = ExactSolution()
gradient = exact.gradient([0.25, 0.5])
hessians = exact.hessian_list([[0.25, 0.5], [0.5, 0.25]])
```

The inherited lists call their corresponding point method once per row.
Override `gradient_list` or `hessian_list` to evaluate the entire batch in
one call. The result shapes are `(n, spacedim)` and
`(n, spacedim, spacedim)`, including single-point and empty batches.
An override receives the empty batch, while the pointwise fallback makes
zero point calls for an empty batch.

Derivative methods accept only integer component `0`. A non-integer
component raises `TypeError`, and another integer raises `ValueError`.
Direct methods and the batch evaluator pass read-only, owned-coordinate
snapshots to derivative implementations and return independent `float64`
arrays. Coordinates and results follow the dtype, shape and finiteness
checks above. A requested derivative without an implementation raises
`NotImplementedError` naming the operation. Implementing only a batch
method supplies that batch operation. Value-only data remain valid for
consumers that request values. Evaluating a derivative uses the explicit
implementation and works without a mesh or a JIT compiler.

### Compile a UFL scalar field

Use `s.SpatialFunction.from_ufl(expression)` to evaluate a scalar UFL
expression and its physical derivatives at arbitrary points. The adapter
accepts spatial coordinates, real literals and `d.Constant` objects bound
to the expression's domain. A domain-free UFL literal such as `ufl.as_ufl(2)`
uses the dimensions of `s`. For an expression with a domain, its dimensions
must match `s` and every term must use the same domain.

```python
import dealii as d
import ufl

s = d.Dimensions(2)
tria = s.Triangulation()
s.GridGenerator.hyper_cube(tria, -1.0, 1.0)
x = ufl.SpatialCoordinate(tria)
y = x - ufl.as_vector((-0.5, 0.5))
u = ufl.exp(-ufl.dot(y, y) / (1 / 8)**2)
exact = s.SpatialFunction.from_ufl(u)
forcing = s.SpatialFunction.from_ufl(u - ufl.div(ufl.grad(u)))
points = [[-0.5, 0.5], [-0.44, 0.53]]
gradients = exact.gradient_list(points)
hessians = exact.hessian_list(points)
rhs = forcing.value_list(points)
```

The first nonempty call for each operation compiles or loads its own
kernel and later calls reuse it. Requesting the value of `forcing` lowers
the second derivatives in its expression. Each batch uses the native
pointwise entry point and preserves point order and physical output shape.
Only component `0` is valid. `cache_dir` defaults to `py-dealii` under the
user's cache directory and `compiler` names the C++17 compiler. A kernel
domain or floating-point failure raises `FloatingPointError`.

Form arguments, measures, free indices, nonscalar outputs and unbound UFL
constants raise `ValueError`. Discrete coefficients require cell-based
sampling, and quantities such as `FacetNormal` require a real cell or face.
Pass the symbolic Gaussian `u` directly to a coordinate `DirichletBC`.

The adapter retains its UFL expression and domain. It samples current
`d.Constant` values once per batch. Refining the same triangulation keeps
analytic point evaluation valid. When replacing the triangulation, recreate
the coordinates and any constants from the new domain and call `from_ufl`
again. Rebuild any discrete spaces and boundary conditions after adaptation.

## Cell data and mesh marking

```text wrap
d.CellData(tria, values=None)
tria.cell_diameters()
d.GridTools.minimal_cell_diameter(tria, *, mapping=None)
d.GridTools.maximal_cell_diameter(tria, *, mapping=None)
tria.hmin
tria.hmax
d.GridRefinement.refine_and_coarsen_fixed_number(tria, eta, *, refine_fraction, coarsen_fraction)
d.GridRefinement.refine_and_coarsen_fixed_fraction(tria, eta, *, refine_fraction, coarsen_fraction)
```

`tria.cell_diameters()` captures the native deal.II diameter of each active
cell in active-cell index order. Use `diameters ** 2 * gradient_norms` to
scale a current `CellData` field on the same mesh. Both operations return
fresh cell data. Multiplication checks the mesh and generation of each operand.

`tria.hmin` and `tria.hmax` reduce the current active-cell diameters directly
in deal.II, without creating an array of cell values. Each property uses the
triangulation's default mapping. Pass a compatible mapping explicitly to the
`GridTools` functions. These diameters use the mapped vertices and may
underestimate the diameter of a severely distorted or curved cell. A cell
diameter measures its extent across vertices, distinct from its shortest edge.
Empty triangulations raise `ValueError`. The public scope covers serial
triangulations in the supported dimensions, including embedded cells.

`ufl.CellDiameter(tria)` supplies the same constant value to compiled cell
integrals in local and global assembly. Exterior integrals and coordinate-only
expressions do not accept this input.

`CellData` retains `tria` and its current geometry generation. Omitting
`values` gives one zero per active cell. A real numeric array of shape
`(n_active_cells, *value_shape)` is copied in deal.II's
`active_cell_index` order, including for cells at different levels.
`len(eta)` returns the number of active cells. `eta.shape` includes the
cell axis and `eta.value_shape` contains only the component axes.
Read or assign `eta[index]` with a zero-based nonnegative integer, or
`eta[cell]` with a current active triangulation or DoF cell from the same
mesh. Inactive cells, foreign cells and stale handles raise an error.
Reading a vector or tensor value returns an independent snapshot. Assign a
value of the same shape to change the stored cell data.
Executing adaptation invalidates all existing `CellData` for the mesh
even when the active-cell count stays the same.

Storage is native double by default. A float32 input keeps native float
storage, as does the native Kelly indicator path. Assignment rounds to
the stored precision. `np.asarray(eta)` returns an independent writable
float64 snapshot. An explicit `dtype` selects the snapshot's dtype, and
`copy=True` is supported on NumPy 2. `copy=False` raises `ValueError`
because a view would bypass generation checks. Earlier snapshots survive
changes to the data or mesh. Signed and nonfinite values can be stored for
general cell output.

Elementwise NumPy operations align the value axes of datasets on the same
current mesh. A scalar field divides a vector or tensor field one cell at
a time. Reductions over value axes retain the cell association. Reductions
that include the cell axis and Boolean comparisons return ordinary NumPy
values. Use `eta.component(i, ...)` to select value indices explicitly.
Keep the first axis for cells, analogous to the entity-first convention
for face data, with each field bound to its own entity order.

For masked division, choose the missing-measure policy explicitly on
snapshots. For example, given a vector field `directional` and scalar
`measures` on the same mesh, use `np.divide` with an initialized array
to mark missing values, then wrap the result.

```python
raw = np.asarray(directional)
denominator = np.asarray(measures)[:, None]
rates = np.divide(raw, denominator, out=np.full_like(raw, np.nan),
                  where=denominator > 0)
directional_rates = d.CellData(directional.triangulation, rates)
```

Both marking functions require current scalar `CellData` on the supplied mesh.
Indicators must be finite and nonnegative. Fractions are in `[0, 1]` and
their sum is at most one. Empty meshes are accepted. Both strategies support
refinement marking on triangles with `coarsen_fraction=0`. A positive
coarsening fraction or `cell.set_coarsen_flag()` on a triangle raises
`ValueError` before changing flags.

- Fixed-number marking targets fractions of the active-cell count. deal.II
  rounds the requested counts down and uses inclusive thresholds, so ties
  can increase the actual counts. All-zero criteria suppress refinement.
  A nonzero coarsening count can flag all tied zeros.
- Fixed-fraction marking targets fractions of the accumulated criterion,
  using deal.II's default L1 norm (the sum of the supplied indicators).
  The native L2 option is available in C++. For the common bulk criterion
  based on squared errors, supply squared indicators to this Python API.
  The sum must be finite. deal.II uses sorted thresholds and an iteration-order
  limit for refinement when values tie. All-zero criteria produce no flags.
  If a bulk target needs every entry, all eligible entries are marked for
  that operation.
- Both functions use deal.II's default cell-count limit (the unsigned maximum).
  Each successful call replaces the previous flags. Refinement takes
  precedence if a call selects the same cell for both operations. Inspect `cell.refine_flag` and `cell.coarsen_flag` and edit the
  flags before execution. Marking preserves the geometry, DoF layout and field
  values. A change to the flags invalidates any prepared transfer.
- Coarsening flags are requests. Preparation can remove unsatisfiable marks,
  including on coarse cells and incomplete sibling groups. Execution
  coarsens only complete groups of siblings allowed by mesh regularity.

The [marking example](../../examples/adaptation/mark_cells.py) builds a
concentrated indicator in Python and runs both strategies.

```sh
python examples/adaptation/mark_cells.py
```

## Kelly error indicators

```text wrap
d.ComponentMask(values)
d.KellyErrorEstimator.estimate(u, *, mapping=None, quadrature=None,
                               components=None, component_mask=None)
```

Pass a constraint-distributed scalar `FE_Q` or homogeneous vector Q1 or Q2
`Function` on a two-dimensional quadrilateral mesh, or a scalar P1 or P2
function on a triangular mesh. The operation reads one snapshot of `u` and returns
`CellData` owned by the current triangulation. Use `eta[cell]` to read the
indicator for an active DoF cell, or `np.asarray(eta)` to copy all indicators
in active-cell index order. Native float precision is preserved through
grid marking. The operation is also available on `d.Dimensions(2)`.

The default uses all field components. Pass zero-based indices with
`components=[0]` or a reusable Boolean selection with
`component_mask=d.ComponentMask([True, False])` for the first component of
a two-component field. Select at least one component, with no duplicate
indices, and use only one selector. The mask length must equal the number
of finite-element components. The same mask type is available on dimensions
contexts. deal.II combines the selected contributions into one indicator
per cell.

The mapping defaults to the triangulation's linear mapping. Pass a compatible
`mapping=` to override it. The default face rule is `QGauss(degree + 1)` and
the optional `quadrature=` sets the number of points on each face or subface.
The native estimator handles hanging interfaces directly. After a solve,
pass the reconstructed solution so the values on hanging DoFs obey their
constraints. For manually assigned values, distribute the appropriate
constraints before estimating.

The step-6 configuration uses the jump of the normal derivative, default
cell-diameter weighting and an empty Neumann boundary map. A flux indicator
for variable diffusion can instead jump the coefficient-weighted normal
derivative. An exact error norm compares the discrete field with a reference
solution. Stale layouts raise `ValueError`, active edits raise `RuntimeError`
and unsupported elements or cells raise `NotImplementedError`.

The [Kelly refinement example](../../examples/adaptation/kelly_refine.py)
prints the indicators, marks the active mesh and executes refinement. Its
indicator vector norm is approximately `1.097738` and refinement increases
the active-cell count from four to ten.

```sh
python examples/adaptation/kelly_refine.py
```

## Cellwise gradient approximation

```text wrap
d.DerivativeApproximation.approximate_gradient(solution, *, component=0, mapping=None)
```

Pass a scalar `FE_DGQ` field or a constraint-distributed scalar or
homogeneous vector `FE_Q` field on a planar quadrilateral mesh. A
compatible degree-one mapping overrides the default linear mapping.
The optional zero-based component selects one field component for the
reconstruction. The operation is also available on `d.Dimensions(2)`.

The result is mesh-bound `CellData` in active-cell index order, with the
native float precision preserved. Each value is the unscaled Euclidean
norm of the gradient reconstructed from neighboring cell midpoint values.
Pointwise UFL differentiation and Kelly face jumps measure different
quantities. Apply any cell-size weighting separately before marking for
refinement.

Coarse and fine active neighbors both participate. For DG, the
reconstruction uses the midpoint value from each cell's own polynomial,
including where the traces across a face differ. A cell with insufficient
independent midpoint directions raises `ValueError`.

For the two-dimensional [deal.II step-12 adaptation](https://github.com/dealii/dealii/blob/v9.8.0/examples/step-12/step-12.cc#L522-L545),
scale the reconstructed norm by the squared cell diameter before marking.
Create a fresh DoF layout and solution field after adapting the mesh.

```python
grad_norm = d.DerivativeApproximation.approximate_gradient(solution)
eta = tria.cell_diameters() ** 2 * grad_norm
d.GridRefinement.refine_and_coarsen_fixed_number(
    tria, eta, refine_fraction=0.3, coarsen_fraction=0.1
)
tria.execute_coarsening_and_refinement()
```

## Exact error norms

Use `errornorm` for one global scalar and `errornorms` for a dictionary of
global scalars in the requested order. Both are available on
`s = d.Dimensions(2)` and as the module-level 2D shortcuts.

```text wrap
d.errornorm(exact, u, norm, *, quadrature=None, mapping=None)
d.errornorms(exact, u, norms, *, quadrature=None, mapping=None)
```

```python
s = d.Dimensions(2)
e_h1 = s.errornorm(exact, u, "H1")
errors = s.errornorms(exact, u, norms=["L2", "H1_seminorm", "Linfty"])
```

The names are `"L2"`, `"H1"`, `"H1_seminorm"` and `"Linfty"`. An empty
request, a repeated name or an unsupported name raises `ValueError` before
traversing the mesh. The batch shares one coefficient snapshot and one
active-cell traversal. On each cell it shares physical samples among the
norms using the same rule.

On the supported serial 2D scalar Q1 and Q2 quadrilateral spaces, the
[step-7](https://dealii.org/9.8.0/doxygen/deal.II/step_7.html) defaults use
`s.QGauss(p + 1)` for L2, full H1 and the H1 seminorm, and
`s.QIterated(s.QTrapezoid(), 2*p + 1)` for Linfty, where `p` is the
polynomial degree. Requesting both families uses two point sets per cell.
An explicit compatible `quadrature=` uses one rule for the entire request.
For a Q1 field on planar quadrilaterals, `errornorm`, `errornorms` and
`VectorTools.integrate_difference` also accept a curved `MappingQ`. Pass
the same mapping as in assembly and choose the error quadrature separately
to check convergence of the norm under quadrature refinement.
Other reference cell types and dimension pairs are outside the scope of
these operations. Linfty reports the largest absolute error at the sampled
points. The continuous supremum can be larger.

Use the `VectorTools` calls for individual cell contributions and their
global reduction.

```text wrap
vt = s.VectorTools
vt.integrate_difference(u, exact, *, quadrature, norm, mapping=None)
vt.compute_global_error(tria, errors, norm)
```

Both operations are also available on `d.VectorTools`. The supported norms
are `vt.L2_norm`, `vt.H1_norm`, `vt.H1_seminorm` and `vt.Linfty_norm`.
Pass a scalar FE_Q `Function` on a serial quadrilateral mesh.
The global wrappers follow the same field, mapping and exact-solution
contracts. Distribution of constraints belongs to the caller. Integration reads a
snapshot of the current coefficient vector, uses the function's DoF handler
and defaults to `tria.get_default_mapping()`. Pass a compatible `mapping=`
to select it explicitly.

The exact solution can be a `SpatialFunction`, a pointwise Python callable
or a callable adapted with `s.vectorized(...)`. The L2 and Linfty norms
read values, the H1 seminorm reads physical gradients and the full H1 norm
reads both. Supply `gradient` or `gradient_list` on a `SpatialFunction` for
the H1 operations. Missing derivatives raise `NotImplementedError`.
Callbacks receive read-only physical points. Callback exceptions propagate
and invalid output types, shapes or non-finite samples raise an exception.
An active coefficient edit raises `RuntimeError` when taking the snapshot.
Mesh or DoF layout changes that invalidate a snapshot or occur during an
exact-solution callback raise `ValueError`.

The required `quadrature=` prescription is resolved on the volume
reference cell. Custom rule points must lie in that cell. For integral
norms the rule must yield finite, real cell norms. Linfty takes the
maximum absolute difference sampled at the specified points, with no
quadrature weight or JxW factor. A rule with endpoints, such as
`s.QIterated(s.QTrapezoid(), 3)`, also samples the cell vertices.

The returned `CellData` owns one double-precision deal.II result per active
cell, in `active_cell_index` order. The C++ step-7 example uses
`Vector<float>` for this storage. Reduce cellwise norm values directly
with the matching norm. For L2, H1 and the H1 seminorm the reduction is
the Euclidean norm of the cell values. For Linfty it is their maximum.
Other `CellData` is accepted when it belongs to the supplied triangulation
and current mesh generation and contains finite, nonnegative cell norms.
The caller supplies the norm used to produce those values. Unsupported
norms and foreign or stale cell data raise `ValueError`.

To plot the local L2 contributions, retain the `CellData` and attach it to
the field output before adapting the mesh. This example uses PyVista.

```python
vt = s.VectorTools
local_l2 = vt.integrate_difference(u, exact, quadrature=s.QGauss(p + 1), norm=vt.L2_norm)
grid = s.DataOut(solution=u, error=local_l2).to_pyvista()
grid.plot(scalars="error", preference="cell", show_edges=True)
```

## Fixed point probes

`d.PointEvaluation(V, points, *, mapping=None)` locates physical probe
coordinates once on a serial planar mesh with a scalar or vector
`FE_Q` space. Use an array of shape `(n, spacedim)`. The plan keeps the
original point order and repeated requests. The triangulation's linear
mapping is the default.

```python
probes = d.PointEvaluation(V, detector_coordinates)
for p in pressure_frames:
    samples = probes.evaluate(p)
```

Each result is an independent array with one leading point axis and the
field value shape. Updating coefficients through assignment or editing
keeps the plan and changes the next result. Rebuild the plan after mesh,
geometry, DoF numbering or mapping changes. For one-off physical queries,
use `p.at(points)`.

Read `probes.found` for the boolean mask in input order. Missing points
raise `ValueError` on evaluation by default. Use
`probes.evaluate(p, missing="nan")` to fill each missing row with NaN.
An interface point samples the same default cell as `p.at(points)`
for a continuous field.

## Quadrature extrema

```text wrap
d.quadrature_max(expression, *, quadrature, mapping=None)
d.quadrature_min(expression, *, quadrature, mapping=None)
d.cell_max(expression, *, quadrature, mapping=None)
d.cell_min(expression, *, quadrature, mapping=None)
```

On a serial planar mesh, use the module or `d.Dimensions(2)` to reduce
samples of a real scalar UFL expression. The expression supplies the
triangulation and any discrete operands. Fields in an expression share a
current DoF handler. Coordinates, constants, and scalar expressions of
field values and physical gradients also work. In this example `u` is a
vector-valued discrete field.

```python
speed = ufl.sqrt(ufl.inner(u, u))
maximum_speed = d.quadrature_max(speed, quadrature=d.QGauss(2))
cell_speed = d.cell_max(speed, quadrature=d.QGauss(2))
```

The named or explicit quadrature resolves on each cell's reference entity.
`mapping=` selects the physical sample points and gradient transformation.
The operations discard quadrature weights and JxW. The largest or smallest
sample depends on the selected points and may differ from a continuous
extremum between those points. For manual evaluation, use `FEValues` with
that same rule and apply NumPy's reduction to the samples.

The global operations return floats. The cellwise operations return
`CellData` ordered by current active-cell index, usable with either a cell
or an integer index. Sampling uses one committed operand snapshot.
An empty mesh selection, nonfinite sample or stale layout raises an error.
Mesh refinement or coarsening invalidates previously returned `CellData`.

## Rebinding forms after adaptation

`d.rebind(form, replacements)` and `s.rebind(form, replacements)` rebuild
rank-one and rank-two UFL forms after refining or coarsening the same
triangulation and redistributing its DoFs. Provide the current spaces and
fields after you have completed solution transfer.

```python
new_mass = s.rebind(mass, {V: V_new})
new_load = s.rebind(load, {V: V_new, u_previous: u_transferred})
```

For a rank-one load, `{u_previous: u_transferred}` can also identify the
test space if the old field belonged to the old test space and the replacement
identifies a unique new space. Supply the space explicitly when different
replacement fields suggest different test spaces. Constants on the same
triangulation remain live. You can also replace a constant explicitly with
another constant of the same shape on that triangulation.

The result preserves UFL argument numbers and parts, integral types,
subdomain IDs and quadrature metadata. Coordinates and geometric terms use
the same symbolic domain of the adapted triangulation. Transfer field values
before rebinding and rebuild matrices, constraints, preconditioners and solver
state on the new layout. Old forms and fields continue to refer to their
original layouts.

## Quadrature sample point clouds

Export committed `QuadratureData` as
physical points with `data.to_vtk("stress")` or `data.to_pyvista("stress")`.
Each sample becomes a vertex in the order of the stored cells and quadrature
points. The point arrays `active_cell_index` and `quadrature_index` identify
the originating cell and its zero-based sample index. Each MPI rank gets
the points for its locally owned cells.

```python
import numpy as np
import dealii as d

tria = d.Triangulation()
d.GridGenerator.hyper_cube(tria)
data = d.QuadratureData(tria, d.QGauss(2), shape=(2, 2))
with data.edit() as stress:
    stress[...] = np.array([[2.0, 0.3], [0.7, 1.0]])

cloud = data.to_pyvista("stress")
cloud.save("stress.vtp")
stress = cloud.point_data["stress"].reshape(-1, 3, 3)[:, :2, :2]
```

The exporters use the triangulation's current default mapping unless you
supply `mapping=`. Move the mesh and export again to capture the new physical
coordinates. Previously exported arrays retain their values and coordinates.
After topology or ownership changes, create a current `QuadratureData`.

Scalar samples yield one component. Spatial vectors use three components,
with zero padding in two dimensions. Spatial tensors use nine row-major
components, with the two-dimensional tensor in the upper-left block.
Other sample shapes retain their flattened components in row-major order.
`to_vtk()` returns a `vtkPolyData` and imports VTK when called.
`to_pyvista()` returns a `pyvista.PolyData` and imports PyVista when called.

## Quadrature, constraints and assembly

```text wrap
d.QGauss(n)
d.QGaussLobatto(n)
d.QMidpoint()
d.QTrapezoid()
d.QSimpson()
d.QIterated(base, repeats)
d.Quadrature(points, weights)
d.DirichletBC(space, value, boundary)
d.assemble(form, *, backend="dealii", mapping=None, quadrature=None, cache_dir=None, compiler="c++")
d.assemble_system(a, L, bcs=(), *, constraints=None, backend="dealii", mapping=None, quadrature=None, cache_dir=None, compiler="c++")
dealii.assembly.assemble_residual(form, constraints, *, mapping=None, quadrature=None, cache_dir=None, compiler="c++")
dealii.assembly.assemble_tangent(form, constraints, *, mapping=None, quadrature=None, cache_dir=None, compiler="c++")
dealii.assembly.assemble_nonlinear_system(tangent, residual, constraints, *, mapping=None, quadrature=None, cache_dir=None, compiler="c++")
d.SystemAssembler(space, bcs=(), *, backend="dealii", mapping=None)
builder.add(cell, matrix, rhs)
builder.finalize()
d.AssembledSystem(matrix, rhs, constraints)
```

Manual cell assembly with `s.SystemAssembler(V, bcs=...)` is available in
`d.Dimensions(2)` and `d.Dimensions(3)`. Iterate over `V.active_cells()`
and pass each DoF cell with its local matrix and load to `builder.add`. The
builder validates the dimension pair, handler and layout and applies the
prepared constraints during native scatter. `finalize()` returns an
`AssembledSystem` for `s.solve`.

Rank-zero volume groups can read physical Hessian components of continuous
scalar `FE_Q` coefficients on affine planar quadrilaterals with a degree-one
mapping. `ufl.div(ufl.grad(u_high))` traces those components to obtain the
cell Laplacian. Use `u_high.dx(i).dx(j)` for a single component.

```python
volume = (1 + ufl.div(ufl.grad(u_high))) * w * ufl.dx
total = d.assemble(volume, quadrature=rule)
local = d.LocalAssembler(volume, quadrature=rule)
cells = [local.cell(cell) for cell in u_high.function_space.active_cells()]
```

The global and local paths sample the same physical Hessians at cell
quadrature points. Supplying the same rule gives the same cell contributions
in both paths.

Scalar Q and DGQ coefficients can have their own current DoF handlers on
the same triangulation as the form arguments. Cell and exterior assembly
use a common physical cell and quadrature for each group. Each coefficient
is read in its own local basis and global numbering. The test and trial
arguments still share a DoF handler. Boundary conditions, constraints and
outputs use that argument layout.

```python
saturation_space = d.FunctionSpace(V.triangulation, "DG", 0)
saturation = d.Function(saturation_space)
u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
a = (1.0 + saturation) * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
weighted_operator = d.assemble(a)
```

A reused bound form samples the latest coefficients assigned to its fields.
After redistributing or renumbering a handler, create a current space and
field and rebuild the form that uses it. Mesh changes also require current
spaces and forms. A matching lowered expression and kernel layout can
reuse the compiled pointwise artifact across different numberings and
coefficient values. MatrixFree actions require a common handler for all
field inputs.

`QGauss(n)` requests a Gauss-type reference-cell rule. Quadrilaterals
use `n` points per axis and triangles use the native simplex rule of order
`n`. The automatic rule uses a polynomial degree bound on affine cells.
For a nonpolynomial form it uses the largest element degree plus two.
Nonaffine polynomial forms use at least that order and one above their
affine rule. Use one explicit rule throughout numerical comparisons.

All quadrature constructors are available on the module and on every
`Dimensions` context. They describe rules independently of the context.
The integration entity determines the reference cell and the number of
reference axes. A triangle edge uses the line rule on `[0, 1]`, and a
tetrahedron face uses the triangle rule. A line cell itself also uses one
reference axis.

`QGaussLobatto(n)` requires at least two points per axis. The midpoint,
trapezoid, Simpson and Gauss–Lobatto rules form native tensor products on
hypercubes. `QIterated(base, repeats)` divides each reference axis of a
positive-dimensional hypercube into that many equal intervals. It uses
the native line rule on every interval and combines the weights at shared
endpoints. For example, `QIterated(QTrapezoid(), 3)` yields four nodes per
axis, including the endpoints. Orders and repeat counts must be integers
in the native range. Incompatible cell types and sizes that overflow
native storage raise an exception.

`Quadrature(points, weights)` takes real integer or floating-point
array-like inputs with shapes `(n, integration_dimension)` and `(n,)`,
with `n > 0`. It copies C-order, Fortran-order and strided inputs to
C-contiguous, native-endian float64 storage and checks finiteness after
conversion. The `points` and `weights` properties give read-only views
of that snapshot. Coordinates and weights use the deal.II reference
entity, for example `[0, 1]^2` for the unit square or the triangle
with vertices `(0, 0), (1, 0), (0, 1)` and area `1/2`. Supply a separate
one-coordinate rule for a 2D face. Explicit quadrature preserves order
and finite signed weights exactly after conversion. Store reference
weights and leave the physical measure to the integration operation.

An explicit base for `QIterated` must have shape `(n, 1)`, points on
`[0, 1]` and weights summing to one within `1e-13`. If both endpoints
are present, each must appear once so deal.II can combine their weights.
The [cell](#cell-evaluation) and [facet evaluators](#face-and-subface-evaluation),
UFL assembly and form-based solves use the
[internal quadrature resolver](../contracts.md#quadrature-resolver).
The [Kelly estimator](#kelly-error-indicators) accepts `QGauss`.

Pass `mapping=` to choose a map compatible with the triangulation's reference
cell. The defaults are Q1 on quadrilaterals and linear simplex geometry on
triangles. The selected mapping determines the integration geometry and
the points used for prescribed boundary values.

On a serial 2D quadrilateral mesh, `assemble` accepts curved `MappingQ`
for rank-zero forms without discrete fields and for scalar Q1 forms.
`assemble_system` and linear `solve` use the same mapping for scalar Q1
forms and Dirichlet interpolation. Use a degree-one mapping for other
finite element field assembly and solve paths. Cell and exterior integrals use
physical points, gradients, outward normals and `JxW` from the supplied
geometry. Geometry-only forms need no function space or DoF handler.
A named rule such as `QGauss(4)` can serve cell and face terms in the
same form. An explicit point rule must match the integration entity.
Without a supplied rule, integral metadata can set the order. The fallback
uses at least `mapping.degree + 2` Gauss points per direction and does not
guarantee exact integration on curved cells. The compiler handles the same
physical-coordinate and basis inputs on linear and curved cells.
Reference-map tensors such as the UFL Jacobian are outside that contract.

```python
tria = d.Triangulation()
d.GridGenerator.hyper_ball(tria)
mapping = d.MappingQ(3)
rule = d.QGauss(4)
area = d.assemble(1 * ufl.dx(domain=tria), mapping=mapping, quadrature=rule)
perimeter = d.assemble(1 * ufl.ds(domain=tria), mapping=mapping, quadrature=rule)
```

`DirichletBC` accepts a numeric boundary ID or `"on_boundary"`. Use a real
number, a coordinate UFL expression or a discrete `Function` for scalar data.
For vector spaces, pass one real value per component.
`assemble` evaluates the raw functional, vector or matrix for a rank-zero,
rank-one or rank-two UFL form, respectively. `assemble_system` applies
closed constraints with joint matrix and right-hand-side assembly, including
the lifting needed for nonzero boundary values.

In serial 2D, scalar linear and bilinear forms can combine cell terms
(`dx`) and exterior terms (`ds` and `ds(id)`). On each active exterior
face, assembly adds untagged terms and terms matching the face's current
boundary ID, including ID zero. An absent ID contributes zero. The
integrand uses physical outward normals from the selected mapping. A
Neumann flux contributes to the right-hand side. A Robin term can also
contribute to the operator. Essential values are prescribed through
`DirichletBC`, which participates in lifting the full operator.

For a mesh with boundary IDs 0, 1 and 2, the following solves with
Dirichlet data on 0, a Neumann load on 1, and a Robin operator term on 2.

```python
p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
a = (ufl.inner(ufl.grad(p), ufl.grad(v)) + p * v) * ufl.dx
a += alpha * p * v * ufl.ds(2)
L = f * v * ufl.dx + flux * v * ufl.ds(1)
bc = d.DirichletBC(V, prescribed_value, 0)
rule = d.QGauss(V.finite_element.degree + 1)
system = d.assemble_system(a, L, bcs=[bc], quadrature=rule)
report = d.solve(a == L, u, bcs=[bc], quadrature=rule)
```

Pass a complete closed [`AffineConstraints`](#affine-constraints) object
on the current DoF layout to `assemble_system(..., constraints=c)` or to
the linear equation overload `solve(a == L, u, constraints=c)`. Include
any required hanging-node rows on adaptive meshes and populate essential
boundary values on the same object before closing. Here `i` is a DoF with
no hanging or essential relation and `j` and `k` are its masters.

```python
dh = V.dof_handler
c = d.AffineConstraints(dh)
d.DoFTools.make_hanging_node_constraints(dh, c)
d.VectorTools.interpolate_boundary_values(dh, 0, prescribed_value, c)
c.add_constraint(i, [(j, 0.5), (k, 0.5)])
c.close()
system = d.assemble_system(a, L, constraints=c, quadrature=rule)
report = d.solve(system, u)
```

A closed empty object requests unconstrained assembly. Omitting
`constraints` or passing `None` uses automatic hanging-node relations
and the supplied `bcs`. To combine a custom row with essential values,
populate them on the explicit object as shown above. If you evaluate a
coordinate expression or callback for boundary values, use the same
mapping instance for assembly. When `mapping` is omitted, assembly
reuses that instance. The system keeps a snapshot of the rows used to
expand its matrix, lift its load and reconstruct the solved field.

With an explicit prescription, every integral in the form or form pair
uses that prescription. Named and iterated rules resolve on each
integration entity, subject to their reference-cell compatibility.
`Quadrature(points, weights)` must have the integration dimension of
every integral. A mixed `dx`/`ds` form or pair requires a named or
iterated rule compatible with both entities. Assembly uses the supplied
points and weights in order, even when the rule underintegrates the form.
The following compares UFL and FEValues mass tensors on a single unit
square with a Q1 space `V`.

```python
rule = d.Quadrature([[0.75, 0.2], [0.1, 0.6]], [0.7, 0.3])
cell = next(iter(V.active_cells()))
fv = d.FEValues(V, rule)
fv.reinit(cell)
mass = ufl.TrialFunction(V) * ufl.TestFunction(V) * ufl.dx
local_mass = d.LocalAssembler(mass, quadrature=rule).cell(cell)
np.testing.assert_allclose(local_mass, fv.shape_values.T @ (fv.JxW[:, None] * fv.shape_values))
```

Under automatic selection, the volume terms in a system share a
rule and each exterior group selects its own order. A group's
`quadrature_degree` metadata takes precedence. Otherwise selection uses a
polynomial degree bound on affine cells with a fallback of the highest
element degree plus two for nonpolynomial forms. For nonaffine cells,
the rule uses at least the fallback and increases the affine polynomial
order by one. Interior facet integrals and exterior forms with vector
arguments raise `ValueError`. Exterior forms passed to operator actions,
nonlinear assembly or solve, or other dimension pairs raise
`NotImplementedError`. Assembly validates the form domains, mapping and
DoF layouts before integration.

An `AssembledSystem` exposes its sparse `matrix`, NumPy `rhs` and native
`constraints`. It can be unpacked as `A, b = system`. The read-only
`system.backend` is taken from `A.backend`. Use `A.vmult(values)` for the sparse matrix product. The equations retain the
global DoF numbering, with constrained rows handled according to deal.II's
`AffineConstraints` convention. The matrix and constraints reject use after
their handler's layout changes. The NumPy right-hand side is a snapshot in
the numbering used for assembly.

Pass `backend="dealii"` to select serial algebra when constructing a
matrix or assembling a form or system. This is the default storage. A raw
rank-one form and a system RHS return real NumPy arrays. A raw scalar form
requires no matrix or vector allocation. Other storage keys raise an
error before assembly. Sparse matrix ownership and compatible operands
are checked when solving. An existing system can be reused with compatible
algorithms, for example:

```python
system = d.assemble_system(a, L, bcs=bcs, backend="dealii")
report = d.solve(system, u, solver="cg")  # for a symmetric positive definite system
report = d.solve(system, u, solver="gmres")
```

A one-call UFL solve uses the normal assembly default. Use `solver=` or
`linear_solver=` for algorithm selection, and choose storage at allocation
or assembly. Storage is independent of the `Dimensions` context,
compiled kernels, plotting, and package builds.

Use `SystemAssembler` to assemble cell tensors computed in Python. Its
constructor prepares the same hanging-node and Dirichlet constraints as
`assemble_system` and resolves the default mapping once when omitted. Each
`add` takes an active cell from the space's DoF handler, a finite real
matrix of shape `(n, n)` and a finite real RHS of shape `(n,)`. Here `n` is
the cell's DoF count. Supply test rows and trial columns in
`cell.dof_indices` order. Array-likes, including strided arrays, are
converted to contiguous doubles when needed. The builder consumes the
values during the call, so the input buffers may be reused immediately.

Repeated additions accumulate. Invalid inputs leave previous contributions
intact. If native scatter fails, discard the builder. A successful
`finalize()` returns an `AssembledSystem` and closes the builder to further
writes and finalization. A mesh change or DoF redistribution invalidates the
builder and prevents solving its previously assembled systems.

On a scalar nodal space, `DirichletBC` also accepts expressions such as
`ufl.dot(x, x)` with `x = ufl.SpatialCoordinate(space.triangulation)`.
The supported subset includes real literals, indexed physical coordinates,
scalar runtime constants, arithmetic, `exp`, `sin`, `cos`, real `dot` and
`inner` contractions, comparisons, conjunctions and conditionals. Coordinates
and constants must use the space's triangulation. Form arguments, field
coefficients, unbound UFL constants and other unsupported terminals raise
`ValueError`, as do tensor-valued expressions.

`assemble_system` and `s.prepare_constraints(space, bcs=(), *, mapping=None)`
sample the expression when building constraints. Boundary interpolation and
constraint preparation both reject undefined, complex or non-finite values
at the selected support points. Conditions that meet at a DoF must prescribe
the same value. Hanging-node relations take precedence over direct values at
dependent DoFs. After a mesh change, DoF redistribution or DoF renumbering,
rebuild the space and its conditions before preparing constraints again.

For time-dependent data, construct the expression and condition once. Assign
the new physical time to the same scalar `d.Constant` before interpolating
boundary values or preparing constraints again.

```python
s = d.Dimensions(2)
time = d.DiscreteTime(0.0, 1.0, 0.125)
t = d.Constant(V.triangulation, 0.0)
bc = d.DirichletBC(V, ufl.sin(4.0 * np.pi * t), "on_boundary")
t.assign(time.get_next_time())
constraints = s.prepare_constraints(V, [bc])
```

Each evaluation uses a snapshot of the participating constants and requires no
form compilation. A Python callable can also read the current time. Earlier
boundary maps and constraints keep their captured values. Assigning a new
time changes the trace values while the constrained DoFs are still determined
by the space and boundary selection, including where the trace evaluates to zero.

A discrete `Function` must use the exact scalar `FunctionSpace` passed to
`DirichletBC` and used by the system. For example, assign nodal data in global
DoF order and pass the field directly.

```python
g_h = d.Function(V)
g_h.assign(nodal_values)
trace = d.VectorTools.interpolate_boundary_values(V.dof_handler, 0, g_h)
bc = d.DirichletBC(V, g_h, "on_boundary")
```

Only the selected boundary DoFs are read. Selected values must be finite.
An active edit raises `RuntimeError`. A stale space or mismatched handler,
element or layout raises `ValueError`, including for unrelated layouts of
the same size. The condition retains the Function. Each new interpolation
or constraint preparation captures its current values, including assignments
since the previous call. Earlier traces and assembled systems retain their
captured values and their usual layout validity checks.

For Python data, pass a point callback, a `SpatialFunction` instance or a
`vectorized` adapter as the scalar value. Each call to boundary interpolation
or constraint preparation evaluates this object on the selected mapped
support points. The callbacks receive read-only coordinate snapshots and
the output must contain a finite real scalar per point. Incorrect shapes
or nonfinite values raise `ValueError`. Unsupported dtypes raise `TypeError`.
An exception from the callback keeps its original type and gains a note
identifying the boundary selection. If user code changes the triangulation
or DoF numbering during evaluation, the operation raises `ValueError`
before returning boundary data or a constraint object.

The `DirichletBC` retains the callback. A new constraint preparation
observes its current state. Prepared constraints and systems retain the
values computed during their own preparation and retain their usual layout
validity checks.

### Time-dependent volume loads

For a periodic source, compute the scalar phase at the physical endpoint
and assign it to a domain-bound `Constant`. Keep the spatial switches and
the comparisons against the phase in UFL. For example, Step-26 uses two
source windows.

```python
from math import floor

x, y = ufl.SpatialCoordinate(V.triangulation)
v = ufl.TestFunction(V)
phase = d.Constant(V.triangulation, 0.0)

def source_window(start, end, lower_x, lower_y):
    spatial = ufl.conditional(
        ufl.gt(x, lower_x), ufl.conditional(ufl.gt(y, lower_y), 1.0, 0.0), 0.0,
    )
    return ufl.conditional(
        ufl.ge(phase, start), ufl.conditional(ufl.le(phase, end), spatial, 0.0), 0.0,
    )

source = source_window(0.0, 0.2, 0.5, -0.5) + source_window(0.5, 0.7, -0.5, 0.5)
load = d.bind_form(source * v * ufl.dx, cache_dir=cache_dir)

def load_at(time):
    cycles = time / 0.2
    phase.assign(cycles - floor(cycles))
    return d.assemble(load, quadrature=d.QGauss(2))
```

Calling `load_at` for both endpoints produces two independent assembled
vectors with the same compiled kernel. For a single form that evaluates both
endpoints, give each phase its own Constant. Construct a new field
layout and binding after a mesh change. Near an inclusive switching endpoint,
repeated floating-point additions of `dt` can select a different branch than
an integer tick converted directly to time. Use the actual time sequence
of the solver when comparing a transient reference.

A vectorized NumPy callable can supply independent values on the same
physical quadrature sites. With `FEValues` reinitialized on each active
cell, evaluate the callable on `fe.quadrature_points`, multiply by
`fe.JxW`, contract with `fe.shape_values.T` and add the resulting
cell vector in `cell.dof_indices` order.

## Local UFL assembly

```text wrap
d.LocalAssembler(form, L=None, *, mapping=None, quadrature=None, cache_dir=None, compiler="c++")
d.LocalAssembler.assemble(self, cell)
d.LocalAssembler.cell(self, cell)
d.LocalAssembler.face(self, cell, face_no)
d.LocalAssembler.interior_face(self, face)
d.LocalAssembler.assemble_workstream(self, constraints)
```

`LocalAssembler` in the serial 2D runtime uses the triangulation's default
mapping unless you supply one. A single functional, linear form or bilinear
form returns a float, vector or matrix, respectively. A bilinear and linear
pair returns `(A, b)`. Arrays are independent, writable NumPy buffers in native
cell DoF order. Matrix rows are test DoFs and columns are trial DoFs.

`cell(cell)` integrates the volume terms. `face(cell, face_no)` integrates
the scalar exterior terms on one face, adding the untagged `ds` terms and all
terms for its current boundary ID. It uses physical outward normals and
face weights. Missing contributions return zero with the full cell shape.
The face index follows `enumerate(cell.faces())` and an out-of-range index
raises `IndexError`. Interior faces raise `ValueError`. Pass an active
cell from the forms' DoF handler. A volume functional with no discrete fields
also accepts an active geometric cell on the same triangulation.

For forms containing `dS`, `interior_face(face)` returns
`(indices, tensor)` on a face from `space.interior_faces()`. The tensor
uses the joint global DoF order in `indices`, with both cell traces and
one physical weight per quadrature point. `FEInterfaceValues` places value
axes after the DoF axis and the physical derivative axis last. For a bilinear and linear pair,
the second result is `(A, b)`. `assemble_workstream` accepts volume
and exterior terms.

Automatic volume quadrature follows raw assembly and uses a common rule
for both forms of a pair. Facet groups choose automatic rules separately,
including any `quadrature_degree` metadata. To integrate an edge-only form
with custom points, pass one reference coordinate per point and call
`face(cell, face_no)`.

Construct the assembler once per set of forms and layout. Each call observes
committed field and constant revisions and refreshes the numerical snapshot
when a revision changes. The two forms of a pair use one coherent snapshot
per call. To use one set of values for a full pass, finish edits before
starting the cell loop. Open field edits and changes during snapshot capture
raise an error. Recreate the spaces, forms and assembler after refinement
or DoF redistribution.

`assemble(cell)` remains available for volume-only forms and raises
`ValueError` when the assembler has exterior or interior terms. For mixed forms,
call `cell(cell)` once and add `face(cell, face_no)` once per exterior face
before passing the raw tensors to constrained scatter. You can also add a
precomputed load `extra_load(cell)` in native DoF order.

```python
local = d.LocalAssembler(a, L, quadrature=d.QGauss(3))
for cell in V.active_cells():
    A, b = local.cell(cell)
    for face_no, face in enumerate(cell.faces()):
        if face.at_boundary:
            A_face, b_face = local.face(cell, face_no)
            A += A_face
            b += b_face
    if cell.material_id == 1:
        b += extra_load(cell)
    builder.add(cell, A, b)
```

Use `assemble_workstream(constraints)` to assemble a compiled bilinear and
linear form pair in the serial 2D runtime with native worker threads. Pass
closed constraints created by `s.prepare_constraints(V, bcs, mapping=mapping)`
for the assembler's exact DoF handler and mapping. Prepare Python boundary
callbacks before calling the method.

```python
s = d.Dimensions(2)
target = s.prepare_constraints(V, bcs, mapping=mapping)
local = d.LocalAssembler(a, L, mapping=mapping, quadrature=d.QGauss(3))
system = local.assemble_workstream(target)
```

The call snapshots coefficients once, visits the active cells and their
matching exterior faces, and applies the prepared constraints during scatter.
It returns a finalized `AssembledSystem`. Each native worker owns mutable
scratch and evaluates only compiled kernels. The calling thread retains the
Python lock during traversal to exclude mesh or input mutations. Configure
the thread limit with `DEAL_II_NUM_THREADS` before starting Python. A failed
assembly leaves the prepared constraints and earlier results available for
reuse. Recreate the assembler and constraints after any layout change.

## Entrywise sparse matrix assembly

```text wrap
d.SparseMatrix(pattern, *, backend="dealii")
```

In the serial 2D runtime, construct a zero-initialized matrix from a
[compressed sparsity pattern](#dof-sparsity-patterns). This is the matrix
type returned by UFL assembly and `SystemAssembler`. Use `A.shape` and
`A.el(i, j)` to inspect it. The matrix owns
its structure, so replacing or deleting the input pattern leaves existing
matrices usable. A matrix from DoFTools remembers the handler and the DoF
layout generation. Rebuild it after refinement, redistribution or renumbering.

Use `A.add(i, j, value)` for one entry, or pass one-dimensional NumPy
arrays of row and column indices and a real two-dimensional block.
The block shape must match the two index counts. Strided arrays are
accepted. All supplied entries must exist in the sparsity pattern, including
entries with a zero increment. Invalid indices, nonfinite values or a
failed addition leave the matrix unchanged. Repeated indices accumulate
in row-then-column order.

```python
sp = d.DoFTools.make_sparsity_pattern(V.dof_handler)
A = d.SparseMatrix(sp)
b = np.zeros(V.n_dofs)
for cell in V.active_cells():
    ids = cell.dof_indices
    Ke, be = local.assemble(cell)
    A.add(ids, ids, Ke)
    b[ids] += be
```

`b[ids] += be` assumes distinct indices within one update. Use
`np.add.at(b, ids, be)` when the index array contains repeats. The raw
matrix path leaves boundary elimination and lifting to the caller. To solve
an already treated system with `d.solve(d.AssembledSystem(A, b, constraints), u)`,
use matching current layouts for the matrix, the prepared constraints and
the solution field.

### NumPy matvec and SciPy export

```text wrap
y = A @ x
d.SparseMatrix.to_csr(self)
```

`A @ x` accepts a one-dimensional NumPy array with an integer or
floating-point dtype and length `A.shape[1]`. Strided and read-only input
arrays are supported. The result is a new `float64` NumPy array of shape
`(A.shape[0],)`. A wrong rank or length raises `ValueError`. Other
operand types and dtypes raise `TypeError`. This operation runs without
SciPy, and `A.vmult(values)` continues to accept a sequence and return a list.

`A.to_csr()` returns an independent `scipy.sparse.csr_array` with
`float64` values and sorted column indices within each row. It preserves
every stored entry, including explicitly stored zeros, and uses storage
proportional to the number of rows and stored entries. Changes to the
matrix and mutations of the exported array are independent. Use
`sp.to_csr()` for a boolean sparsity snapshot. Both `A @ x` and
`A.to_csr()` reject stale DoF layouts with `ValueError`. Export raises
`ImportError` when SciPy is absent. See the [SciPy extra](../installation.md#scipy-sparsity-conversion).

```python
x = np.ones(A.shape[1])
y = A @ x
S = A.to_csr()
np.testing.assert_allclose(S @ x, y)
```

## Eliminating prescribed boundary values

```text wrap
d.MatrixTools.apply_boundary_values(values, matrix, solution, rhs)
```

Pass the values returned by `VectorTools.interpolate_boundary_values`, a
`SparseMatrix`, a solution `Function`, and an aligned, writable,
C-contiguous NumPy `float64` RHS of shape `(dh.n_dofs(),)`. Make a
contiguous copy explicitly to use a strided RHS. Every operand must use the
same current DoF layout. Use `d.Dimensions(dim).MatrixTools` for operations
in an explicit runtime dimension context.

The call updates the original matrix, RHS and Function. It zeros the
prescribed rows and columns off the diagonal, so a symmetric matrix stays
symmetric. The free RHS receives the lifting term and the prescribed RHS
entries are the boundary data times their final diagonal. A nonzero
prescribed diagonal is retained. A zero diagonal takes the first nonzero
diagonal from the original matrix, or 1 if every diagonal is zero.

The Function retains its symbolic identity and its free entries. A successful
elimination publishes one coefficient revision. Failed validation or
nonfinite elimination results leave the matrix, RHS and Function intact.
On a conforming layout, start with the raw system. On an adaptive layout,
first condense exactly the homogeneous hanging relations in both the
matrix and RHS, then prescribe values at free DoFs. If boundary data
involves a hanging DoF, prepare both kinds of constraints and use joint
condensation or constrained assembly. After a staged solve, reconstruct
the hanging values with `constraints.distribute(solution)`.
Start from the original matrix and RHS to apply different boundary data.

## Time stepping

`d.DiscreteTime(start_time, end_time, desired_start_step_size=0.0)` wraps
the native clock. It is also available on every `Dimensions` context. Omit
or set the initial step to zero when the first request will be computed
later. The clock then needs a positive step request before advancing.

```python
clock = d.DiscreteTime(0.0, 1.0)
position = 0.0
speed = 2.0
while not clock.at_end:
    clock.dt = 0.3
    position += speed * clock.dt
    clock.advance_time()
```

Writing `dt` requests a desired step. Reading it gives the actual step
selected by deal.II. The actual step can be shortened or extended to
reach the final time exactly. Use the actual value both for the numerical
update and for the corresponding advance. The strict `set_next_step_size`
method requires the supplied step to fit within the remaining interval.
Invalid requests raise an exception and leave the clock unchanged.

Read `start`, `end`, `previous`, `current`, `next`, `previous_dt`, `step`,
`at_start` and `at_end` as properties. The native methods also remain available. These include
`get_start_time`, `get_end_time`, `get_previous_time`, `get_current_time`,
`get_next_time`, `get_previous_step_size`, `get_next_step_size`,
`get_step_number`, `is_at_start`, `is_at_end` and
`set_desired_next_step_size`. At the end, `next` equals `end`, `dt` is
zero and advancing raises an error. `restart()` restores the initial step
and resets the current and previous times and the step count.

## Timing named sections

`d.TimerOutput()` wraps the deal.II timer. Use `section(name)` to time a
block and close the section on exceptional exit. For code with separate
entry and exit points use `enter_subsection(name)` and
`leave_subsection(name)`. Sections can be nested and repeated. An active
name cannot be entered again.

```python
import dealii as d

timer = d.TimerOutput()
with timer.section("create mesh"):
    grid = d.Triangulation()
    d.GridGenerator.hyper_cube(grid)
for _ in range(2):
    with timer.section("refine mesh"):
        grid.refine_global(1)
measurements = timer.summary()
assert measurements["refine mesh"]["calls"] == 2
```

`summary()` returns a mapping from section name to `calls`, `cpu_time`
and `wall_time`. Times are in seconds. Use `local_summary()` for a
rank-local snapshot without printing. Both require completed sections.
`reset()` clears completed local measurements.

The default display is `TimerOutput.OutputType.wall_times`. Select
`cpu_times`, `cpu_and_wall_times` (separate tables) or
`cpu_and_wall_times_grouped` to include CPU time. The
`TimerOutput.OutputFrequency` choices are `summary` (default),
`every_call`, `every_call_and_summary` and `never`. Pass a text
`stream` to redirect output, and use `disable_output()` and
`enable_output()` to control it without changing collection. A summary
report is printed only by an explicit `summary()` call.

Pass an initialized mpi4py intracommunicator as `comm` or construct the
timer from a `Dimensions` context with a communicator. Pass `comm=None`
to select serial reporting explicitly. Keep the communicator valid
through the final summary. Every rank in the communicator must call
`summary()` in the same order, including ranks with no sections.
Section entry, exit and reset are local. Reports combine all section names,
sum calls and CPU time, and take the maximum accumulated wall time per
section. Only rank zero of the supplied communicator prints. Per-call
reports describe that rank's local measurement. Timer destruction
discards pending measurements without issuing a report or running a
collective.

## Solves and reports

```text wrap
d.solve(equation, u, rhs_or_bcs=Ellipsis, *, bcs=Ellipsis, mapping=None, quadrature=None, solver=..., linear_solver=..., nonlinear_solver=..., cache_dir=None, compiler="c++", J=None, initial_guess=..., **solver_options)
d.SolveReport(converged, iterations, residual_history, step_lengths, termination_reason, residual_evaluations, tangent_evaluations, linear_solves, rejected_trials, inadmissible_trials, algebraic_residual_norm=None, monitored_residual_norm=None, free_residual_norm=None, residual_tolerance=None, initial_algebraic_residual_norm=None)
d.LinearSolveError(message, report)
```

Pass a bilinear form equal to a linear form for a linear solve, or
`R == 0` for a nonlinear residual. Both use the selected mapping throughout
assembly. For a system from `assemble_system` or `builder.finalize()`, pass
`d.solve(system, u)` with a current solution field on the same DoF layout.
For a UFL equation, pass boundary conditions as the third positional argument or with `bcs=`.
Choose `mapping`, quadrature and boundary conditions during assembly. The nonlinear path
uses a common cell rule for all residual and tangent evaluations, including line-search
trials. It accepts a tangent `J` or differentiates the residual with UFL. Newton keywords include
`atol`, `rtol`, `max_iterations` and `max_backtracks`. The user field
updates after successful solves and carries the last accepted iterate on
numerical Newton failure. The [hyperelastic example](../tutorials/hyperelastic.md)
checks both Jacobian choices and tests the residual independently.

For `s = d.Dimensions(1, 1)`, the nonlinear interface supports scalar cell
forms on intrinsic intervals with prescribed endpoint values. Use
`ufl.inner(ufl.grad(u), ufl.grad(v))` for the stiffness term, since gradients
retain a length-one axis. The interval context provides `assemble_residual`,
`assemble_tangent`, `assemble_nonlinear_system` and `solve_nonlinear` with
the same constraint and reporting conventions.

Use one of `solver=` and `linear_solver=`. Both select the same linear
algorithm, including the inner solve for a nonlinear residual. Calls using
the former `backend=` name or both linear selectors raise `TypeError`.
For a residual, `nonlinear_solver="newton"` selects the outer method and
is the default. The outer selector applies only to residual equations.

The serial default `solver="umfpack"` requires deal.II with UMFPACK.
`solver="gmres"` starts from zero. By default it uses identity
preconditioning, a 1000-iteration limit and a residual target of
`max(1e-14, 1e-12 * ||rhs||₂)`. For raw matrices, assembled systems and
linear equations, use `preconditioner="jacobi"` with optional `omega`
(default `1.0`) or keep `preconditioner="identity"`. Jacobi requires
a finite positive weight and usable finite nonzero diagonal entries.
The absolute target is `max(atol, rtol * ||rhs||₂)`. GMRES checks the
true unpreconditioned residual before accepting the field.

```python
report = d.solve(a == L, solution, bcs=bcs, solver="gmres",
                 preconditioner="jacobi", omega=1.0,
                 rtol=1e-10, atol=0.0, max_iterations=1000)
```

For an already prepared raw algebraic system, the explicit interface uses
the same serial GMRES and Jacobi implementation. `SolverControl` accepts
an absolute tolerance in RHS units. Omit the preconditioner argument
for identity.

```python
control = d.SolverControl(1000, tolerance)
solver = d.SolverGMRES(control)
prec = d.PreconditionJacobi()
prec.initialize(A, omega=1.0)
report = solver.solve(A, solution, b, prec)
```

The solution must use the matrix's current DoF layout. The Jacobi object
keeps its matrix alive and can be reused with new right-hand sides and
changes outside the diagonal. Reinitialize it after editing the diagonal
or replacing the matrix. After DoF redistribution, assemble a fresh
system and use its current layout. Apply boundary and hanging-node
constraints to the raw matrix and RHS before calling the explicit solver.
Where reconstruction is needed, distribute the accepted values afterward
or use `d.solve(system, solution)` to reconstruct automatically. Numerical
failure raises `LinearSolveError` with its report and preserves the field.

### Configured and Python linear solvers

Each linear entry point accepts a configured `SolverCG`, `SolverGMRES` or
`SparseDirectUMFPACK` through either `solver=` or `linear_solver=`.
The object owns its stopping control and additional data. Set these on the
object and omit duplicate tolerance, limit and additional-data keywords on the
solve call. Pass a compatible preconditioner name or an initialized native
preconditioner object.

```python
data = d.SolverGMRES.AdditionalData()
data.max_basis_size = 100
gmres = d.SolverGMRES(d.SolverControl(1000, 1e-10), data)
report = d.solve(system, solution, solver=gmres, preconditioner="jacobi")
```

A Python solver implements the structural `LinearSolver` protocol by
providing `solve(matrix, candidate, rhs, preconditioner)`. The read-only
`AlgebraicMatrix` supplies `shape`, matrix-vector multiplication with `@`
or `vmult`, individual entries with `el`, and an optional SciPy export with
`to_csr`. The candidate is a private writable one-dimensional NumPy
float64 array initialized to zero. The RHS has the same shape and dtype
and is read-only. Each index corresponds to one algebraic row or column.
The solver writes into the candidate without changing its shape or dtype
and returns `LinearSolverResult(converged, iterations, message="")`.
No inheritance or access to the mesh or constraints is required.

The Python path defaults to identity preconditioning and accepts the name
`"jacobi"` or a compatible object providing `vmult(vector)`. The method
receives the preconditioner object. It can apply it during iteration or
leave it unused for a direct solve. The dispatcher checks the matrix and
true unpreconditioned residual against `max(atol, rtol * ||rhs||₂)`
(defaults `1e-14` and `1e-12`). The solver configures its own internal
iterations. For a constrained assembled system, py-dealii reconstructs the
field once and checks the free residual before publishing it. A failure
leaves the destination Function unchanged. A raw matrix and RHS use their
supplied algebraic numbering and omit reconstruction.

### Linear solver additional data

Obtain native defaults without constructing a matrix with
`d.solver_additional_data("gmres")` or `d.SolverGMRES.AdditionalData()`.
Use `d.SolverCG.AdditionalData()` for CG and
`d.SparseDirectUMFPACK.AdditionalData()` for UMFPACK. The UMFPACK
type is empty and can be created on installations without UMFPACK.
Attempting to solve still reports whether the native factorization is available.

```python
data = d.SolverGMRES.AdditionalData(max_basis_size=100)
solver = d.SolverGMRES(control, additional_data=data)
solver.additional_data.force_re_orthogonalization = True
report = solver.solve(A, solution, b)
same_settings = report.additional_data
report = d.solve(a == L, solution, solver="gmres", additional_data=same_settings)
```

The solver copies constructor input. Its own `additional_data` is writable
and field edits affect subsequent solves. Each solve captures its settings
before assembly or iteration. Retrieve `report.additional_data` to obtain
a detached copy of the effective settings, including on a
`LinearSolveError` report. An outer Newton solve can use `additional_data`
for its inner solver but has no single linear-solver report of its own.

GMRES exposes the Arnoldi basis size, right preconditioning, default
residual selection, forced reorthogonalization, batched mode, and
`SolverGMRES.OrthogonalizationStrategy`. Use `max_basis_size=100` as a
shorthand when you omit `additional_data`. The deprecated native
`max_n_tmp_vectors` alias is omitted. When no residual choice is supplied
with Jacobi, py-dealii selects the unpreconditioned monitor as before.
An explicit typed choice is honored. The report's independently checked
algebraic residual remains separate from the convergence monitor.

CG's `use_default_residual` selects implicit versus explicitly
recomputed residuals. Use `d.SolverCG(control)` for a raw matrix, with
identity or SSOR preconditioning, or pass its settings to `d.solve`.
Stopping tolerances remain with `SolverControl` or the explicit solve
keywords. Preconditioner options remain separate from solver data.

Select `solver="cg"` for a symmetric positive definite assembled matrix.
CG starts from zero when `initial_guess` is omitted, even if `u` already
contains values. It accepts `max_iterations=1000`, `rtol=1e-6` and
`atol=0.0`. The absolute stopping target is `max(atol, rtol * ||rhs||₂)`
using the lifted, assembled right-hand side for either start. A starting
vector that already meets the target takes zero steps. With zero assembled
RHS and a nonzero starting residual, `atol` determines the target.
Use `preconditioner="ssor"` with `omega=1.2` (the CG defaults), or
`preconditioner="identity"`. SSOR requires `0 < omega < 2` and identity
rejects `omega`. Tolerances must be finite and nonnegative. UMFPACK
rejects these iterative controls. In `R == 0`, `rtol`, `atol` and
`max_iterations` retain their Newton meanings. CG is available for linear
systems only.

```python
options = dict(solver="cg", preconditioner="ssor", omega=1.2,
               rtol=1e-6, atol=0.0, max_iterations=1000)
system = d.assemble_system(a, L, bcs)
from_system = d.solve(system, u, **options)
from_equation = d.solve(a == L, u, bcs, **options)
```

Pass `initial_guess="current"` on either linear CG call to start from a
snapshot of `u`. For example, after
`u = transfer.interpolate(V, bcs=bcs)` on the adapted mesh, solve its
assembled system with `d.solve(system, u, initial_guess="current", **options)`.
The free entries come from the snapshot. Each eliminated slot starts at
`rhs[i] / A[i, i]`, the value prescribed by its diagonal equation in the
assembled system. Its physical value can depend on other DoFs, and the
assembled RHS already includes the inhomogeneous lifting. The solver
reconstructs the physical field once after successful convergence and
commits it to the same `u`.

The explicit policy requires a compatible, current field with finite values
and no active edit. Any other explicit value of `initial_guess` is an argument
error. UMFPACK, GMRES and nonlinear solves require the keyword to be omitted.
Invalid input or a failed linear solve leaves the field and its revision
unchanged.

CG checks for finite symmetric entries (allowing assembly roundoff),
positive diagonal entries and positive curvature along the search directions.
The caller is responsible for positive definiteness on the whole space.
Missing UMFPACK or a numerical linear failure raises `LinearSolveError`
with its `.report` and preserves the input field. Check
`termination_reason` for `"backend_unavailable"`, `"incompatible_matrix"`,
`"iteration_limit"`, `"residual_tolerance_not_met"` or another solver
failure. Invalid options raise an argument error. Numerical Newton failure
raises `dealii.nonlinear.NewtonSolveError` with its `.report` and last
accepted `.solution`.

A successful standalone linear call reports one `linear_solves` and
`termination_reason="solved"`. For CG and GMRES, `iterations` is the
final step recorded by deal.II's `SolverControl`, and
`monitored_residual_norm` is the final norm used by that controller.
UMFPACK reports one direct solve and leaves the monitored norm and target
unset. For CG, `initial_algebraic_residual_norm` is the norm of
`b - A x₀` before the first step, using the algebraic starting vector
for either policy. `algebraic_residual_norm` is the recomputed norm of `b - A x`
before constraint reconstruction. It is also the single entry in the
linear `residual_history`. `free_residual_norm` is the norm on the free
rows after reconstructing the field. CG and configured GMRES check both
recomputed norms against `residual_tolerance`. A failure report leaves unavailable norms as
`None`. Newton reports accepted updates and the free residual history, with
trial and backtracking counts separate.

### BlockSSOR preconditioning

Use the native serial BlockSSOR preconditioner with GMRES. Supply
`block_size` explicitly for algebraic blocks or omit it to infer one block
per active DG cell.

```python
prec = d.PreconditionBlockSSOR()
prec.initialize(A, block_size=4)
report = d.SolverGMRES(control).solve(A, solution, b, prec)

data = d.PreconditionBlockSSOR.AdditionalData(block_size=4)
data.relaxation = 1.0
data.inversion = d.PreconditionBlockSSOR.Inversion.householder
prec.initialize(A, additional_data=data)
report = d.solve(a == L, solution, solver="gmres", preconditioner="block_ssor",
                 max_basis_size=100, rtol=1e-6, atol=0.0, max_iterations=1000)
```

The keyword route also accepts `block_size` and `omega` or a typed
`preconditioner_additional_data` object. `block_size` is mandatory when
constructing `AdditionalData` and when initializing an unassociated
matrix. Inferred blocks require a current DG layout and a complete,
disjoint set of equally sized, contiguous, aligned cell index ranges.
Renumber a layout with interleaved cells or provide an explicit algebraic
size. The block size must divide the dimension of a nonempty square matrix.

`AdditionalData` defaults to relaxation 1.0, Gauss–Jordan inversion,
`invert_diagonal=True` and `same_diagonal=False`. Relaxation must lie
between zero and two. The inversion choices also include `householder`
and `svd`. The supported native SDKs use a fixed SVD threshold for
BlockSSOR. Leave the native `threshold` field at its default. Set
`invert_diagonal=False` to defer native inversion until first application.
`same_diagonal=True` requires identical diagonal blocks.

The setup retains its matrix and requires the same current layout and
diagonal blocks on reuse, including off-diagonal entries inside each
block. Cross-block values remain live. Reinitialize after editing a
diagonal block or changing the DoF layout. `prec.vmult(b)` applies the
setup to a real vector. `prec.additional_data` and
`report.preconditioner_additional_data` return detached effective settings.
`report.additional_data` holds the GMRES settings separately.

The default BlockSSOR monitor is the unpreconditioned residual, matching
the Jacobi path. An explicit GMRES residual choice is honored. The report
also records the independently computed algebraic residual and the solve
commits the field only after that residual meets the requested target.

### Solving a raw sparse system

```python
report = d.solve(A, u, b, solver="cg", preconditioner="identity",
                 rtol=1e-6, atol=0., max_iterations=1000)
```

Pass a native `SparseMatrix`, a `Function` on its current DoF layout, and
a one-dimensional real NumPy RHS as the third positional argument.
The numerical system must be ready to solve. After
[`MatrixTools.apply_boundary_values`](#eliminating-prescribed-boundary-values),
the prescribed values are already represented by diagonal equations.
The raw solve uses these equations as supplied, with no second lifting or
constraint reconstruction. Assembly and boundary-condition options belong
with the UFL equation or the assembly step.

The matrix and RHS remain unchanged. The iterative solver starts from zero
even after a previous assignment or boundary update. Its algebraic and
free residual norms both refer to the supplied system. A numerical failure
preserves the Function and its revision at solver entry, including boundary
values already installed by MatrixTools.

## MatrixFree and FEValues operator actions

```text wrap
d.apply(form, direction, bcs=(), *, method="matrix_free", mapping=None, quadrature=None, cache_dir=None)
```

`apply` evaluates the action of a bilinear form on a compatible
`Function` increment without constructing a global matrix. Both paths support
serial scalar P1/P2 triangle cell forms and scalar or one- or two-component
FE_Q quadrilateral cell forms. For triangles, `QGauss(n)` resolves to the
native simplex rule of order `n`. MatrixFree accepts `QGauss`, with orders 1
through 4 on triangles. The FEValues path accepts other compatible
prescriptions and higher simplex Gauss orders. Both paths use the selected map. Use the default
`method="matrix_free"` for deal.II MatrixFree evaluation or
`method="fe_values"` for a directly integrated directional residual. Both
use homogeneous constraints for the increment, including when the supplied
boundary condition has inhomogeneous state values. The physical coefficient
used by the form must already contain its prescribed values. The returned
array is in global DoF order with zero entries at constrained indices.

Compare the two actions with the assembled matrix using the
[same quadrature and constraints](../../tests/integration/test_operator_action.py).
Adaptive assembly, the planned CG overload, MPI and 3D runtime
execution belong to the [proposed adaptive contract](../adaptive-contract.md)
and [project plan](../plan.md). The [standalone compiler](ufl.md) has its own,
separate element and form coverage.

## Data tables

`TableHandler` stores ordered rows in native deal.II table storage. Both
`TableHandler` and `ConvergenceTable` are available on the module and on
every dimension context. Text, TeX, HTML and DataFrame export share the
selected columns and their order.

```text wrap
d.TableHandler()
d.TableHandler.add_value(self, key, value)
d.TableHandler.add_row(self, **values)
d.TableHandler.set_column_order(self, keys)
d.TableHandler.add_column_to_supercolumn(self, key, superkey)
d.TableHandler.set_precision(self, key, digits)
d.TableHandler.set_scientific(self, key, enabled=True)
d.TableHandler.set_tex_caption(self, key, caption)
d.TableHandler.set_tex_supercaption(self, superkey, caption)
d.TableHandler.set_tex_table_caption(self, caption)
d.TableHandler.set_tex_table_label(self, label)
d.TableHandler.set_tex_format(self, key, format="c")
d.TableHandler.write_text(self, path=None)
d.TableHandler.write_tex(self, path, with_header=True)
d.TableHandler.to_dataframe(self)
d.TableHandler.to_pandas(self)
```

`add_row` validates every entry before appending. The first call establishes or
fixes the schema, and later calls provide the same columns in any keyword
order. Use `add_value` to fill a row one column at a time. With this method
alone, new columns can be introduced while filling the first row. Finish each
row before adding another entry to the same column, using `add_row` or
exporting. Values can be finite real numbers, strings or integers in the
native range (`int` for negative integers, `uint64_t` for nonnegative integers).
Scientific formatting requires a numeric column.

```python
import dealii as d

table = d.TableHandler()
table.add_value("cells", 64)
table.add_value("area", 3.141592653589793)
table.add_row(cells=256, area=3.141592653589793)
table.set_precision("area", 6)
table  # In a notebook, render the table as the final expression.
```

`write_text()` returns the formatted text. Both writers accept filesystem
paths and raise `OSError` on file errors. TeX captions are passed to deal.II as
TeX, and column alignment accepts `"l"`, `"c"`, or `"r"`. The inline
HTML representation escapes column headers and cell text. To export an
independent DataFrame, install the optional dependency with `pip install pandas`
and call `table.to_dataframe()`. The original `to_pandas()` spelling also
works. Both methods expand groups to distinct columns and preserve values
before display rounding, including large integer values in mixed columns.

## Convergence tables

`ConvergenceTable` offers the same table operations and adds deal.II rate
calculation. Finish the current row before asking for rates.

```text wrap
d.ConvergenceTable()
d.ConvergenceTable.evaluate_convergence_rates(self, key, mode)
d.ConvergenceTable.to_dataframe(self)
d.ConvergenceTable.to_pandas(self)
```

`reduction_rate` is the preceding value divided by the current value.
`reduction_rate_log2` (also `"log2"`) is the base-2 logarithm of the absolute
ratio. For an error proportional to $h^p$, halving $h$ gives order $p$.
The first rate and any non-finite result are shown as `nan` and exported as
floating-point NaN. A zero denominator therefore gives a missing rate, and
a zero numerator gives a missing log rate. Each mode adds its own column
alongside its source. Rates include subsequently appended rows, and requesting
the same rate again reuses its column. Group each rate source under its own
name, as deal.II does automatically. Other columns can be grouped under custom
headings. Use a group name in the column order to display all its members.

```python
import dealii as d

table = d.ConvergenceTable()
for cycle, error in enumerate([1., 0.25, 0.0625]):
    table.add_row(cycle=cycle, cells=4**cycle, L2=error)
table.evaluate_convergence_rates("L2", "log2")
table.set_tex_caption("L2", r"$L^2$")
table.set_tex_supercaption("L2", r"$L^2$ error and order")
table.write_tex("convergence.tex", with_header=False)
table  # Render the error and rate columns inline in a notebook.
```

The [convergence table example](../../examples/convergence_table/convergence_table.py)
and its [executed notebook](../../examples/convergence_table/convergence_table.ipynb)
show the uniform and adaptive cases separately. The uniform result is available
here as a static table.

| Cycle | Cells | L2 error | L2 log₂ rate | H1 error | H1 log₂ rate |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | 1.000e+00 | undefined | 1 | undefined |
| 1 | 4 | 2.500e-01 | 2.00 | 0.500 | 1.00 |
| 2 | 16 | 6.250e-02 | 2.00 | 0.250 | 1.00 |

The adaptive example records cell counts and errors. Its mesh sizes do not
halve uniformly, so it leaves the rate columns out.

| Cells | L2 error | H1 error |
| ---: | ---: | ---: |
| 4 | 0.8000 | 0.9000 |
| 7 | 0.5000 | 0.7000 |
| 10 | 0.3200 | 0.5800 |

## Spherical boundary refinement

```text wrap
d.SphericalManifold(center=(0.0, 0.0))
d.Triangulation.set_all_manifold_ids_on_boundary(self, manifold_id)
d.Triangulation.set_manifold(self, manifold_id, manifold)
```

`d.SphericalManifold()` is a lazy native constructor and uses the origin.
Pass two finite physical coordinates as `center` for a translated circle.
The constructor is also available as
`d.Dimensions(2).SphericalManifold`. A center with the wrong length or
nonfinite coordinates raises `ValueError`. A center that cannot be read as a
sequence of real numbers raises `TypeError`. Other dimension contexts raise
`NotImplementedError` on construction.

On a populated circular grid, tag its boundary and register the manifold
before refining.

```python
tria.set_all_manifold_ids_on_boundary(0)
tria.set_manifold(0, d.SphericalManifold())
tria.refine_global(1)
```

`set_all_manifold_ids_on_boundary` tags the faces on the boundary of active
cells. Interior entities keep their manifold IDs, and boundary markers used by
`boundary_ids()` and `DirichletBC` keep their original values. An empty grid
raises `ValueError`. IDs must be integers in the native unsigned range.
Booleans and nonintegers raise `TypeError`, and out-of-range IDs raise
`ValueError`. The reserved ID `2**32 - 1` tags faces with the default flat
manifold. Attempting to register a manifold at that ID raises `ValueError`.

`set_manifold` registers a native copy for entities with the selected ID.
The Python object can be a temporary. Registering again at the same ID replaces
the copy. An object of the wrong type raises `TypeError`, and incompatible
dimension metadata raises `ValueError`.

Both operations leave existing vertices and the mesh generation in place.
Refinement uses the registered manifold to place new boundary vertices.
deal.II's default interpolation can propagate the curved boundary geometry
into nearby new interior vertices. The default Q1 integration mapping still
uses the current vertices, so changing only the manifold IDs or registrations
keeps existing DoF layouts, linear evaluation data and compiled kernels
valid. Refinement advances the mesh generation and invalidates dependent
layouts and evaluation data.

## DoF sparsity patterns

```text wrap
d.DoFTools.make_sparsity_pattern(dh, dsp=None, constraints=None, *, keep_constrained_dofs=True)
d.DoFTools.make_flux_sparsity_pattern(dh, dsp=None, constraints=None, *, keep_constrained_dofs=True)
d.DynamicSparsityPattern(rows, columns)
d.SparsityPattern()
d.SparsityPattern.to_csr(self)
```

`d.DoFTools.make_sparsity_pattern(dh)` builds the raw coupling graph from
all active cells of a current, distributed DoF handler. It includes hanging
DoFs and returns an owning compressed pattern. This operation is available
through `d.Dimensions(2).DoFTools`. The two pattern types can store indices
independently of the dimension context.

To supply the dynamic pattern explicitly, construct
`dsp = d.DynamicSparsityPattern(dh.n_dofs(), dh.n_dofs())` and call
`d.DoFTools.make_sparsity_pattern(dh, dsp)`. The call returns `None` and
replaces the dynamic pattern's entries. To make an independent compressed
copy, use `sp = d.SparsityPattern()` and `sp.copy_from(dsp)`. A completed
pattern remains available for comparison after redistribution, renumbering,
or deletion of the handler and the original dynamic pattern.
Native compression reserves diagonal positions in a square pattern.

Pass closed `constraints` to include couplings introduced by hanging-node
expansion. With `keep_constrained_dofs=False`, constrained DoFs occupy only
their diagonal slots. The
[explicit assembly example](../../examples/step6/explicit_assembly.md)
shows how to build either pattern and scatter a cell matrix and load together.

For a planar interface operator, use
`d.DoFTools.make_flux_sparsity_pattern(dh)` before constructing its sparse
matrix. It includes the cell graph and adds couplings in both directions
across interior faces. On a hanging interface, the coarse cell couples
to the active fine neighbors. For manual assembly, scatter the directed
blocks required by the flux into the corresponding row and column
indices. The flux builder also accepts a dynamic output pattern and
closed constraints, using the same replacement and master expansion rules.

Both types expose `shape`, `n_nonzero_elements()`, `exists(row, column)`
and `bandwidth()`. The count includes all stored positions. Bandwidth is
the largest absolute difference `abs(row - column)` among those positions.
A diagonal or empty pattern has bandwidth zero. Use `sp.write_svg(path)`
to write the compressed pattern as SVG. The path can be a string or a
`pathlib.Path`.

`sp.to_csr()` returns a `scipy.sparse.csr_array` with the same shape and one
boolean `True` for every stored position, including diagonals reserved by
native compression. Column indices are sorted within each row. Conversion
preserves empty rows and uses storage proportional to the row and entry counts.
Each call returns fresh storage. Changes to `A.data`, `A.indices` or `A.indptr`
on the returned array leave the native pattern usable. The array also
remains usable after replacing or deleting the native pattern.

SciPy is loaded on the first conversion. If it is missing, `sp.to_csr()`
raises `ImportError` with instructions for installing the
[`scipy` extra](../installation.md#scipy-sparsity-conversion).

A stale or undistributed handler and an output shape differing from
`(dh.n_dofs(), dh.n_dofs())` raise `ValueError`. Construct dynamic patterns
with positive integer extents up to the native signed index limit, or with
both extents zero. Membership queries outside the shape raise `IndexError`.

## Plotting a triangulation

```text wrap
d.Triangulation.plot(self, ax=None, *, mapping=None)
```

`tria.plot()` creates and returns Matplotlib axes for a 2D triangle or
quadrilateral mesh. The plot uses equal aspect and physical vertex coordinates.
Pass `tria.plot(ax=axes[0])` to draw into existing axes, for example to
compare meshes or overlay support points. At a coarse/fine interface the plot
uses the subdivided edges. An existing plot keeps its geometry when the
mesh is refined.

On a planar quadrilateral mesh, pass a mapping to sample each active edge
through the mapped reference cell. For example, draw the same coarse disk
with a linear and a higher-order mapping on existing axes:

```python
tria.plot(ax=axes[0], mapping=d.MappingQ(1))
tria.plot(ax=axes[1], mapping=d.MappingQ(4))
```

The samples include each edge's endpoints and use the same plotting
resolution for both mappings. Use shared axes limits to compare the
resulting boundary curves at the same physical scale.

Select a Matplotlib backend in your session as usual. In a notebook with
`%matplotlib inline`, use `tria.plot()` in a cell. To export an image, call
`ax.figure.savefig("mesh.png")` on the returned axes. Plotting is available
for dimensions `(2, 2)`. If Matplotlib is missing, install the
[`plot` extra](../installation.md#inline-plots-and-headless-rendering).

## Plotting DoF labels and sparsity

```text wrap
d.DoFHandler.plot(self, ax=None)
d.SparsityPattern.plot(self, ax=None)
```

`dh.plot()` draws the active mesh with equal physical aspect and places each
current global DoF index at its support point using the default mapping.
It supports nodal elements on `(2, 2)` meshes. DoFs with coincident support
points have overlapping labels. Mesh changes that make the handler stale,
undistributed DoFs and elements without primitive nodal support points raise
`ValueError`. Other dimension pairs raise `NotImplementedError`.

`sp.plot()` draws the stored positions of a compressed sparsity pattern with
columns on the horizontal axis and row zero at the top. The limits span
the full pattern even when some rows or columns are empty. It uses space
proportional to the number of stored entries and needs only the
[`plot` extra](../installation.md#inline-plots-and-headless-rendering).
Both methods raise `ImportError` if Matplotlib is missing.

Each method returns the supplied Matplotlib axes or creates new axes when
called without arguments. Plots keep their original data after renumbering,
mesh changes or replacement of a pattern. To visualize a renumbered layout,
plot the handler again and build a fresh sparsity pattern.

```python
import dealii as d
from matplotlib import pyplot as plt

tria = d.Triangulation()
d.GridGenerator.subdivided_hyper_rectangle(
    tria, [8, 4], (0., 0.), (2., 1.)
)
dh = d.DoFHandler(tria)
dh.distribute_dofs(d.FE_Q(1))
sp = d.DoFTools.make_sparsity_pattern(dh)

fig, axes = plt.subplots(1, 2, layout="constrained")
dh.plot(ax=axes[0])
sp.plot(ax=axes[1])

# Export a small window of the mesh with room to read individual labels.
detail = dh.plot()
detail.set(xlim=(0.2, 0.8), ylim=(0.2, 0.8))
detail.figure.savefig("dof-detail.svg")
sp.plot().figure.savefig("sparsity.svg")
```

Set `MPLBACKEND=Agg` before running the example on a headless machine.
