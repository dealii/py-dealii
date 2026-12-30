# Dimension context API

[Component contracts](contracts.md) · [Adaptive step-6 contract](adaptive-contract.md) · [Capability matrix](development-status.md#dimension-capabilities) · [Dimensions tracker](https://github.com/dealii/py-dealii/issues/35) · [Triangulation and GridGenerator decision](https://github.com/dealii/py-dealii/issues/48)

`Dimensions` accepts all six pairs. The numerical runtime includes the serial
`(1, 1)` interval, `(1, 2)` and `(1, 3)` embedded intervals, `(2, 2)` planar,
`(2, 3)` surface and `(3, 3)` hexahedral pairs. The module exposes the
`(2, 2)` operations directly as shorthand. Step-6 uses the
`(2, 2)` quadrilateral path. See the
[capability matrix](development-status.md#dimension-capabilities) for
operation availability.

## Context and compatibility

`d.Dimensions(dim, spacedim=None)` selects a pair. `dim` is the topological
dimension and `spacedim` is the physical coordinate dimension. When
`spacedim` is omitted or `None`, it takes the value of `dim`. Both values
are read-only integer properties. Two contexts compare and hash by pair.
Creating a context for any of the six valid pairs is independent of native
loading and of the operations built for the pair.

A context owns no mesh or mutable configuration. Native objects retain their
owners and stay usable after the context is destroyed. Multiple contexts,
including separate instances for the same pair, can coexist. Each numerical
call uses its receiver's pair. The module-level API remains the `(2, 2)`
shorthand. Retain the compatible submodule imports, type checks, call
signatures and numerical behaviour through the triangulation migration.
That migration retires public `Mesh`, `V.mesh` and the convenience mesh
factories. `V.triangulation` is the public space accessor.

| Condition | Failure |
| --- | --- |
| An argument to `Dimensions` is nonintegral, including a Boolean or an integer-valued float | `TypeError`. Accept integer values such as NumPy integer scalars and normalize them to Python integers. |
| Integer values violate `1 <= dim <= spacedim <= 3` | `ValueError` with the supplied pair and the allowed range. |
| A valid pair lacks the requested operation, element, component count or backend | `NotImplementedError` with the operation, pair and unavailable capability. |
| An operand has the wrong pair, reference cell, owner or generation | `ValueError` before JIT work, native dispatch or mutation. When pairs differ, include the operation and both expected and actual pairs. For equal pairs, identify the incompatible reference cell, owner or generation. |

Use the existing exception contracts for malformed numerical inputs, invalid
indices, lifecycle errors, failed kernels and failed solves. Validate every
dimensional operand, including a form's domain, test and trial spaces,
coefficients, constants, constraints and solution. A pair match only selects
the specialization. Continue to require the same mesh or triangulation
identity and current mesh generation, plus the same handler identity and
layout generation for DoF-bound data. Counts and `CellId` values alone cannot
establish compatibility. The reference cell is independent of the pair.
Argument spaces, finite elements, geometry and rules must also match the
populated grid's reference cells.

The public grid owner is `Triangulation`. Populate it through `GridGenerator`
before constructing a space, distributing DoFs or making symbolic expressions.
A populated triangulation supplies a stable private UFL domain through
`tria.ufl_domain()`. Its reference cell is derived from the native grid.
Validate that the grid is homogeneous and supported before binding. Symbolic
operations and default mapping lookup on an empty triangulation fail with an
actionable diagnostic. The same domain identity survives compatible
refinement while dependent layouts and samples become stale.

## Public entry points

Let `s = d.Dimensions(dim, spacedim)`. The names below keep their existing
arguments unless the table specifies an addition. Native constructors validate
the pair of every native argument. Object methods use the pair retained by
their owner and validate arguments against it. Context-bound constructors and
operations use the same implementations as their module-level equivalents.
Existing module-level classes and lazy imports remain usable for type checks.

| Surface | Entry points under `s` |
| --- | --- |
| Native-backed constructors | `s.Triangulation()`, `s.MappingQ1()`, `s.FE_Q(degree)`, `s.FE_SimplexP(degree)`, `s.FESystem(base_element, multiplicity)` and `s.DoFHandler(triangulation)`. Preserve lazy native loading. Retain mesh generation, `refine_global`, `boundary_ids`, `n_active_cells()`, `distribute_dofs(element)`, `n_dofs()` and `n_dofs_per_cell()` on their owners. |
| Grid generation | `s.GridGenerator.subdivided_hyper_rectangle(tria, repetitions, p1, p2, *, colorize=False)` for tensor cells and `s.GridGenerator.subdivided_hyper_rectangle_with_simplices(...)` for triangles. Step-6 uses `s.GridGenerator.hyper_ball(tria, ...)`. D4–D7 register generators appropriate for their pairs. |
| Spaces and operands | `s.FunctionSpace(tria, "Lagrange", degree)` selects P on triangles or Q on tensor cells. Also accept explicit `"P"`, `"Q"` and `s.FunctionSpace(tria, element, handler)` with the supplied element already distributed on the handler. `s.VectorFunctionSpace(tria, family, degree, *, components=None)` uses `spacedim` components by default. `s.Function(space)` and `s.Constant(tria, value)` retain the existing `assign`, `snapshot` and controlled field `edit` methods. |
| Quadrature and conditions | `s.QGauss(n)` and `d.QGauss(n)` construct the same pair-independent rule descriptor. `s.DirichletBC(space, value, boundary)` checks the pair and field shape. The boundary selector keeps numeric IDs and `"on_boundary"`. Vector values use one entry per component, including vectors of length one. |
| Assembly, constraints and binding | `s.assemble`, `s.assemble_system`, `s.prepare_constraints`, `s.apply_constraints`, `s.update_constraints`, `s.assemble_residual`, `s.assemble_tangent`, `s.assemble_nonlinear_system` and `s.bind_form`. They retain their existing module or submodule signatures. Reused bound forms, constraints and systems retain pair and owner provenance. |
| Action and solve | `s.apply(form, direction, bcs=(), *, method=..., mapping=None, quadrature=..., cache_dir=...)` and `s.solve(equation, u, bcs=(), ...)` keep the existing FEValues and MatrixFree method choices and linear and nonlinear equation forms where supported. The proposed adaptive overload `s.solve(system, u, ...)` checks the assembled system's provenance. `s.solve_nonlinear` also covers the direct submodule entry. |
| Result and diagnostic types | `s.AssembledSystem`, `s.SolveReport`, `s.LinearSolveError`, `s.NewtonSolveError`, `s.InadmissibleStateError`, `s.BoundForm`, `s.PreparedForm` and `s.CoefficientSnapshot` name the shared types. Native-bearing results retain their originating pair. The array-only `newton_solve` controller can be shared as `s.newton_solve` without pair dispatch. |
| Adaptive traversal | `tria.active_cells()` and `tria.cells()` yield geometric cells. `V.active_cells()` and handler traversal yield DoF cells. Cell and face methods expose flags, neighboring cells, coarse/fine navigation and DoF gathers. The triangulation owns adaptation preparation and execution. Cells, faces and iterators inherit the pair and validity of their owner. |
| Adaptive evaluation and assembly | `s.FEValues`, `s.FEFaceValues` and `s.FESubfaceValues` accept `(V, rule, *, mapping=None, flags=...)` or `(mapping, element, rule, *, flags=...)`, then bind a cell on `reinit`. Update flags are shared values. `s.SystemAssembler(V, bcs=(), *, mapping=None)` and `s.LocalAssembler(form, *, mapping=None, quadrature=..., ...)` also support the step-6 local paths. |
| Adaptive fields, transfer and output | `s.CellData(tria, values=None)`, `s.GridRefinement.refine_and_coarsen_fixed_number`, `s.GridRefinement.refine_and_coarsen_fixed_fraction`, `s.KellyErrorEstimator.estimate`, `s.SolutionTransfer` and `s.write_vtu` mirror the step-6 signatures where available. They check the pair of supplied fields, cells and layouts. |

A vector component count is a positive integer independent of the context.
Use `TypeError` for nonintegral counts, including Booleans, and
`ValueError` for nonpositive counts.
The available counts depend on the pair, element and operation. Scalar Q
fields have UFL shape `()`. A one-component vector has UFL shape `(1,)`,
including when it is the default in `(1, 1)`. `VectorFunctionSpace` carries
the vector shape independently of the underlying element's component count.
Explicit `FunctionSpace` construction keeps its scalar inference for an
untagged one-component element. An ambient vector has Cartesian components.
A tangency condition requires an explicit constraint.

The installed `(2, 2)` quadrilateral runtime supports one or two vector
components in Q1 and Q2. `components=None` selects two. A one-component
vector uses a boundary value with one entry and keeps its component axis
in UFL values and gradients.

Require `V.ufl_domain() is tria.ufl_domain()` and
`V.triangulation is V.dof_handler.triangulation is tria`. The space passes
the private UFL domain to the UFL space constructor. The coordinate element
describes the actual reference cell and physical coordinate width.
`ufl.SpatialCoordinate(tria)` and `ufl.dx(domain=tria)` discover the same
domain. Use the genuine UFL trial, test, gradient, derivative and action
operators. A surface form is a cell form integrated with `ufl.dx`. Native
face evaluation and symbolic facet form lowering are separate capabilities.

Accept keyword-only `mapping=None` on geometry consumers, including
evaluators, assembly, constraints and lifting, action, estimation and
variational solve. Resolve an omitted mapping once per operation through
`tria.get_default_mapping()`, and retain that mapping through all its
geometry work. The initial defaults are linear simplex geometry on triangles
and Q1 geometry on quadrilaterals. Validate explicit mappings against the
pair, actual cell and UFL coordinate contract before sampling. Compatible
affine or bilinear alternatives cannot share cached geometry samples across
different mappings. A solve on an assembled system uses the stored
constraints and provenance.

## Geometry, quadrature and arrays

For `QGauss(n)`, cells use `dim` reference axes. Faces and subfaces use
`dim - 1` local reference axes, embedded into the parent reference cell
by their face mapping. The integration reference cell constructs its
Gauss-type rule. Tensor cells use tensor-product Gauss rules and triangles
use simplex Gauss rules. Size every buffer from the actual rule, including
an endpoint's single point of unit reference weight where supported.
Subface evaluation requires an actual supported subface. Respect explicit
`QGauss(n)` overrides and choose automatic rules from cell type, geometry
and polynomial degree. Degree tuples run over tensor reference axes.
Use a documented conservative fallback when exactness is unknown. In an
embedding, cell measures and weights use the induced geometry.

| Pair | Reference cell | Cell / facet reference widths | Cell / facet point counts | Physical point and scalar gradient width | Default vector shape |
| --- | --- | --- | --- | --- | --- |
| `(1, 1)` | Interval | 1 / 0 | `n` / 1 | 1 | `(1,)` |
| `(1, 2)` | Interval | 1 / 0 | `n` / 1 | 2 | `(2,)` |
| `(1, 3)` | Interval | 1 / 0 | `n` / 1 | 3 | `(3,)` |
| `(2, 2)` | Quadrilateral | 2 / 1 | `n²` / `n` | 2 | `(2,)` |
| `(2, 2)` | Triangle | 2 / 1 | Cell rule size / `n` | 2 | `(2,)` |
| `(2, 3)` | Quadrilateral | 2 / 1 | `n²` / `n` | 3 | `(3,)` |
| `(3, 3)` | Hexahedron | 3 / 2 | `n³` / `n²` | 3 | `(3,)` |

The cell evaluator uses physical points and derivatives. For a scalar
field on an embedded cell, the gradient is tangent to the cell, expressed
in ambient Cartesian coordinates. If `J` is the full-rank `(spacedim, dim)`
mapping Jacobian, the gradient is `J (Jᵀ J)⁻¹ grad_ref`. The runtime supplies
that physical gradient once. The UFL kernel neither projects it a second time
nor applies quadrature weights.

Here `q` counts quadrature points, `i` and `j` count local DoFs and `c` is
the number of field components. Preserve the step-6 rules for indexing,
native DoF ordering, independent read-only evaluation snapshots and writable
local tensors. Evaluation arrays are real `float64`.

| Quantity | Scalar shape | Vector shape |
| --- | --- | --- |
| Physical points or requested unit normals / co-normals | `(q, spacedim)` | `(q, spacedim)` |
| Weights `JxW` | `(q,)` | `(q,)` |
| Shape values and shape gradients | `(q, i)`, `(q, i, spacedim)` | `(q, i, c)`, `(q, i, c, spacedim)` |
| Full-dimensional shape Hessians, when supported | `(q, i, spacedim, spacedim)` | `(q, i, c, spacedim, spacedim)` |
| Field values and field gradients | `(q,)`, `(q, spacedim)` | `(q, c)`, `(q, c, spacedim)` |
| Gathered DoF values and local contributions | `(i,)`, `(i,)` and `(i, j)` | Same shapes with component DoFs in native order |

Every vector component axis stays present for `c = 1`. Embedded Hessians
remain gated until their derivative convention is specified and validated.
On a face or subface, `normal_vectors` means the outward unit vector tangent
to the cell and orthogonal to the facet. It is the usual outward normal in
full dimension and the outward co-normal on an embedded cell. At a curve's
endpoint it is the outward unit tangent. A cell evaluator may expose an
oriented ambient unit normal on a codimension-one mesh, where the orientation
comes from the cell. This uses the same property with a distinct documented
geometric meaning. Full-dimensional cells and codimension-two curves have no
canonical cell normal. A request for an unavailable normal fails explicitly.

## Construction and solve

Use the context or the module for numerical operations on the same `(2, 2)`
triangulation.

```python
import dealii as d
import ufl

s = d.Dimensions(2)
tria = s.Triangulation()
s.GridGenerator.subdivided_hyper_rectangle(tria, [2, 2], (0., 0.), (1., 1.))
V = s.FunctionSpace(tria, "Q", 1)
p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
a = ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
u = s.Function(V)
bc = s.DirichletBC(V, 0., "on_boundary")
report = s.solve(a == v * ufl.dx, u, [bc], backend="gmres", quadrature=d.QGauss(2))
assert report.converged
```

The [current 2D regression](../tests/integration/test_dimensions_legacy.py)
exercises `d.solve(a == L, u, [bc], backend="gmres", quadrature=d.QGauss(2))`
with both space construction paths. The Q1 square has one free DoF, whose
value is `3 / 32`. The call and result remain a compatibility check after the
triangulation migration.

The following proposed replacement constructs either triangular P2 or
quadrilateral Q2 fields through the same module API. The square has
homogeneous boundary values. The exact solution is
`x[0]*(1-x[0])*x[1]*(1-x[1])`. Compare the explicitly resolved default
mapping with an omitted mapping for raw assembly.

```python
import dealii as d
import ufl

tria = d.Triangulation()
d.GridGenerator.subdivided_hyper_rectangle_with_simplices(
    tria, [4, 4], (0., 0.), (1., 1.), colorize=True
)
V = d.FunctionSpace(tria, "Lagrange", 2)
x = ufl.SpatialCoordinate(tria)
dx = ufl.dx(domain=tria)
p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
a = ufl.inner(ufl.grad(p), ufl.grad(v)) * dx
L = 2 * (x[0] * (1 - x[0]) + x[1] * (1 - x[1])) * v * dx
u = d.Function(V)
bc = d.DirichletBC(V, 0.0, "on_boundary")
rule = d.QGauss(3)
report = d.solve(a == L, u, [bc], quadrature=rule)
mapping = tria.get_default_mapping()
A = d.assemble(a, mapping=mapping, quadrature=rule)
```

For quadrilaterals use `d.GridGenerator.subdivided_hyper_rectangle` with the
same arguments.

The `(3, 3)` context assembles and solves linear problems on hexahedra. This
unit-cube example has exact solution `x(1-x)y(1-y)z(1-z)`. Q2 reproduces it
with the tensor Gauss rule below.

```python
import dealii as d
import ufl

s = d.Dimensions(3)
tria = s.Triangulation()
s.GridGenerator.hyper_cube(tria, colorize=True)
tria.refine_global(1)
V = s.FunctionSpace(tria, "Q", 2)
x, y, z = ufl.SpatialCoordinate(tria)
a, b, c = x * (1 - x), y * (1 - y), z * (1 - z)
p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
dx = ufl.dx(domain=tria)
A = ufl.inner(ufl.grad(p), ufl.grad(v)) * dx
L = 2 * (a * b + a * c + b * c) * v * dx
u = s.Function(V)
bc = s.DirichletBC(V, 0., "on_boundary")
assert s.solve(A == L, u, [bc], backend="gmres", quadrature=d.QGauss(4)).converged
```

`DoFTools.map_dofs_to_support_points` returns three physical coordinates
per DoF. `VectorFunctionSpace` defaults to three Cartesian components in
this context. Operator actions, nonlinear solves and public face evaluation
are deferred for this pair.

### Surface reaction–diffusion

The `(2, 3)` runtime supports scalar Q1/Q2 cell forms with UFL `dx`,
including assembled Laplace–Beltrami and reaction–diffusion. Native
FEValues supplies the tangential gradient in three Cartesian coordinates.
A three-component field stores ordinary Cartesian values. Use
`components=2` for two independent components. Tangency of a vector field
requires an explicit constraint.

The example uses a populated quadrilateral surface. The reaction term
removes the constant nullspace. With natural boundary conditions, the exact
solution for unit load is one.

```python
import dealii as d
import ufl


def solve_surface(s, tria):
    V = s.FunctionSpace(tria, "Lagrange", 2)

    fe = s.FE_Q(2)
    dh = s.DoFHandler(tria)
    dh.distribute_dofs(fe)
    V_explicit = s.FunctionSpace(tria, fe, dh)
    assert V_explicit.n_dofs == V.n_dofs
    W = s.VectorFunctionSpace(tria, "Lagrange", 2)
    assert W.ufl_element().reference_value_shape == (3,)

    dx = ufl.dx(domain=tria)
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = (ufl.inner(ufl.grad(p), ufl.grad(v)) + p * v) * dx
    u = s.Function(V)
    rule = d.QGauss(3)
    matrix = s.assemble(a, quadrature=rule)
    report = s.solve(a == v * dx, u, quadrature=rule)
    return matrix, u, report

s = d.Dimensions(2, 3)
tria = s.Triangulation()
s.GridGenerator.parallelogram(tria, (0., 0., 0.), (1., 0., 1.), (0., 1., 0.))
assert solve_surface(s, tria)[2].converged
```

The planar reference uses the unit cross product of the two ordered tangent
directions as its normal. Reversing the sign leaves the tangent projector
and surface measure unchanged. The smooth sphere uses the outward radial
unit normal. A boundary co-normal points outward along the surface and is
perpendicular to the boundary edge. Public surface evaluators, `CellNormal`,
facet forms, matrix-free actions, nonlinear solves and higher-order mappings
remain unavailable for this path.

The [surface regression](../tests/integration/test_surface_runtime.py)
checks the pure stiffness matrix against the constant mode before solving
the reaction–diffusion problem. For the unit sphere it solves
`(-ΔΓ + I)u = 3x₀` with exact solution `u = x₀` on the smooth sphere.
Global refinement splits each of the six initial cells into four at each
level. The spherical manifold places each new vertex on the sphere. Assembly
uses the bilinear discrete geometry and evaluates the smooth forcing at the
radial projection of each mapped point. The error compares the numerical
values with the exact solution at those projected points. It uses
`QGauss(6)` over the discrete surface and checks the finest error again
with `QGauss(8)`. The four levels use 24, 96, 384 and 1,536 cells, with a
final L² error below 0.005 and successive rates above 1.7.

With `s = d.Dimensions(2, 3)` and `volume = d.Dimensions(3)`,
`volume.DoFHandler(surface_tria)` raises `ValueError` even though both
pairs have space dimension three. Likewise, `d.assemble(a)` given the
surface form raises `ValueError` with expected `(2, 2)` and actual
`(2, 3)`. An equal-pair context can dispatch work on the same mesh, while a
handler from an unrelated surface mesh still fails owner validation.

### Embedded interval reaction–diffusion

`GridGenerator.line_segment(tria, start, end)` creates a straight cell in
`Dimensions(1, 2)` or `Dimensions(1, 3)`. The vertices have `spacedim`
coordinates and their order defines boundary IDs 0 and 1, respectively.
Global refinement preserves the endpoints and the straight geometry.

Both calls below solve a scalar Q2 reaction–diffusion problem on a unit
segment. With unit tangent `t` from the origin, the arclength coordinate is
`s = t · x` and the solution is `1 + s + s(1-s)`.

```python
import dealii as d
import numpy as np
import ufl


def solve_segment(tangent):
    api = d.Dimensions(1, len(tangent))
    tria = api.Triangulation()
    api.GridGenerator.line_segment(tria, (0.,) * api.spacedim, tangent)
    tria.refine_global(2)
    V = api.FunctionSpace(tria, "Q", 2)
    x = ufl.SpatialCoordinate(tria)
    s = ufl.dot(x, ufl.as_vector(tangent))
    exact = 1 + s + s * (1 - s)
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    dx = ufl.dx(domain=tria)
    a = (ufl.inner(ufl.grad(p), ufl.grad(v)) + p * v) * dx
    load = (2 + exact) * v * dx
    bcs = [api.DirichletBC(V, 1., 0), api.DirichletBC(V, 2., 1)]
    u = api.Function(V)
    report = api.solve(a == load, u, bcs, backend="gmres", quadrature=d.QGauss(3))
    assert report.converged
    points = api.DoFTools.map_dofs_to_support_points(V.dof_handler)
    arclength = points @ tangent
    np.testing.assert_allclose(u.snapshot()[1], 1 + arclength + arclength * (1 - arclength),
                               atol=1e-12, rtol=0)


solve_segment((3 / 5, 4 / 5))
solve_segment((2 / 7, -3 / 7, 6 / 7))
```

deal.II evaluates cell gradients in ambient Cartesian axes and integrates
with arclength weights. The tangential gradient of the coordinate `x[i]`
is `(t ⊗ t)eᵢ`. The default vector space has `spacedim` independent
Cartesian components. A tangency condition requires an explicit constraint.
In three dimensions the tangent leaves a two-dimensional normal plane.
`CellNormal`, public cell and face evaluators, UFL facet integrals, operator
actions, nonlinear solves and output are unavailable for both embeddings.
Endpoint Dirichlet conditions use the vertex IDs above or `"on_boundary"`.

The [interval regression](../tests/integration/test_interval_runtime.py)
compares both embeddings with the closed-form Q1/Q2 interval oracle.
It orders DoFs by physical arclength to check both orientations and verifies
the raw matrix and load, endpoint lifting and reconstructed solution.

## Registration and versioned metadata

- D1 ([#37](https://github.com/dealii/py-dealii/issues/37)) owns the Python
  facade, legacy type and import compatibility, public validation, and lazy
  lookup and builds on the public triangulation API in
  [T1](https://github.com/dealii/py-dealii/issues/50).
  D2 ([#38](https://github.com/dealii/py-dealii/issues/38)) owns the
  native pair/operation registry, instantiation files and CMake wiring.
  Keep one native module, unique registration per type and pair, and a
  single inventory of built capabilities for lookup. A registry lookup
  takes the pair and operation name. Validate the reference cell for
  cell-specific operations. Coordinate feature-owned registrations with
  [T3](https://github.com/dealii/py-dealii/issues/52) and step-6, retaining
  lazy loading for the module shorthand.
- D3 ([#39](https://github.com/dealii/py-dealii/issues/39)) records
  `reference_cell`, `topological_dimension` and `geometric_dimension` in
  the version 3 manifest. The scalar and batch symbols retain ABI v1.
  The compiler packs physical derivative axes and vector components
  separately. Manually constructed pointwise forms still default to a
  full-dimensional layout, with an optional reference cell. Native cell
  and quadrature compatibility require a known reference cell. The new
  metadata is part of the compilation cache key.
- D4 and D5 add separate interval and volume instantiations using that
  registry. D6 and D7 own surface and curve acceptance. Promote specific
  operations in the [capability matrix](development-status.md#dimension-capabilities)
  only after installed-package evidence. Existing kernel tests alone
  establish compiler behaviour.

The native pair inventory is `py_dealii_native_pairs` in
[`runtime/CMakeLists.txt`](../runtime/CMakeLists.txt). For a new `dim_spacedim`
pair, add `types_dim_spacedim.cc` for the owner instantiations,
`assembly_dim_spacedim.cc` for supported assembly registrations, and
`pair_dim_spacedim.cc` for the `register_pair_dim_spacedim` entry point under
`runtime/cpp/pairs/`. These units reuse the owner and assembler templates in
`runtime/cpp/discretization/` and `runtime/cpp/kernel/`. Register features only
for their supported pairs. The module initializer registers each pair once.
`(2, 2)` keeps the original module-level types and other pairs receive separate
private submodules when enabled. The Python facade resolves native constructor
names through the pair registry on demand. Public numerical operations also
require a pair implementation in the facade.

## Compatibility tests

| Stage | Required checks |
| --- | --- |
| D0 baseline | Run the [legacy 2D regression](../tests/integration/test_dimensions_legacy.py) for direct and convenience construction, UFL forms, constrained solve and lazy import. The existing model tests cover retained owners and stale layouts, and the integration tests cover action and nonlinear solves. |
| D1 and D2 | Parameterize all six context pairs plus invalid inputs. Check equality and hashing, immutable properties, lazy native loading, same-pair interoperability after context destruction, and unavailable-operation diagnostics. Reject mismatched pairs, reference cells, mappings and owners before JIT or mutation. Interleave context and module calls on triangular and quadrilateral grids and compare implicit and explicit mappings. |
| D3 | Check reference and physical slot widths, scalar and singleton-vector ordering and supported or explicitly rejected forms for each pair and reference cell. Compare scalar and batch values, repeat cache hits and prove separate keys for `(2, 2)`, `(2, 3)` and `(3, 3)` and for triangle and square kernels on `(2, 2)` even for identical point expressions. Exercise legacy manifests. |
| D4 and D5 | Compare small independent interval and hexahedral element integrals, boundary markers, measures, constraint lifting and manufactured solutions. Check Q2 polynomial reproduction and Q1 convergence. Keep a legacy 2D solve in the same interpreter. |
| D6 and D7 | Compare a tilted surface patch with an isometric square and inclined embedded segments with the interval oracle. Check tangential gradient projections, orientation, Cartesian component counts, surface and endpoint measures and stale or foreign handles. Include the nonconstant sphere refinement study and reject any unsupported normals, actions or solves explicitly. |
| D8 | Run the installed mixed-context tutorial and publish the verified operation-by-pair matrix. Record exact deal.II and compiler versions, revision, commands, tolerances, skips, and the current 2D adaptive result. |
