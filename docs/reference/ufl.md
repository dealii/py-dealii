# UFL compiler and JIT API

Install [`dealii-ufl`](../installation.md#source-installation) to lower UFL
forms and expressions and generate kernels independently of the Python deal.II runtime.
The distribution pins `fenics-ufl==2026.3.0`. Basix is used in the example
to describe UFL elements and is installed separately.

## Form analysis

```text wrap
dealii_ufl.forms.lower_form(form, *, complex_mode=False)
```

Use `complex_mode=True` to lower scalar complex forms in the standalone
compiler. `inner(a, b)` conjugates `b`, while `dot(a, b)` multiplies
without conjugation. Trial arguments are linear and test arguments are
conjugate-linear. Complex constants, gradients, `conj`, `real`, `imag`,
and scalar modulus are supported. Complex conditional comparisons are
outside this subset.

The generated complex kernel accepts `std::complex<double>` arrays through
`evaluate_checked`. Its `evaluate_interleaved_checked` entry point accepts
two doubles per logical slot, real part first. Both use the same test and
trial slot order as the real kernel. Geometry inputs require a zero imaginary
part. Quadrature weights are supplied by the caller. The Python JIT takes
ordinary Python complex numbers, validates the same domains in scalar and
batched calls, and distinguishes complex artifacts by scalar type, packing,
and ABI revision.

`lower_form` returns a `dealii_ufl.forms.LoweredForm` with the common
`domain`, `rank`, original `coefficients` and `constants`, and a tuple of
`groups`. Each `dealii_ufl.forms.IntegralGroup` holds a `pointwise`
descriptor and an `estimated_polynomial_degree`. The descriptor records
the integration kind, selector, explicit quadrature degree, rank,
reference cell, topological and geometric dimensions, ordered inputs,
test/trial slots and output expressions. A pure `dx` form also exposes
`pointwise`, `quadrature_degree` and `estimated_polynomial_degree`
directly on the lowered form. Use `groups` to dispatch facet or particle integrals.

A `dealii_ufl.forms.FormLoweringError` signals an unsupported expression,
domain or integral. The compiler supports real single-domain H¹ and scalar
L² identity-pullback cell integrals on intervals, triangles, quadrilaterals and hexahedra, with ranks
0–2 and separate linearity in each argument. The tests cover P1 and P2
triangles, intervals embedded in two or three dimensions, and triangular
and quadrilateral surfaces in three dimensions. The caller supplies coordinates and field
gradients expressed in physical axes, including for embedded cells. Geometry terminals such as `CellNormal` remain
outside the supported subset.

### Mixed H(div) and L² forms

On planar quadrilaterals, the compiler accepts one mixed parent argument on
each test or trial axis. Each parent contains one two-component H(div) field
with contravariant Piola pullback and one scalar L² field with identity
pullback. The fields may appear in either order. The following example assumes
`W` is a UFL function space with those descriptors.

```python
import ufl
from dealii_ufl.forms import lower_form, select_mixed_block

u, p = ufl.TrialFunctions(W)
v, q = ufl.TestFunctions(W)
a = (ufl.inner(u, v) - p * ufl.div(v) - q * ufl.div(u)) * ufl.dx
pointwise = lower_form(a).pointwise
flux_pressure = select_mixed_block(pointwise, 0, 1)
assert select_mixed_block(pointwise, 1, 1) is None
```

`pointwise.mixed_layout.arguments` lists the test and trial axes by UFL
argument number. Each axis is a tuple of field descriptors with a subelement
`path`, flat UFL `component_offset`, child `shape` and `pullback`. An
argument `Slot.field` is the index of the child on that axis, and
`Slot.component` indexes within that child. A `"divergence"` slot is scalar
and uses the native physical divergence of the H(div) basis. Full divergence
is supported. Individual H(div) gradient entries are outside this contract.

Each mixed output uses the same dense slot order as ordinary pointwise forms.
`select_mixed_block(pointwise, test_field, trial_field)` reduces that layout
to a chosen block and drops unused inputs. For a rank-one load, supply just
the test field. A structurally absent contribution returns `None`. This
preserves the vector flux as one field even when a kernel uses two physical
components.

For a load, the cell group may use scalar forcing and physical coordinates.
An exterior group such as
`-p_D * ufl.dot(v, ufl.FacetNormal(W.ufl_domain())) * ufl.ds` uses the
physical outward normal and the oriented physical flux test basis.
The runtime supplies physical values and divergence with the native
contravariant Piola transform and orientation already applied. The compiler
leaves UFL pullback and integral scaling disabled. Quadrature traversal,
physical `JxW`, basis contraction and global scatter remain with the caller.

Use an H(div) descriptor matching the native RT element. In the pinned
Basix 0.12.0 fixture environment, the Basix quadrilateral RT element reports
`HCurl` alongside its contravariant Piola mapping. The compiler checks both
metadata items and the standalone tests supply a synthetic H(div) descriptor
matching the native contract.

### Particle point sums

The standalone compiler accepts a synthetic `ParticleSamples` source with
named scalar, vector and tensor properties on a UFL mesh. A concrete particle
handler can construct that source from its schema and retain it across calls.

```python
import basix.ufl
import ufl
from dealii_ufl.forms import ParticleMeasure, ParticleSamples, lower_form

mesh = ufl.Mesh(basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,)))
space = ufl.FunctionSpace(mesh, basix.ufl.element("Lagrange", "quadrilateral", 1))
particles = ParticleSamples(mesh, {"charge": (), "force": (2,), "stress": (3, 2)})
dp = ParticleMeasure(particles)
q = particles.coefficient("charge")
lowered = lower_form(q * ufl.TestFunction(space) * dp)
(group,) = lowered.groups
assert group.particle_samples is particles
assert group.pointwise.integral_type == "particle"
```

A particle group describes a scalar functional or a rank-one scalar or vector
load. For example, use `ufl.inner(particles.coefficient("force"), v_vector) * dp`
with a compatible vector test space. An integrand can combine named properties
with finite element coefficients sampled on the same cell, constants and
physical coordinates. Tensor components use their UFL multi-index.
Particle properties require their own source's measure. A form can use one
particle source alongside ordinary integration groups. Spatial derivatives
of particle properties and quadrature metadata on `dp` are unsupported.

For each active particle, pack one sample-major row in the pointwise input
order. A `particle_property` input's number indexes
`pointwise.particle_properties`, a tuple of name and shape descriptors.
Its slot selects the scalar component. The positions of regular coefficients
still index `lowered.coefficients`. Contract the kernel output with the
test basis at that particle when there are test slots, then sum each
contribution once. An empty cell batch contributes zero. The caller owns
cell grouping and particle traversal. There is no cell volume, face area or
physical `JxW` factor. Add any particle weight to the integrand explicitly.

In pinned UFL 2026.3.0, the measure uses the built-in `custom` integration
kind and typed subdomain data. The compiler retains source identity from the
original measure because UFL's integral preprocessing discards its
subdomain data. Property names and shapes live on the symbolic spaces, so
replacing a coefficient with one on the same space preserves the descriptor.
The generated manifest records structural property descriptors. Numerical
values, point coordinates, particle counts, IDs and source identities are
supplied or bound by the caller independently of the compiled artifact.

### Material coefficients

`d.MaterialCoefficient(tria, {0: 1.0, 7: 2.5, 42: 10.0})` creates a scalar
UFL operand on `tria`. Each active cell reads its current `cell.material_id`
when the form is integrated. The native integration loop looks up the
label once per cell for each material input. Labels can be sparse, and an
unmapped label raises an error. `assign(table)` replaces the table for
future calls while already prepared assemblies retain their snapshot.
Changing values or cell labels reuses the compiled pointwise kernel.
An active cell's material label is independent of its boundary IDs, active
FE index and MPI subdomain ID. Refinement inherits the parent's label.

For manual integration, fetch the value with `table[cell.material_id]`
once before the cell's quadrature loop. For an equivalent finite-element
field, create a scalar `d.FunctionSpace(tria, "DGQ", 0)`. For each cell
of that space, put the table value at `cell.dof_indices` in the coefficient
vector, then assign that vector to a `d.Function` on the DGQ space. Keep the
field synchronized explicitly after changing labels.

In the lowered form, a `material` input indexes the operand in
`LoweredForm.constants`. To consume the kernel with a separate integration
adapter, resolve that operand's owning domain and use the label of the
cell on that domain. Pass the selected scalar in the corresponding input
slot at each point. The kernel applies no quadrature weights.

### Exterior facet dispatch

Scalar H¹ and L² identity-pullback linear and bilinear forms can use `ds` and `ds(id)`, alone or
alongside `dx`. The pointwise `integral_type` is `"cell"` or
`"exterior_facet"`. The `subdomain_id` is `"everywhere"` or the explicit
nonnegative integer boundary ID, including zero. The
`quadrature_degree` is the explicit metadata value or `None`.
Terms with the same kind, selector and quadrature degree share a group.
When the same facet selector has several quadrature degrees, dispatch each
group with its own rule. A degree estimate describes the integrand and
can guide the caller's choice of quadrature.

```python
import basix.ufl
import ufl
from dealii_ufl.forms import lower_form

mesh = ufl.Mesh(basix.ufl.element("Lagrange", "triangle", 1, shape=(2,)))
space = ufl.FunctionSpace(mesh, basix.ufl.element("Lagrange", "triangle", 1))
v = ufl.TestFunction(space)
x = ufl.SpatialCoordinate(mesh)
n = ufl.FacetNormal(mesh)
flux = ufl.dot(ufl.grad(ufl.exp(-ufl.dot(x, x))), n)
load = lower_form(v * ufl.dx + 2 * v * ufl.ds + flux * v * ufl.ds(0))
assert {(g.pointwise.integral_type, g.pointwise.subdomain_id) for g in load.groups} == {
    ("cell", "everywhere"), ("exterior_facet", "everywhere"), ("exterior_facet", 0)
}
```

For either local or global assembly, execute cell groups at cell
quadrature points and facet groups at exterior face quadrature points.
On a face with boundary ID `b`, add every `"everywhere"` facet group
and every facet group with selector `b`. The same rule applies to each
form of a pair independently. A missing group contributes zero.
The runtime owns face selection, traversal, basis contraction and
multiplication by physical `JxW` exactly once per contribution.

Pack inputs in each descriptor's order. Coefficient and constant numbers
index the corresponding original form tuples even when only one group
uses an operand. Each group has its own test/trial slot lists, with values
before physical gradients. In a facet group, the requested coordinate
components come before the requested normal components, each in ascending
physical axis order. For `Input.source == "normal"`, the operand number
is zero and `Slot("value", (i,))` requests component `i` of the physical
outward unit normal at that point. A group can use a subset of the
components. Facet kernels can be evaluated with the same scalar, batch and
templated header interfaces as cell kernels.

Supported scalar predicates are `lt`, `le`, `gt` and `ge` in
argument-independent `conditional` expressions. Unsupported cases include
explicit restrictions on exterior facets, cell markers, a facet normal
in a volume integral, mixed domains, complex data,
test-dependent predicates and unsupported pullbacks. See the
[standalone tutorial](../tutorials/compiler.md#piecewise-coefficients)
for the piecewise step-6 coefficient and its strict interface test.

### Interior facet dispatch

The standalone compiler lowers scalar H¹ and discontinuous L²
identity-pullback forms with whole-interface `dS`, alone or alongside
`dx`, `ds` and `ds(id)`. For example, on a scalar DG space:

```python
p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
facet = lower_form(ufl.jump(p) * ufl.jump(v) * ufl.dS).groups[0].pointwise
```

The descriptor has `integral_type == "interior_facet"` and
`subdomain_id == "everywhere"`. Interior facet IDs and marker data
are unsupported. On planar serial meshes, `d.assemble`, `d.assemble_system`
and `d.solve` consume the two-sided descriptor for scalar spaces. The runtime
visits each physical face or hanging subface once, uses the plus side's
outward normal and weight, and scatters through the joint DoF indices.
A bilinear `dS` term selects flux sparsity before assembly. Exterior terms
remain on `ds` and can be combined with interior and volume terms.

For inspection, `local = d.LocalAssembler(form)` and
`indices, tensor = local.interior_face(interface)` use the same local
contraction as global assembly. The indices are the global DoF numbers
for the tensor rows and columns. Use the handles from
`space.interior_faces()` on the same layout.

Each input occupies one scalar position in the order of `facet.inputs`.
Coefficient slots identify the original operand, then side, value or
physical gradient, component and axis. Constants and coordinates are
shared, even if they were explicitly restricted. Normal slots identify
the outward unit normal for the indicated side. The caller aligns
quadrature points physically before packing a sample. At the same point,
the two normals are opposite and the coordinate is shared.

Use explicit restrictions for test and trial traces, discontinuous
coefficients, gradients and normals. A continuous coefficient's
unrestricted value is sampled on the plus side. UFL expands `jump`
and `avg` into the restricted quantities. Gradients are physical
derivatives of the trace's cell field.

Each test or trial slot has `side="+"` or `side="-"`. List all plus
slots first and all minus slots second, using the same ordered quantities
on both sides. Within a side, put the value first and gradients in
physical-axis order. Return the linear output as two consecutive side
vectors. For a bilinear form, interpret the flat output as a row-major
matrix of test slots by trial slots. Its blocks are plus/plus,
plus/minus, minus/plus and minus/minus. The example returns those four
value coefficients as `(1, -1, -1, 1)`. The kernel does not traverse
faces, contract basis functions or apply quadrature weights.

### hp family feasibility prototype

The test descriptor models the ordered FE identities of a Q2–Q7 family
under UFL 2026.3.0. Its symbolic representation retains order, duplicates,
families, common value shape and compatible pullback. Active FE indices
belong to the numerical layout. The Q2–Q7 descriptor reports an embedded
subdegree of 2 and superdegree of 7 as symbolic bounds. These bounds do
not select a local polynomial degree or create a basis on inactive cells.

A single coefficient and its differentiated residual keep their symbolic
space as the numerical layout changes. The Q2 and Q7 stiffness kernels
share a cache entry because their reference cell, pointwise slots and
arithmetic agree. Their numerical basis sizes and quadrature rules differ.
A mass form illustrates a required specialization because it reads basis
values where stiffness reads gradients. A change of pointwise inputs,
outputs or arithmetic changes the manifest and can require a new artifact.
The numerical assembly plan also records the current DoF generation,
active indices, selected mapping and selected cell and face rules.

The native C++ fixture selects Q2 and Q7 on neighboring cells, verifies local
basis sizes and separate cell and face rules, then swaps the active indices
and redistributes on the same triangulation. A separate Python fixture
compares the shared symbolic kernel against native cell assembly for each
degree. It checks stale storage after replacing a DoF layout. Production hp
bindings will need to carry the same invalidation through active-index
changes and explicitly transfer field values before redistributing.

The descriptor keeps Q, DGQ0 and FE_Nothing identities distinct. FE_Nothing
contributes no basis and no guaranteed constant. The native reference also
checks a two-component FESystem with an inactive component. The current
lowerer accepts scalar L² identity-pullback fields where supported, while
vector L² families with inactive or discontinuous components still require
an explicit lowering and dispatch contract. Collection construction is
independent of that lowering decision.

## Expression analysis

```text wrap
dealii_ufl.forms.lower_expression(expression, *, domain=None, facet=False)
```

`lower_expression` returns a `dealii_ufl.forms.LoweredExpression` for sampling
a real scalar, vector or square matrix UFL expression directly at physical points. It
retains the mesh domain and the original `coefficients` and `constants`
in UFL count order within each source. Supply `domain=` for a domain-free
UFL expression such as `ufl.as_ufl(2)`, or to require a specific mesh.

The `pointwise` descriptor records `reference_cell`,
`topological_dimension` (dim), `geometric_dimension` (spacedim), and the
ordered `inputs`. Each input occupies one scalar position in a sample
row. `Input.source` selects `coefficient`, `constant`, `coordinate` or `normal`.
`Input.number` indexes the corresponding operand tuple, or is zero for
coordinates and normals. Use `Slot.component` for a value component and
`Slot.axis` for the physical derivative axis of a gradient slot.
`Slot.component == ()` denotes a scalar operand. Pack exactly the listed
slots in descriptor order. Supply the physical coordinate and field
samples for each point, repeating constant values in each sample row.
Set `facet=True` to accept `ufl.FacetNormal(mesh)` and supply the physical
outward unit normal at each point. These inputs use the same value slots as
[exterior facet forms](#exterior-facet-dispatch).

`output_shape == ()` gives one scalar per point. A vector
`output_shape == (n,)` gives `n` components in ascending UFL component
order. For `grad(u)` of a scalar field these components are the physical
coordinate axes in ascending order, including for embedded meshes.
A square matrix with `output_shape == (n, n)` gives `n*n` components in
row-major order. For a 2×2 matrix the order is `(xx, xy, yx, yy)`.
Every shape retains all components, including structural zeros. Expressions
have no test or trial slots. JIT calls return one flat tuple per sample,
including for scalars. A C++ consumer receives the same flat output array.
Visualization-specific padding belongs to the output adapter.

The supported scalar operations and conditional predicates are shared with
forms. Coefficients remain scalar or vector H¹ fields with identity pullback.
Use their values and first gradients along with constants and coordinates.
UFL expands identity, tensor sums and products, contractions, transpose,
determinant and inverse into scalar operations in the original UFL
dimensions. `FormLoweringError` reports unsupported operators, unsupported
output shapes such as rectangular matrices and higher-order tensors, free
indices, trial or test arguments, integrals and foreign mesh domains.

```python
from tempfile import TemporaryDirectory

import basix.ufl
import ufl
from dealii_ufl.forms import lower_expression
from dealii_ufl.jit import compile_kernel

mesh = ufl.Mesh(basix.ufl.element("Lagrange", "triangle", 1, shape=(2,)))
space = ufl.FunctionSpace(mesh, basix.ufl.element("Lagrange", "triangle", 2))
u = ufl.Coefficient(space)
flux = lower_expression(-2 * ufl.grad(u))
assert flux.pointwise.output_shape == (2,)
# For u = x**2 + 3*y, grad(u) is (2*x, 3) in physical axes.
with TemporaryDirectory() as cache:
    kernel = compile_kernel(flux.pointwise, cache_dir=cache)
    assert kernel.evaluate_batch([(0.5, 3), (1.0, 3)]) == (
        (-1.0, -6.0), (-2.0, -6.0)
    )
```

For the [intrinsic 2D hyperelastic example](../tutorials/hyperelastic.md),
lower `F = Identity(2) + grad(u)`, the first Piola stress
`P = mu * F + (lam * ln(J) - mu) * inv(F).T`, and the Cauchy stress
`dot(P, F.T) / J` directly as 2×2 expressions with scalar material constants
`mu` and `lam`. Here `J = det(F)` is a scalar deformation determinant.
The Newton tangent `K` is the bilinear form obtained by differentiating
the residual. Its pointwise rows and columns correspond to test and
trial slots, respectively. A standalone determinant kernel can return a
negative value. In checked kernels, `ln(J)` requires positive `J` and
`inv(F)` requires nonzero `J` when those operations are evaluated.

## Real scalar math capabilities

The compiler lowers real scalar expressions from UFL 2026.3. Generated checked
kernels report domain failures before returning samples. The standalone
`evaluate` interface is unchecked. It expects valid inputs, including in
every SIMD lane. Include the deal.II vectorization header before the generated
kernel header when instantiating the template with `VectorizedArray`.

| UFL functions | Lowering and scalar C++ | VectorizedArray | Generated derivatives | Direct point evaluation | Domain and limits |
| --- | --- | --- | --- | --- | --- |
| Power | Tested, including a varying exponent | Tested | First derivative tested for a positive base | Same compiled expression path | Negative bases require integral exponents. Zero cannot have a negative exponent. Derivatives can impose stricter domains. |
| `sqrt`, `ln`, `exp` | Tested | Tested | First derivatives tested | Same compiled expression path | Square root accepts zero. Its derivative is singular there. The logarithm needs a positive argument. Exponential overflow is a checked failure. |
| `sin`, `cos`, `tan` | Tested | Tested | First derivatives tested | Same compiled expression path | Tangent and its derivatives have poles at odd multiples of π/2. Checked evaluation catches non-finite results. |
| `asin`, `acos`, `atan` | Tested | Tested | First derivatives tested | Same compiled expression path | Arcsine and arccosine accept values in [-1, 1]. Their derivatives are singular at the endpoints. |
| `sinh`, `cosh`, `tanh` | Tested | Tested | First derivatives tested | Same compiled expression path | Hyperbolic sine and cosine can overflow for large arguments. |
| `atan2`, `erf`, `bessel_J`, `bessel_Y`, `bessel_I`, `bessel_K` | Rejected by the lowerer | Unavailable | Unavailable | Unavailable | These operations need explicit scalar and SIMD contracts before enabling them in generated kernels. |
| Inverse hyperbolic functions | No corresponding UFL 2026.3 operators | Unavailable | Unavailable | Unavailable | The pinned UFL release supplies inverse circular functions. |

`SpatialFunction.from_ufl` uses compiled kernels for coordinate-only direct
point evaluation. A regression checks values, gradients and Hessians on a
combination of sine, cosine, arctangent, square root and hyperbolic cosine.
`FEValues.evaluate` uses the same lowerer for supported geometric inputs.
Field-dependent point evaluation follows the separate evaluator's operand
restrictions. Generated derivatives are expressions in their own right and
must satisfy the same supported-node and domain checks.

## Standalone C++ and SIMD

```text wrap
dealii_ufl.jit.generate_header(form)
```

Pass a `pointwise` descriptor from an integral group or a lowered expression
to obtain a self-contained C++17 header. Generate each group independently.
A caller provides physical samples in input slot order and stores the
pointwise result in an output array. For a rank-two form the outputs are
test-row/trial-column coefficients. Basis gathering, contraction and
quadrature weights belong to the consumer. The generated namespace
`dealii_ufl_kernel` provides `input_count`, `output_count`,
`evaluate<Number>` and the scalar `evaluate_checked` entry point.

The [C++ example](../../examples/compiler/consume.cc) verifies
`double` and `dealii::VectorizedArray<double>` instances of the same
generated header. Conditional kernels choose branches separately per lane.
Populate all lanes for a direct header call. The checked scalar evaluator
reports mathematical-domain or non-finite failures and writes outputs only
on success.

## Just-in-time evaluation

```text wrap
dealii_ufl.jit.compile_kernel(form, *, cache_dir, compiler="c++")
```

Give `compile_kernel` a pointwise form or expression and a writable cache directory.
The result owns its loaded kernel library. Call it with a single input
array, or use `kernel.evaluate_batch(points, active=mask)` for sample-major
rows and an optional boolean activity mask. Inactive rows are skipped
and return zeros. The batched Python interface loops over scalar calls.
The templated header provides the separate SIMD route.

The compilation cache keys the structural expression, layout and toolchain.
The manifests record `reference_cell`, `topological_dimension` and
`geometric_dimension`. Cell integrals use version 3 with form rank and
argument slots. Expressions use version 4 with `kind: "expression"` and
`output_shape`, for example `[]`, `[4]` or `[2, 2]`. Exterior facets use version 5 with
`integral: "exterior_facet"`, form rank, argument slots, `subdomain_id` and
`quadrature_degree`. Facet selectors and explicit degrees get separate
artifacts even when they produce identical C++. Interior facets use version 6
with sided slots and the same C ABI. Cache each group separately.
The manifests share the v1 C ABI, with sample-major batch rows and
the first failing active row reported as a one-based status. Different
shapes, dimensions or layout kinds get separate cache entries even when
they generate identical C++. Updating numerical samples reuses the
artifact. Python raises `FloatingPointError` on checked evaluation
failure and includes the zero-based batch row when applicable.

The [tested reaction–diffusion example](../tutorials/compiler.md) checks
scalar, batch and header outputs against independent sample values, including
test contractions of 19 and 49 before and after the coefficient update.
For native mesh, constraints and variational solves use the
[Python runtime reference](python.md).
