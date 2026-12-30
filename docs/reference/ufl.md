# UFL compiler and JIT API

Install [`dealii-ufl`](../installation.md#source-installation) to lower UFL
forms and expressions and generate kernels independently of the Python deal.II runtime.
The distribution pins `fenics-ufl==2026.3.0`. Basix is used in the example
to describe UFL elements and is installed separately.

## Form analysis

```text wrap
dealii_ufl.forms.lower_form(form)
```

`lower_form` returns a `dealii_ufl.forms.LoweredForm`. Its `pointwise`
attribute describes the rank, reference cell, topological and geometric
dimensions, ordered input slots, test/trial slots and output expressions.
The geometric dimension sets the number of physical coordinate axes and scalar
gradient slots. Coefficient and constant references retain the binding back to
the original form operands. Read the slot lists to pack samples in the
expected order.

A `dealii_ufl.forms.FormLoweringError` signals an unsupported expression,
domain or integral. The compiler supports real single-domain H¹ cell
integrals on intervals, triangles, quadrilaterals and hexahedra, with ranks
0–2 and separate linearity in each argument. The tests cover P1 and P2
triangles, intervals embedded in two or three dimensions, and triangular
and quadrilateral surfaces in three dimensions. The caller supplies coordinates and field
gradients expressed in physical axes, including for embedded cells. Geometry terminals such as `CellNormal` remain
outside the supported subset.

Supported scalar predicates are `lt`, `le`, `gt` and `ge` in
argument-independent `conditional` expressions. Unsupported cases include
facet forms, mixed domains, complex data, test-dependent predicates and
unsupported pullbacks. See the [standalone tutorial](../tutorials/compiler.md#piecewise-coefficients)
for the piecewise step-6 coefficient and its strict interface test.

## Expression analysis

```text wrap
dealii_ufl.forms.lower_expression(expression, *, domain=None)
```

`lower_expression` returns a `dealii_ufl.forms.LoweredExpression` for sampling
a real scalar, vector or square matrix UFL expression directly at physical points. It
retains the mesh domain and the original `coefficients` and `constants`
in UFL count order within each source. Supply `domain=` for a domain-free
UFL expression such as `ufl.as_ufl(2)`, or to require a specific mesh.

The `pointwise` descriptor records `reference_cell`,
`topological_dimension` (dim), `geometric_dimension` (spacedim), and the
ordered `inputs`. Each input occupies one scalar position in a sample
row. `Input.source` selects `coefficient`, `constant` or `coordinate`.
`Input.number` indexes the corresponding operand tuple, or is zero for
coordinates. Use `Slot.component` for a value component and
`Slot.axis` for the physical derivative axis of a gradient slot.
`Slot.component == ()` denotes a scalar operand. Pack exactly the listed
slots in descriptor order. Supply the physical coordinate and field
samples for each point, repeating constant values in each sample row.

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

## Standalone C++ and SIMD

```text wrap
dealii_ufl.jit.generate_header(form)
```

Pass the `pointwise` descriptor from either lowering entry point to obtain a
self-contained C++17 header.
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
Both manifest layouts record `reference_cell`, `topological_dimension` and
`geometric_dimension`. Cell integrals use version 3 with form rank and
argument slots. Expressions use version 4 with `kind: "expression"` and
`output_shape`, for example `[]`, `[4]` or `[2, 2]`. They share the v1 C ABI,
with sample-major batch rows and the first failing active row reported as
a one-based status. Different
shapes, dimensions or layout kinds get separate cache entries even when
they generate identical C++. Updating numerical samples reuses the
artifact. Python raises `FloatingPointError` on checked evaluation
failure and includes the zero-based batch row when applicable.

The [tested reaction–diffusion example](../tutorials/compiler.md) checks
scalar, batch and header outputs against independent sample values, including
test contractions of 19 and 49 before and after the coefficient update.
For native mesh, constraints and variational solves use the
[Python runtime reference](python.md).
