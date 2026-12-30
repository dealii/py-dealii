# UFL compiler and JIT API

Install [`dealii-ufl`](../installation.md#source-installation) to lower UFL
forms and generate kernels independently of the Python deal.II runtime.
The distribution pins `fenics-ufl==2026.3.0`. Basix is used in the example
to describe UFL elements and is installed separately.

## Form analysis

```text wrap
dealii_ufl.forms.lower_form(form)
```

`lower_form` returns a `dealii_ufl.forms.LoweredForm`. Its `pointwise`
attribute describes the rank, dimension, ordered input slots, test/trial
slots and output expressions. Coefficient and constant references retain the
binding back to the original form operands. Read the slot lists to pack
samples in the expected order.

A `dealii_ufl.forms.FormLoweringError` signals an unsupported expression,
domain or integral. The compiler supports real single-domain H¹ cell
integrals on full-dimensional triangles, quadrilaterals and hexahedra, with ranks
0–2 and separate linearity in each argument. The triangle tests cover P1 and P2. Physical coordinates, field
values and gradients, and constant operands have explicit slots.
Supported scalar predicates are `lt`, `le`, `gt` and `ge` in
argument-independent `conditional` expressions. Unsupported cases include
facet forms, mixed domains, complex data, test-dependent predicates and
unsupported pullbacks. See the [standalone tutorial](../tutorials/compiler.md#piecewise-coefficients)
for the piecewise step-6 coefficient and its strict interface test.

## Standalone C++ and SIMD

```text wrap
dealii_ufl.jit.generate_header(form)
```

Pass `lower_form(form).pointwise` to obtain a self-contained C++17 header.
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

Give `compile_kernel` a pointwise form and a writable cache directory.
The result owns its loaded kernel library. Call it with a single input
array, or use `kernel.evaluate_batch(points, active=mask)` for sample-major
rows and an optional boolean activity mask. Inactive rows are skipped
and return zeros. The batched Python interface loops over scalar calls.
The templated header provides the separate SIMD route.

The compilation cache keys the structural expression, layout and toolchain.
Updating sampled coefficient values can reuse the same artifact. A checked
failure reports the invalid evaluation rather than silently returning a
partial result.

The [tested reaction–diffusion example](../tutorials/compiler.md) checks
scalar, batch and header outputs against independent sample values, including
test contractions of 19 and 49 before and after the coefficient update.
For native mesh, constraints and variational solves use the
[Python runtime reference](python.md).
