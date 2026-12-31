# Checked pointwise kernels

Run the standalone compiler tests with Python 3.11+, the compiler package,
pytest, NumPy and Basix available:

```sh
python -m pytest -q tests/jit tests/forms
```

Generated headers keep `void evaluate<Number>(inputs, outputs)` for standalone
C++17 consumers, including SIMD numeric types with ADL math overloads. This
entry point requires admissible inputs. The same expression implementation
provides `bool evaluate_checked<Number>(inputs, outputs)` for real scalar
types. It returns `true` on success and `false` on invalid domains or
non-finite inputs, intermediates or results. It writes outputs only after all
checks succeed. Shared subexpressions are emitted once for both paths.

The checked path rejects log arguments at or below zero, negative sqrt
arguments, zero divisors, negative bases with nonintegral real exponents and
zero bases with negative exponents before evaluating those operations.
`sqrt(0)`, negative bases with integral exponents and `pow(0, 0) == 1` retain
the C++ real math behavior. Arithmetic overflow is detected after the
operation; this interface does not promise to avoid overflow exceptions.
Compile without fast-math options that discard finite-value checks.

The ABI v1 JIT entry points use checked scalar evaluation. Point status 0
means success and 1 means failure. Batch status 0 means success. On failure
the status is the first failing active lane's zero-based index plus one.
Inactive rows are skipped and zeroed. The failed sample leaves its output row
untouched, and later rows have not run. Python exposes failures as
`FloatingPointError` and identifies the failing batch lane.

The additional `dealii_ufl_diagnose_v1(in, out, value)` symbol replays one
sample with the same checks. On failure it returns a pointer to a static
operation description and writes the offending value. On success it returns
null and writes the output row. Checks in a conditional run only in the
selected branch. The manifest records the diagnostic symbol, and the changed
wrapper and generated source select new cache entries.

A nonlinear bridge can lower `det(I + grad(u)) * dx` and evaluate it on
constrained candidate samples through the ordinary kernel interface, testing
every active determinant for positivity. It can also lower
`ln(det(I + grad(u))) * dx`: ordinary scalar/batch evaluation then rejects
nonpositive determinants before taking a logarithm. A determinant-only kernel
returns finite zero or negative determinants normally. No material-specific
domain is inferred for an expression that does not contain a logarithm.
The bridge owns candidate sampling, state restoration and backtracking.

Tests cover zero and negative domains, valid boundary samples, shared/nested
expressions, invalid intermediates hidden by finite final expressions,
non-finite inputs/results, ABI statuses, output preservation and inactive
lanes. Standalone C++ floating-point exception checks verify rejection before
invalid log, sqrt, division and power. Neo-Hookean tests independently check
energy, stress, tangent and action in two and three dimensions, together with
candidate determinant/log-determinant kernels. These are pointwise compiler
tests; they do not establish native Newton integration or 3D runtime support.
