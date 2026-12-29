# Pointwise form representation

The compiler uses the Python types in `dealii_ufl.ir`. This is a shared contract for the first implementation. The C++ ABI and batch buffer layout will be specified by the code generator after the scalar and batched test fixtures run.

- A `Slot` holds either a `value` component or a `gradient` component and its physical derivative axis. A scalar has component `()`. A vector has component `(i,)`. Coordinates use a value component `(axis,)`.
- Each `Input` points to one scalar in the runtime input buffer. Its source is `coefficient`, `constant` or `coordinate`. Operand numbers are zero-based within each source. Coordinates use operand number zero. The original form's operands must be recoverable in the binding step.
- An `Expr` with operation `literal` stores a finite real number in `value`. An `input` expression stores a zero-based index into the input buffer. Other nodes store children in `args`. Start with binary `add`, `mul`, `div` and `pow` and unary `neg`, `log` and `sqrt`. Confirm additional operations with both compiler owners.
- The output list of a `PointwiseForm` is a scalar at rank 0, the coefficients of the test slots at rank 1, and a row-major matrix at rank 2. Rank 2 uses test slots as rows and trial slots as columns.
- For each argument, list required value slots first in component order. Then list required gradient slots in component order and coordinate order within each component. The serialized fixture lists slots explicitly. A slot absent from the form does not need storage.
- The pointwise expression operates in physical coordinates. The runtime supplies physical gradients and applies the integration weight separately.

## Shared asymmetric fixture

The integrand is `2*v*p + 3*v*p.dx(0) - 5*v.dx(1)*p + 7*v.dx(0)*p.dx(1)`. The test and trial slot order is value, derivative in x and derivative in y. The matrix in row order is `[2, 3, 0, 0, 0, 7, -5, 0, 0]`. For test samples `[1, 2, 3]` and trial samples `[4, 5, 6]` the action has coefficients `[23, 42, -20]` and the contraction is 47. See [the fixture](../tests/fixtures/asymmetric.json).
