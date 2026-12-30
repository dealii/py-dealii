# Scalar callback evaluation contract

The internal Python entry points are in `dealii.spatial_function`. The
[public API](reference/python.md#spatial-functions) is available in every
valid dimension context independently of native registrations.

```python
from dealii.spatial_function import _evaluate_scalar_callback, _is_spatial_callback

# After dispatching UFL and discrete operands through their own paths:
if _is_spatial_callback(data):
    values = _evaluate_scalar_callback(data, physical_points, context=s)

# Consumers that require physical derivatives request each operation separately.
gradients = _evaluate_scalar_callback(exact, physical_points, context=s, operation="gradient")
hessians = _evaluate_scalar_callback(exact, physical_points, context=s, operation="hessian")
```

- `s` is the receiving `Dimensions(dim, spacedim)`. The input contains one
  physical point per row in an array of shape `(n, spacedim)`. A
  `SpatialFunction` instance or a `vectorized` adapter must have the same
  `(dim, spacedim)` pair. An ordinary callable can be used in any pair.
- The evaluator calls a plain callable once per point with a vector of
  shape `(spacedim,)`. It calls an explicit batch function once with the
  entire array, or a spatial function's `value_list` once for component
  zero. On an empty selection the batch methods receive shape
  `(0, spacedim)` and the point path makes zero calls.
- The default operation is `"value"`. For `"gradient"` or `"hessian"`, pass
  a contextual `SpatialFunction`. The evaluator calls the corresponding list
  method once with component zero. The shapes are `(n, spacedim)` for the
  gradient and `(n, spacedim, spacedim)` for the Hessian. A missing operation
  raises `NotImplementedError` identifying the derivative.
- The evaluator copies input coordinates before user code runs. Retained
  vectors and batches are read-only NumPy snapshots with Python-managed
  storage. The original buffer needs to remain valid through the copy.
  The returned array owns C-contiguous `float64` storage, with shape
  `(n,)` for values. Every result is validated before the evaluator returns. It propagates
  the original user exception on callback failure.
- A caller that owns a DoF layout supplies mapped coordinates in the same
  order as its scatter indices and revalidates the layout after the call.
  Publish boundary data or constraints only after that revalidation.

`s.SpatialFunction.from_ufl(expression)` supplies the same scalar callback
protocol. Pass its result to `_evaluate_scalar_callback` with the receiving
dimension context and the operation needed by the integration. Each list
method passes a checked, sample-major batch to its native pointwise kernel.
The adapter compiles or loads kernels separately for values, gradients and
Hessians, retains their owning libraries and snapshots any bound constants
before evaluation. A batch failure raises before returning any result.
