# Scalar callback evaluation contract

The internal Python entry points are in `dealii.spatial_function`. The
[public API](reference/python.md#spatial-functions) is available in every
valid dimension context independently of native registrations.

```python
from dealii.spatial_function import _evaluate_scalar_callback, _is_spatial_callback

# After dispatching UFL and discrete operands through their own paths:
if _is_spatial_callback(data):
    values = _evaluate_scalar_callback(data, physical_points, context=s)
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
- The evaluator copies input coordinates before user code runs. Retained
  vectors and batches are read-only NumPy snapshots with Python-managed
  storage. The original buffer needs to remain valid through the copy.
  The returned array owns a C-contiguous `float64` vector of shape `(n,)`.
  Every value is validated before the evaluator returns. It propagates
  the original user exception on callback failure.
- A caller that owns a DoF layout supplies mapped coordinates in the same
  order as its scatter indices and revalidates the layout after the call.
  Publish boundary data or constraints only after that revalidation.
