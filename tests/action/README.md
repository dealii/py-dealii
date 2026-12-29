# Serial directional actions

`runtime/cpp/action/scalar_action.h` uses P07's `ScalarFormLayout`, slot sampling
and update flags. It adds two header-only entry points:

- `apply_scalar_cell(values, layout, local_direction, evaluate, scratch)` samples
  the direction in the ordered trial slots. `evaluate(q, direction_slots, out)`
  writes one coefficient per ordered test slot and returns a status. Outputs are
  the directional form, not a row-major tangent. Each point is called once.
- `apply_scalar_action(dofs, mapping, quadrature, state_constraints, layout,
  coefficient_flags, prepare_cell, evaluate, source, destination)` traverses a
  serial scalar DoFHandler. The preparation callback has P07's signature and can
  sample the current state/coefficient fields separately from the direction.

Supply exactly the mapping and quadrature used for assembly. No automatic
quadrature policy is introduced here. The rank-two layout records the test and
trial slots, which may have different lengths. No local or global matrix is
constructed by either action entry point.

Closed state constraints may contain nonzero prescribed values. The action
copies the constraints, removes their inhomogeneities, injects the source's free
entries through the resulting homogeneous constraints, and scatters with their
transpose. Thus free destination entries represent `C^T A C source`; constrained
entries are zero. This deliberately does not reproduce assembly's artificial
constrained-row diagonal or its right-hand-side lifting. Constrained source
entries are ignored, source/destination aliasing is supported, and the original
constraints are preserved. Discard output if a callback throws or returns a
nonzero status. Callbacks must overwrite all declared output slots.

Build independently of Python bindings, using an available deal.II development
build-tree config or complete installation:

```sh
cmake -S tests/action -B build/action \
  -Ddeal.II_DIR="$PY_DEALII_DEAL_II_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER_LAUNCHER="$(command -v ccache)" \
  -DCMAKE_CXX_FLAGS="-ffile-prefix-map=$PWD=/py-dealii/source -fdebug-prefix-map=$PWD/build/action=/py-dealii/build -fmacro-prefix-map=$PWD=/py-dealii/source"
CCACHE_BASEDIR="$PWD" cmake --build build/action --parallel 6 --verbose
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  ctest --test-dir build/action --output-on-failure -V
```

`runtime/cpp/action/matrix_free_action.h` adds
`MatrixFreeScalarAction<dim>`. Construct it with the DoFHandler, mapping,
**one-dimensional** quadrature (its tensor product must match the FEValues
rule), closed state constraints, scalar layout and coefficient update flags.
The constructor retains reusable MatrixFree geometry and homogeneous constraint
data; the mesh, mapping and DoFHandler must outlive the object. Reconstruct it
after structural changes. `apply(source, destination, prepare, evaluate)` uses
actual deal.II `FEEvaluation::gather_evaluate`, `submit_value`,
`submit_gradient` and `integrate_scatter`. Mapping and weights belong entirely
to FEEvaluation. No global sparse matrix is constructed.

The native callable interface is deliberately independent of a kernel loader:

- `prepare(evaluation, batch, active_lanes)` runs once per batch. For separate
  state sampling, create a second `Evaluation` on `action.data()` and use
  `read_dof_values_plain` on an already constraint-distributed physical state,
  then `evaluate`; the action's gather is exclusively for the homogeneous
  direction. Resample mutable coefficients on every application.
- `evaluate(q, direction_slots, output_slots, active_lanes)` runs once per
  quadrature point per batch. Direction and output entries are
  `VectorizedArray<double>` in declared slot order. Return zero on success or a
  nonzero status to stop with batch/point context. Overwrite every output slot.
  This is the boundary for a future compiled-kernel adapter, not an implemented
  compiler ABI binding.

Direction padding repeats the first active lane. Callbacks must sanitize their
own inactive state/coordinate inputs before nonlinear evaluation; they may use
`active_lanes` for masked scalar dispatch. Inactive outputs are zeroed before
integration. Exceptions/status failures propagate and the caller must discard
the destination. Aliasing, ignored constrained source entries, zero constrained
destination entries, and the `C^T A C` contract match FEValues.

`MatrixFreeVectorAction<dim, n_components>` uses the same implementation with
P07 `CellFormLayout` component/axis slots and accepts repeated FE_Q systems.
The vector test uses two components with deliberately permuted slots. It
compares vector diffusion and a nonsymmetric coupled operator against direct
FEValues integration and assembled `assemble_cell` matrices, with Q1/Q2,
hanging nodes, nonzero boundary state, partial SIMD batches and aliasing.
A separate FEEvaluation reads the constrained physical state with
`read_dof_values_plain`; changing both that state and a material scale between
applications is checked against freshly sampled references. This is a linear
directional operator with state-dependent coefficients, not a hyperelastic
tangent comparison. There is no separate public vector FEValues action wrapper.

The MatrixFree implementation explicitly accepts serial scalar FE_Q elements
and vector systems consisting of copies of one FE_Q element.
Unsupported elements are rejected. Scalar callers can explicitly invoke
`apply_scalar_action` with the FEValues callbacks. There is no automatic backend
switch. Quadrature is supplied explicitly, without an automatic policy.

The native test covers Q1 and Q2 on a distorted, locally refined mesh with
hanging nodes and nonzero Dirichlet data on numeric tags 0 and 1. It compares
seeded directions from FEValues and MatrixFree against P07's assembled matrix
on free DoFs and an independent FEValues weak-action loop followed by
independently constructed constraint columns. The problems are
constant-coefficient Poisson, coordinate-dependent diffusion,
the shared nonsymmetric fixture, and rectangular test/trial slot lists.
The fixture explicitly distinguishes a transposed matrix product. Both actions
run before the reference sparse matrix is constructed. Fifteen active cells
force a non-multiple SIMD batch on the tested four-lane configuration; the test
asserts a partial batch and poisons inactive output lanes with NaNs. Additional
checks cover callback order/count, status failures, invalid layouts, aliasing,
homogeneous increment linearity, and resampling after a coefficient change. Comparisons use
`1e-11 * max(1, abs(reference))` per entry (or the same absolute tolerance for
zero norm checks).

This is the P10 native scalar and vector MatrixFree deliverable, with the
existing scalar FEValues action retained. Timings, generated UFL directional
kernel binding, nonlinear tangent comparisons, Python exposure, and shared build
registration remain integration work. The callbacks in these tests are explicit
native directional expressions; this does not establish M4 completion or
production JIT integration.
