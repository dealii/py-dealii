# Serial solve tests

Build and run against an existing deal.II build or installation. Use a
worktree-local build directory and at most six build jobs.

```sh
cmake -S tests/linear -B build/linear -Ddeal.II_DIR=/path/to/deal.II \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
cmake --build build/linear -j6
ctest --test-dir build/linear --output-on-failure -V
.venv/bin/python -m pytest -q tests/linear/test_public_solve.py
```

The native tests solve the exact affine Poisson problem `u = 1 + x + 2y`
with nonzero Dirichlet data for Q1 and Q2 on uniform and hanging-node grids.
They compare each CG preconditioner against a direct deal.II `SolverCG` call
using both tutorial (`1e-6`) and tight (`1e-12`) relative tolerances. The
checks compare the iteration count, monitored residual, algebraic residual,
reconstructed free residual and solution. The step-3 square and lifted step-4
cube use independent FEValues assembly and MatrixTools boundary elimination.
The ordinary executable compares with UMFPACK. The no-UMFPACK executable
compiles the unavailable-backend branch by undefining the feature macro in
the test translation unit and compares with an iterative reference.

Other native cases cover nonsymmetric GMRES, zero and scaled right-hand
sides, singular failures, non-finite reconstruction, preservation of closed
constraints and reuse after failure.

With both Python distributions installed, run the focused integration tests.

```sh
.venv/bin/python -m pytest -q tests/linear tests/integration/test_cg_solve.py
```

These tests exercise identical CG options through the Python cell builder
and variational solve, compare with the raw projected free residual, and
cover zero RHS, invalid controls, unsuitable matrices and the iteration
limit. They also check the existing UMFPACK and GMRES paths.

See the [solver reference](../../docs/reference/python.md#solves-and-reports)
for tolerances and report fields.
