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
with nonzero Dirichlet data and hanging-node constraints for Q1 and Q2.
Both explicitly selected backends, `gmres` and `umfpack`, check the assembled
residual, every reconstructed nodal value, singular failure, exact preservation
of the accepted solution and closed constraints, and reuse after failure.
Unknown backend rejection also preserves the supplied vector. Separate fixtures
check GMRES on nonsymmetric systems, zero and scaled right-hand sides, and
failure during non-finite constraint reconstruction for both backends.

The second native executable compiles the solver's unavailable-UMFPACK branch
by undefining its configuration macro in the test translation unit only.
It checks actionable guidance and confirms that GMRES remains usable without
automatic fallback. This does not replace testing against a deal.II installation
built without UMFPACK; it leaves the selected installation untouched.

The focused Python test requires both distributions installed in `.venv`.
It checks the unchanged default UMFPACK selection and explicit GMRES through
`d.solve`, Q1/Q2 affine reproduction, and unknown-backend preservation of the
field and its generation. Hanging nodes and singular failures are covered
natively, where their fixtures can be constructed directly.

See the [solver contract](../../docs/contracts.md#4-numerical-runtime) for
GMRES tolerances and report semantics.
