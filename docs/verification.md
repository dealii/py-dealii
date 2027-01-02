# Verification plan

[Plan](plan.md) · [Contracts](contracts.md) · [Work packages](work-packages.md)

## Run contributor checks

Run these commands from the checkout with pytest installed. The compiler-only
selection needs the standalone compiler and its Python dependencies. Native
cases need CMake, CTest, a C++ compiler and a compatible deal.II installation.
The runtime and tutorial comparisons also need the installed py-dealii wheel
and the dependencies for the selected example. Building the runtime tests or
the binding probes requires nanobind and, for the pybind11 probe, pybind11.
Set `deal.II_DIR` through a
CMake argument when the SDK is outside the default CMake search path.

```sh
# One compiler unit or the compiler-only suite.
python -m pytest -q tests/forms/test_lowering.py::test_asymmetric_and_rectangular_blocks
python -m pytest -q tests/fixtures tests/forms tests/jit

# List native node IDs without CMake, deal.II or the runtime package.
python -m pytest --collect-only -q tests/native_cases.py

# One native assembly case and one installed tutorial reference.
python -m pytest -q 'tests/native_cases.py::test_native[assembly_scalar_cell]' \
  --native-cmake-arg="-Ddeal.II_DIR=/path/to/deal.II/cmake"
python -m pytest -q 'tests/native_cases.py::test_native[reference_step6_runtime]' \
  --native-cmake-arg="-Ddeal.II_DIR=/path/to/deal.II/cmake"

# Installed Python suite, including the hyperelastic acceptance case.
python -m pytest -q tests examples/hyperelastic/test_acceptance.py

# The same installed suite plus all native adapters.
python -m pytest -q tests examples/hyperelastic/test_acceptance.py tests/native_cases.py
```

The native adapter is selected explicitly. It builds the union of targets for
the chosen cases once per suite and runs the exact CTest registration for each
case. Builds default to `build/pytest-native/<suite>`. Use
`--native-build-root` to separate SDKs or toolchains, or
`--native-build-dir reference=/path/to/build/reference` to reuse an existing
CMake directory for the same source and toolchain. Configuration and building
are incremental. Use separate trees when running different configurations
concurrently. Use `--native-build-timeout` and `--native-test-timeout` to change
the default 1800- and 180-second limits.

Pass `-rP` to see captured successful runs. Failed commands show the working
directory, copyable command, exit status, duration, stdout and stderr. The
adapter fails on missing dependencies, a missing executable, an empty
selection or a timeout. An explicit CTest skip for the optional local Step-1
reference can be honored with `--native-allow-optional-skip`. Required CI
should leave that option unset.

CTest remains available directly. For example, after configuring and building
the `tests/reference` project, run:

```sh
ctest --test-dir build/pytest-native/reference --no-tests=error \
  -R '^reference_step6_runtime$' --output-on-failure
```

### Test ownership and reporting

| Existing checks | Pytest route |
| --- | --- |
| Compiler pointwise, lowering, and generated-kernel tests | `tests/fixtures`, `tests/forms` and `tests/jit` |
| Installed runtime, bindings, numerical integrations and hyperelastic acceptance | The normal `tests` collection and `examples/hyperelastic/test_acceptance.py` |
| Native assembly, action, linear, runtime and reference CTest cases | Individually selectable in `tests/native_cases.py` |
| Generated-header and conditional consumers, and both binding-probe configurations | The same native adapter, with separate CMake suites |
| `reference_oracles` CTest wrapper | Direct Python collection of `tests/reference/test_oracles.py`, once |
| Notebook, Docker download and CI-selection unittest runners | Select `scripts/tests`, `docker/test_notebook_downloads.py` or `.github/test_tutorial_ci.py` explicitly with their own prerequisites |
| Time-series renderer, rank-zero MPI output and Pages playback | Run `scripts.tests.test_notebook_series`, the two-rank case in `scripts.tests.test_notebook_mpi`, and `npm run test:preview --prefix site` |

The invocation path is pytest → CMake/CTest → native executable or its
existing Python reference driver. The adapter leaves CI workflow selection to
the workflow owner. Collecting its module does not configure or build anything.
The independent Step-7 C++ reference also remains directly buildable through
`tests/reference/step7`. Its checked Python lesson comparison is in the
installed integration suite.

Independent reference authors can use `scripts.native_test.run_process` for
a command that returns structured data on stdout. Its process record has
`command`, `cwd`, `status`, `returncode`, `duration_seconds`, `stdout`
and `stderr`, and exposes a copyable `reproducer`. The process status is
`passed`, `failed`, `timeout` or `unavailable`. Keep the parsed measurements
and numerical acceptance criteria in the reference code. The CTest adapter
also records `native_status`, `native_returncode`, `native_duration_seconds`
and `native_reproducer` as pytest item properties.

The sections below describe the numerical acceptance plan.

## Evidence format

The Numerical verification pages and the dashboard share the
[versioned evidence schema](../scripts/verification-evidence.schema.json).
One document records one GitHub Actions run attempt, commit and selection
scope. Every case and measurement identifies its environment and source
job. A dependency image digest is required when the environment comes
from a pinned image. Use `null` for installations without a container.

Build the producer in a small Python environment with
`python -m pip install jsonschema==4.26.0`. It reads existing evidence
artifacts and does not import either py-dealii package.

```sh
python scripts/verification_evidence.py --output evidence.json junit \
  --metadata scripts/fixtures/verification-evidence/context.json \
  --junit scripts/fixtures/verification-evidence/report.xml
python scripts/verification_evidence.py validate evidence.json
```

The [example context](../scripts/fixtures/verification-evidence/context.json)
contains the intended case inventory. JUnit case IDs are
`classname::name`, including parametrizations. Add a case with
`"selected": false` when the suite intentionally deselects it. A selected
case with no result is missing, cancelled or timed out according to the
recorded job outcome. Capture a JUnit report via
`pytest --junitxml=report.xml -o junit_duration_report=call`. The native
adapters report CTest execution time and the first build invocation's
time separately. An absent build or execution duration remains null.

The `step7` command reads the Python convergence output and the pinned
independent C++ [reference](../tests/reference/step7/v9.8.0.json).
It emits one quantity sequence per study and error norm, with the
comparison tolerance on each sample. Use the same metadata context and
supply `--case-id`, `--actual` and `--reference`. The `code` command accepts
a separate instrumented metrics array with `language`, `tool`, `kind`,
`covered`, `total` and `revision`. It attaches that evidence to the job
without deriving coverage from pytest or CTest counts.

Use `merge` on fragments from the same run attempt and selection. Reports
from a retry describe a new attempt. A full baseline requires its own
complete case inventory. Executed means the runner recorded an execution
attempt. Eligible excludes deselected cases and includes selected cases
that were skipped or never reported. The measurement summary distinguishes
received quantities from expected quantities and names the missing ones.
Code coverage is an independent list of instrumented counts.

### Instrumented code coverage

The [Code coverage workflow](https://github.com/dealii/py-dealii/actions/workflows/coverage.yml)
runs independent Python and C++ jobs. On main it runs the installed-wheel
suite and the native runtime CTest suite. Pull requests run a smaller pilot
covering assembly, discretization, output, forms and native quadrature,
plus Python test files mapped by the PR runtime planner.
Each job reports the selected workload, tool, dependency image digest,
revision, build and execution times, and covered and eligible line counts.
The required PR and Pages checks run independently of coverage.

Python coverage includes both installed packages, including eligible lines
in modules the tests never import. C++ coverage combines the line counters
from the instrumented installed extension and CTest in the same GCC build.
A line covered by either suite counts once. The reports exclude tests,
examples, third-party code and generated JIT sources.

Open the workflow summary for changed-line counts and the source artifact
for per-file uncovered lines. A base comparison requires an instrumented
report from the latest attempt for the PR candidate's exact main parent
and matching tools and image. The artifact includes machine-readable
measurement, evidence, and badge data with the run and attempt IDs.
An unavailable measurement has an explicit error and carries no percentage.
No minimum coverage or coverage delta is enforced.

## Binding selection and Python object tests

The [completed comparison](../runtime/cpp/discretization/README.md) records the equivalent probe extensions and their build results. The runtime uses nanobind. Keep the tests for construction, deletion, garbage collection and retention of a handler after dropping Python references to its dependencies.

For the native extension, compare convenience and native construction of the same space. Form a residual and tangent once, call `u.assign(u_new)` and compare against freshly constructed forms at the new values. Repeat through controlled vector writes. Confirm that stale samples are discarded and the same kernel is reused. Reject incompatible assignments without changing the state.

## M1 — Verify the compiler independently

Use fixed input arrays, then seeded nonsymmetric gradients and directions. Compare pointwise values in double precision using an initial absolute plus relative tolerance of 2 × 10⁻¹³ for well-scaled fixtures. Record the input, expected and actual output and the first mismatching slot. Revisit tolerances for ill-conditioned tests with a numerical justification.

| Case | Expected result or failure |
| --- | --- |
| Constant density, source, mass and diffusion | Correct rank, slot shapes, scalar coefficient, mass factor and gradient identity |
| [Asymmetric form](contracts.md) | Matrix with distinct cross terms, action [23, 42, −20], contraction 47. Transposition must fail |
| Different slot counts | For v ∂ₓp with both trial gradient components retained, the sole test row is [1, 0] |
| Coefficients and constants | Swap two unequal coefficient fields and check operand order. Change a constant in place and verify that outputs change without recompiling |
| Exterior facets | Compare mixed and facet-only scalar forms to a Gaussian normal derivative and Robin factors with rotated normals. Check additive global and tagged groups, ID zero, binding order and facet cache layouts |
| Interior facets | Compare both load sides and all four matrix blocks of diffusion and upwind fluxes against independent references. Exercise swapped orientations and lazy zero-speed evaluation. |
| Unsupported input | Reject unsupported selectors and unqualified discontinuous traces, a second domain, an unsupported element and nonlinear use of a test argument with a useful diagnostic |
| Artifact lifecycle | Concurrent cache miss, corrupted manifest, compile failure followed by retry, incompatible target, and safe use after the originating Python scope exits |

Install the compiler package alone with no deal.II or runtime bindings on the search path. Generate a header without invoking a compiler. Then compile a standalone `double` consumer and compare it with scalar and batched JIT calls. In a separate deal.II consumer instantiate the same header with `dealii::VectorizedArray<double>`. Compare active lanes individually. Include invalid inputs in masked lanes and a failing active lane. Check that the full tangent applied to a direction agrees with the directly generated action.

For every rank, compare the emitted expression with direct numerical substitution in UFL. Also use analytic references independent of UFL for the asymmetric and material tests. Include generated-source inspection to confirm that basis indices and integration weights remain in the runtime.

## M2 — Verify assembly and the linear solve

1. On a single affine unit square, the Q1 mass entries are 1/9 on the diagonal, 1/18 for adjacent vertices and 1/36 for opposite vertices. Identify vertices by coordinates. Test the Laplace null mode on the unconstrained cell. Integrate the constant one on a scaled rectangle to detect missing or duplicated weights.
2. On a distorted convex quadrilateral compare against separate, direct C++ FEValues loops at the same quadrature points. Also use a nonsymmetric advection term. Compare local results before scatter and global results after matching DoF numbering.
3. On the unit square prescribe the affine function 1 + x + 2y on the boundary and solve the homogeneous Laplace equation. Check the exact nodal solution, symmetry of the free operator and the residual on free DoFs. For deliberately wrong lifting the test must fail.
4. Use the manufactured solution u = 1 + sin(πx) sin(πy), with f = 2π² sin(πx) sin(πy) and boundary data 1. Run Q1 and Q2 on 8, 16, 32 and 64 cells per axis. Use independent error quadrature and raise its order to check stability. Report the last two log₂ error ratios. Target orders k+1 in L² and k in the H¹ seminorm, initially allowing 0.2 below the expected asymptotic rates. Check the algebraic residual against the discretization error. For iterative alternatives, tighten the tolerance until the slopes stabilize.
5. Check the automatic rule for polynomial mass and stiffness on affine cells against a higher-order rule. Verify the documented fallback on a distorted cell and a nonpolynomial integrand. Pass `quadrature=d.QGauss(n)` to both assembly and solve and check the actual rule used.
6. Verify boundary IDs 0 and 1 on the explicitly marked example mesh and all faces with `"on_boundary"`. Compare raw assembly with joint assembly. Check full matrix and vector sizes, the independent free-space lifting and constraint distribution. Include a mesh with a hanging node generated by the test fixture.
7. Verify the UMFPACK reference path and the error when UMFPACK is unavailable and no alternative is requested. Check that a successful solve updates the supplied object and returns a populated `SolveReport`.

For assembly comparisons on small well-scaled fixtures, start with a relative norm error below 10⁻¹¹ using max(1, reference norm) as denominator. Record the free residual, boundary violation and solver tolerance separately.

## M3 — Verify both variations and Newton

For the [proposed energy](plan.md), write J = det F > 0 and H for a directional gradient. A separate reference uses

$$
P = \mu F + (\lambda \log J - \mu) F^{-T},
$$

$$
DP[H] = \mu H + \lambda (F^{-T} : H) F^{-T}
        - (\lambda \log J - \mu) F^{-T} H^T F^{-T}.
$$

At the identity the energy and first stress vanish. Test a rigid rotation, uniaxial stretch, simple shear and general positive-determinant gradients. Compare the first variation against P contracted with a test gradient and the second against DP[H] contracted with the same gradient. Include a distinct trial gradient to reveal index permutations. Run pointwise tests in two and three dimensions before claiming any 3D runtime support.

For two independent homogeneous increments h and z, use the same quadrature for energy, residual and tangent throughout each test.

- Check that the absolute remainder in Π(u + εh) − Π(u) − ε R(u)[h] decreases quadratically over a range of step sizes.
- Compare the centered difference of the residual at u ± εh with K(u)h. Sweep ε from 10⁻¹ to 10⁻⁷ for normalized directions, discard inadmissible states and report the truncation and roundoff regimes. Check hᵀKz = zᵀKh on free DoFs.
- Prescribe an admissible affine displacement on the entire boundary for a patch test. Then run the left/right displacement example with free top and bottom. Compare automatic and supplied tangents at the same initial state. Record residual history, accepted step lengths, minimum sampled J and boundary mismatch.
- Exercise a trial update with J ≤ 0. Verify rejection before taking a logarithm and preservation of the accepted state. Also force an admissible step with insufficient residual decrease. Check the recorded step lengths and residuals after backtracking. Exhaust the backtracking budget and verify that the exception contains a failed report with a termination reason and that the caller retains the last accepted field. Increase quadrature order until selected energies and reactions stabilize.

## M4 — Three independent operator paths

Compare the assembled matrix product, FEValues integration of the directional UFL form, and MatrixFree evaluation of that form. Fix the mesh, mapping, element, point order, weights, constraints, state and direction. Compare on free DoFs. Start with a constant direction where admissible, then seeded random directions. Cover scalar and vector fields, a distorted mesh and a cell count that leaves inactive SIMD lanes.

Use the M2 norm criterion as a starting point. Repeat after changing the state and a material constant. Confirm that the action path can run without allocating a global sparse matrix. For both FEValues and MatrixFree, compare scalar and batched calls at the same accuracy. Separate preparation and packing, dispatch, kernel evaluation, contraction and scatter where measurable.

## M5 — Reproducibility and support

- Start on Linux with GCC 12.3, Python 3.11 as the minimum and `fenics-ufl==2026.3.0`. Pin a deal.II 9.8.x patch release for changes and test a recorded development revision on a schedule. Record exact versions and add newer Python versions to the support table as tested. Test with the historical Python bindings disabled. Add a separate coexistence check when available.
- Run the pure symbolic tests independently of the native build. Test `pip install .` separately in each package directory. Install the runtime with the matching compiler distribution available and execute both examples outside the source tree. Check diagnostics for a missing JIT compiler and a mismatched runtime.
- For performance studies record hardware, compiler, flags, package versions, cell count, degree, quadrature and thread count. Separate first compilation, warm cache load, repeated assembly and repeated application. Compare with a direct deal.II reference at matching numerical accuracy. Report repeated timings and variability before setting any performance threshold.
- Publish a support table distinguishing tested combinations, skipped configurations and future targets. Review dependency licensing, project licensing and distribution of native libraries before a first release.

## Nightly and release verification

Full verification runs at 03:17 UTC every night on upstream `main`. The
same workflow can be dispatched for a release candidate or for investigation.
It runs the standalone compiler, installed runtime, native/JIT checks,
notebook conversion and execution, dependency and notebook image builds,
and documentation preview. Image checks cover Linux amd64 and arm64. The
offline runtime and the full adaptive Step-6 and Step-7 reference checks
use the pinned Linux amd64 deal.II 9.8.0 environment. The Step-7 comparison
reads the approved fixture directly from the candidate commit.

For a manual release, dispatch the test-only workflow for the exact tag or
branch that will be published, then pass the successful run ID to preflight.

```bash
candidate=$(git rev-parse --verify "${ref}^{commit}")
gh workflow run full-verification.yml -R dealii/py-dealii --ref "$ref" -f expected_sha="$candidate"
gh run list -R dealii/py-dealii -w full-verification.yml -c "$candidate"
gh run watch -R dealii/py-dealii "$run_id" --exit-status
python3 scripts/full_verification.py preflight "$candidate" "$run_id"
```

A missed scheduled run can be replaced by a manual dispatch at the same
commit. For reruns, rerun all jobs so that the required outputs use the
same attempt number. When a branch or tag moves, resolve it again and run
the preflight for the new commit before publishing. Failed, skipped,
cancelled, pending and partial runs do not satisfy preflight. If the
evidence artifacts expired, run the suite again before releasing. This suite
requires the installed native bridge (including 1D and 3D), C++ JIT, Gmsh,
PyVista and CTest. Full verification also stages a pinned pandas wheel to
exercise DataFrame conversion in the offline container. Local runs can report
unavailable capabilities as skips.

The run summary links to the Actions jobs and their logs. Download
`full-verification-<attempt>` for the job outcomes and normalized runtime
evidence, and `full-runtime-<attempt>` for the runtime manifest, JUnit
report, toolchain details and numerical traces. The workflow can upload
test artifacts with read-only repository and package access.

The installed-runtime job records command timings in `runtime-timing.jsonl`
alongside the full-runtime report, or in the `runtime-timing-<attempt>`
artifact for regular runs. Each record identifies the candidate tree, run and
attempt, phase, duration and exit code. The phases distinguish setup, wheel and
native build commands, and test execution. Builds shared by several tests are
measured once. Test commands can still include JIT or other setup internal to
the test process.

When a pull request supplies an advisory selection plan,
`focused-runtime.json` records the selectors, trial outcome, wall time
for the entire focused invocation and full-suite exit code. This invocation
can include native setup or a build if reusable outputs are absent. A skipped trial retains its reason and has
no duration. Compare the focused duration with the full job's recorded phases
on the same attempt. The focused result remains advisory.
