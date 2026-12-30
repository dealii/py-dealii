# First-release verification status

This record covers the planned **2D serial** configuration, checked on
2026-12-29 against [base revision `b96be16`](https://github.com/dealii/py-dealii/tree/b96be16cd9d3025f28c9fe4a485965eab3f03c6c). Results describe that revision and those environments.
This record accompanies the [verification plan](verification.md). The older planning documents
contain proposed work; the runnable tutorials document the exercised APIs.

## Tested configurations

Both distributions are `0.0.1.dev0`; UFL is pinned to `2026.3.0` and the
runtime uses nanobind `2.13.0`. NumPy was `2.4.6` on development and `2.6.0`
on stable. Builds use Release mode,
ccache, normalized source/build paths and at most six jobs. No dependency
installation was modified.

| Configuration | Evidence and limits |
| --- | --- |
| Development: deal.II `9.9.0-pre`, revision `5d7a2dad39c1a3b6afcf1d02d95af1e15dc9d657`; GCC 12.3.0; CPython 3.11.6; Linux x86-64 | Both packages built and installed in a fresh worktree venv. Q2 16 × 16 and Q1 4 × 4 hyperelastic examples passed outside the source tree, with automatic and explicit Jacobians. All 57 selected nonlinear, assembly and scalar-action tests passed. The native extension resolved `libdeal_II.so.9.9.0-pre`. |
| Stable: deal.II `9.8.0`, official Noble-derived image; GCC 13.3.0; CPython 3.12.3; Linux x86-64 | Both packages rebuilt from this worktree into a separate container venv. Q2 16 × 16 and Q1 4 × 4 examples passed outside the source tree, with both Jacobians. All 57 selected tests passed. The native extension resolved `libdeal_II.so.9.8.0`. These results apply to the AMD64 image. |
| ARM64, other Python/compiler combinations, newer stable releases | Not exercised in this work item. Image workflow coverage is separate from these local checks. |

## Observed build procedure

Follow the [installation commands](tutorials/poisson.md#install-the-two-distributions) with the selected Python, deal.II CMake package and recorded C++ compiler. Install `./compiler` first and build `./runtime` against that environment. Check the installed dependencies and the native extension's linked deal.II library.

The development run used `scikit-build-core==1.2.1`, CMake `3.22.6`, Ninja
`1.13.2`, and `BUILD_TESTING=OFF` for the installed wheel. It selected the
**build-tree** deal.II package, which supplies the generated headers and built
libraries. The earlier tutorial records a file-set export failure with newer
CMake on this development package; the successful build here confirms the
3.22.6 route, without retesting that failure. CMake configuration and verbose
compiler output verified the ccache launcher and file/debug/macro prefix maps.
The inherited deal.II options included `-march=znver3`, `-mtune=znver3`, and
Release optimization; this is a local native build, not a portable wheel.

The stable container build used CMake `4.5.2`, Ninja `1.13.2`,
`scikit-build-core==1.2.1`, a separate venv under the worktree build directory,
and the preinstalled stable deal.II package. Verbose commands again verified
ccache and source/build prefix maps. The source mount was read-only; only the
worktree build directory was writable. The image was reused without rebuilding
or changing it. It derives from the pinned official 9.8.0 Noble base in
`docker/Dockerfile`; its exact local image ID is in the private handoff.

Two initial setup failures were corrected before validation: a runtime install
was started before build dependencies finished installing, and setuptools could
not update compiler egg metadata on the container's read-only source mount.
The former was retried after dependency installation; the latter was resolved
by building the pure Python package from a temporary copy under the worktree's
ignored build directory. Neither required a change to packaging or a shared
installation. Private logs preserve the successful commands and environment.

## Hyperelastic evidence

The [hyperelastic tutorial](tutorials/hyperelastic.md) explains the material,
prescribed left/right displacement, free top/bottom boundaries and independent
acceptance criteria. For the development build with QGauss(6), QGauss(8)
verification and zero initial coefficients:

| Case | DoFs | Newton updates | Initial → final energy | Final free residual | Refined stress residual |
| --- | ---: | ---: | --- | ---: | ---: |
| Q2, 16 × 16 | 2178 | 7 | `0.168691739 → 0.00613558564643` | `1.12e-15` | `1.87e-13` |
| Q1, 4 × 4 | 50 | 4 | `0.0259856834 → 0.00621559866758` | `3.60e-16` | `3.77e-16` |

The stable Q2 run also took seven updates, ending at energy
`0.00613558564643`, free residual `1.07e-15` and refined stress residual
`1.87e-13`. Stable Q1 took four updates and ended at energy
`0.00621559866758` with free residual `2.19e-16`.

Both Jacobian choices gave identical vectors in these runs; boundary mismatch
was zero. All accepted step lengths were one. Energy decreased up to floating
point roundoff and residuals decreased strictly. The Q2 energy finite-difference
error was `6.10e-11`; its refined energy difference was `1.30e-17`.

The initial QGauss(4) Q2 run failed the independent refined residual criterion:
`2.51e-8` exceeded `2e-8`, despite solver convergence. Increasing the solve rule
to six points per direction resolved the failure. This is why the example's
default is more conservative than the nonpolynomial fallback rule.

The selected regression command is:

```bash
.venv/bin/python -m pytest -q examples/hyperelastic/test_acceptance.py \
  tests/integration/test_hyperelastic_solve.py \
  tests/integration/test_hyperelastic_assembly.py \
  tests/integration/test_operator_action.py
```

The final development run reported `57 passed in 29.41s`; stable reported
`57 passed in 20.50s`. The 23 example-specific tests include an independent
check that perturbing a free DoF breaks the analytic stress equilibrium
criterion. An earlier stable run also passed with a pytest cache warning from
the read-only source mount; the final run directed that cache into the build
directory and passed without that warning.
Existing nonlinear tests cover typed inadmissible-state backtracking, preserved
last accepted states, a manufactured solution and separately assembled
variations. This example's successful full steps do not themselves exercise
backtracking failures. This is a selected regression set, not a full test run.

## Measured costs

The [timing protocol](tutorials/hyperelastic.md#initial-timing-protocol) and
[runnable timing script](../examples/hyperelastic/timing.py) collect raw repeated
samples for cold JIT artifacts, warm rebind, snapshot preparation, bound-form
assembly, and scalar FEValues/MatrixFree application. One initial five-sample
run was collected on an AMD EPYC 7763 CPU with one thread and fixed affinity.
The two action paths agreed with the assembled product to relative norms
`3.08e-16` and `3.41e-16`. Exact commands, flags, raw samples, medians, ranges
and local machine identifiers remain in the private review artifacts.

Cold means an empty application artifact cache with ccache enabled, not a
cold operating-system cache. Public action timings include setup and lookup;
assembly timings use a bound form. Comparing these numbers as isolated
integration kernels would be misleading. No speed threshold, acceleration
claim or direct handwritten deal.II performance comparison is made.

## Remaining release gaps and subsequent goals

The public runtime exercised here is serial, real-double, intrinsic 2D with
quadrilateral Q1 geometry, scalar Q1/Q2 and repeated FE_Q vector elements.
The public `d.apply` now supports scalar and vector Q1/Q2 fields. The vector tests compare an assembled hyperelastic tangent with FEValues and MatrixFree under identical quadrature and homogeneous increments. They also cover coefficient updates and partially filled SIMD batches.

MPI/distributed algebra, adaptive mesh refinement and solution transfer, and
3D runtime execution remain subsequent goals. Native hanging-node or 3D
pointwise tests are not evidence for those complete Python workflows. Facet
integrals, mixed spaces and portable native-library distribution also remain
outside this demonstration.

The example checks equilibrium and finite-difference variations at quadrature points. Positivity between quadrature points, mesh-convergence of reactions, and direct performance comparisons with handwritten deal.II residuals are separate investigations. A release decision also requires a licensing review and an agreed distribution policy for native libraries.

## Dimension capabilities

The [dimension context API](dimensions-contract.md) dispatches installed
operations by topological and spatial dimension. The module shorthand and
`Dimensions(2)` use the same `(2, 2)` registrations. `Dimensions(1)` and
`Dimensions(3)` enable interval and hexahedral discretization and assembled
linear solves, respectively. `Dimensions(1, 2)` and `Dimensions(1, 3)` enable
assembled linear solves on straight embedded intervals. `Dimensions(2, 3)`
enables an assembled surface path on quadrilateral patches and spheres. The two `(2, 2)` cell
families share a context.
UFL facet forms are deferred for all rows, and unsupported operations report
their dimension pair.

| Pair and reference cell | Grid and DoF layout | Field spaces | Public FEValues and facets | Standalone UFL and JIT for H¹ cell forms |
| --- | --- | --- | --- | --- |
| `(1, 1)` interval | Interval generation, endpoint IDs, global refinement and DoF support points tested | Scalar Q1/Q2 and singleton vector tested | Endpoint constraints tested. Public FEValues and point-face evaluation unavailable | Scalar values and physical derivatives tested |
| `(1, 2)` interval | Straight segment, endpoint IDs, refinement and two-coordinate support points tested | Scalar Q1/Q2 and default two-component Q1 tested | Arclength, tangential gradients and endpoint constraints tested. Public evaluators and normals deferred | Scalar values and ambient gradient slots tested |
| `(1, 3)` interval | Straight segment, endpoint IDs, refinement and three-coordinate support points tested | Scalar Q1/Q2 and default three-component Q1 tested | Arclength, tangential gradients and endpoint constraints tested. Public evaluators and normals deferred | Scalar and singleton-vector values and ambient gradient slots tested |
| `(2, 2)` quadrilateral | Tested through the module and context APIs | Scalar and one- or two-component Q1/Q2 tested | Adaptive step-6 and T5 planned | Tested |
| `(2, 2)` triangle | Geometry and explicit DoF layouts tested | Scalar Lagrange P1/P2 tested through the UFL runtime | T5 planned | P1/P2 physical slots tested |
| `(2, 3)` quadrilateral | Parallelogram and sphere generation, global refinement and three-coordinate DoF support points tested | Scalar Q1/Q2, default three-component and explicit two-component Q1 tested | Surface measure and tangential gradients tested through cell assembly. Public evaluators and normals deferred | Scalar values and ambient gradient slots tested for quadrilaterals and triangles |
| `(3, 3)` hexahedron | Cube and tensor grids, global refinement, all-level geometry and DoF traversal, boundary markers and nodal support points tested | Scalar Q1/Q2 and three-component Q1 tested | Public cell FEValues, physical gradients and snapshots tested. Native face measures and normals tested | Tested through the installed runtime |

| Pair and reference cell | Global cell assembly and constrained solve | FEValues and MatrixFree action | Nonlinear solve | Adaptive traversal, estimator, transfer and output |
| --- | --- | --- | --- | --- |
| `(1, 1)` interval | Scalar Q1/Q2 cell assembly and constrained solve tested, including inhomogeneous lifting. Singleton vector Q1 reaction–diffusion tested | Deferred | Deferred | Deferred |
| `(1, 2)` interval | Scalar Q1/Q2 diffusion and reaction–diffusion with endpoint lifting tested. Two-component Q1 mass assembly tested | Deferred | Deferred | Deferred |
| `(1, 3)` interval | Scalar Q1/Q2 diffusion and reaction–diffusion with endpoint lifting tested. Three-component Q1 mass assembly tested | Deferred | Deferred | Deferred |
| `(2, 2)` quadrilateral | Tested through the module and context APIs | Tested for scalar and one- or two-component fields | Tested for the intrinsic 2D hyperelastic path | Adaptive step-6 planned |
| `(2, 2)` triangle | Scalar P1/P2 cell assembly and constrained solve tested | FEValues supports scalar P1/P2 cell action. Native MatrixFree supports scalar P1/P2 cell action with simplex Gauss orders 1–4. See [triangle action verification](#triangle-action-verification). | Deferred | [Local refinement, face and subface traversal, hanging constraints, Kelly and P1/P2 transfer](triangle-amr.md). Coarsening deferred |
| `(2, 3)` quadrilateral | Scalar cell assembly, constrained planar solve and closed-sphere reaction–diffusion convergence tested. Two- and three-component Q1 mass assembly tested | Deferred | Deferred | Deferred |
| `(3, 3)` hexahedron | Scalar Q1 convergence and Q2 polynomial reproduction tested. Three-component Q1 mass assembly tested. Manual constrained Q1 assembly and solve match the independent [Step-4 reference](../tests/reference/README.md) | Cell FEValues available for manual integration. Operator actions deferred | Deferred | Global refinement and all-level traversal tested |

D1–D8 refer to the [Dimensions tracker](https://github.com/dealii/py-dealii/issues/35).
T1–T7 refer to the [Triangulation and GridGenerator tracker](https://github.com/dealii/py-dealii/issues/48).

### Triangle action verification

The [operator action tests](../tests/integration/test_operator_action.py)
compare FEValues directional integration and native MatrixFree independently
against the assembled product on free DoFs. They exercise P1 and P2 with the
default linear simplex mapping, nonzero Dirichlet data, a spatially varying
nonsymmetric form, and updated field and constant coefficients. The comparisons
use absolute and relative tolerances of `1e-11`, with exactly zero constrained
entries.

The [standalone C++ check](../tests/action/triangle_action.cc) compares
MatrixFree and FEValues physical points, JxW, basis values and gradients with
the same `QGaussSimplex<2>` and `MappingFE<2>`. It checks affine constraint
gather and scatter against a separately assembled matrix, including partially
filled batches on SIMD builds. Both checks run in the
[deal.II 9.8.0 runtime workflow](../.github/workflows/runtime.yml). This
coverage is for serial scalar cell actions. Facet forms are rejected, and
triangle vector spaces and distributed actions are outside this coverage.
For orders above four, deal.II's MatrixFree setup cannot infer a face rule
from the cell quadrature, even for cell-only actions. The Python regression
checks the diagnostic for both explicit and automatic order five and verifies
the FEValues action at that order.
