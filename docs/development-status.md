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

The [dimensions tutorial](tutorials/dimensions.md) exercises the installed
runtime alongside the original module API. The [dimension contract](dimensions-contract.md)
defines the dispatch and ownership rules. The two planar cell families share
`d.Dimensions(2)` and the shorthand `d`. See the [API reference](reference/python.md)
and [#218](https://github.com/dealii/py-dealii/issues/218) for generated signatures.
The [installed operation matrix](https://dealii.github.io/py-dealii/reference/python/dimensions/#availability-by-dimension)
reports tested, unsupported and untested operations, including owner methods
and differences between the planar cell families. The published verification
page and API reference render the same installed records.

**T** means tested within the stated scope. **U** means unavailable through
the public Python path. **—** means untested in this record. An endpoint
trace, a native geometry test and a public face evaluator provide different
evidence. Here `dx` refers to cell integrals and `ds` to exterior facet
integrals.

| Pair and reference cell | Mesh | DoFs and scalar space | Vector space | Public FEValues | Boundary geometry and public face evaluation |
| --- | --- | --- | --- | --- | --- |
| `(1, 1)` interval | T · tensor grid and global refinement | T · Q1/Q2, support points | T · singleton Q1 | U | T · endpoint IDs and traces. U · face evaluation |
| `(1, 2)` interval | T · inclined segment, reversal and global refinement | T · Q1/Q2, two-coordinate support points | T · two-component Q1 | U | T · endpoint IDs and traces. U · face evaluation |
| `(1, 3)` interval | T · inclined segment, reversal and global refinement | T · Q1/Q2, three-coordinate support points | T · three-component Q1 | U | T · endpoint IDs and traces. U · face evaluation and unique cell normal |
| `(2, 2)` quadrilateral | T · square, disk and active-cell traversal | T · Q1/Q2, support points and local indices | T · one- and two-component Q1/Q2 | T · scalar and vector cell values and gradients | T · edge normals and measures, hanging faces and subfaces |
| `(2, 2)` triangle | T · simplex grid and active-cell traversal | T · P1/P2, local indices and field gathering | U · scalar elements only | T · scalar cell values and gradients | T · edge normals and measures, hanging faces and subfaces |
| `(2, 3)` quadrilateral | T · tilted patch, sphere and global refinement | T · Q1/Q2, three-coordinate support points | T · two- and three-component Q1 | U · tangent gradients tested through assembly | T · boundary traces on a patch. U · face evaluation and UFL cell normals |
| `(3, 3)` hexahedron | T · cube, tensor grid, global refinement and all-level geometry and DoF traversal | T · Q1/Q2, three-coordinate support points | T · three-component Q1 | T · cell FEValues, physical gradients and owned snapshots | T · boundary IDs and traces in Python, face measures and normals in C++. U · public face evaluation |

The standalone UFL compiler and JIT consume physical point data. The
[runtime tests](../tests/integration/test_mixed_dimensions.py) exercise dispatch
and cache separation across all six pairs. The
[compiler tests](../tests/jit/test_dimensions.py) check physical slot widths and
scalar and batch results, including compiler-only surface triangles. The
[exterior facet compiler tests](../tests/jit/test_exterior_facets.py) exercise
scalar triangle `ds` groups with caller-supplied geometry. In serial `(2, 2)`,
[global exterior assembly tests](../tests/integration/test_global_exterior_assembly.py)
verify scalar quadrilateral and triangle forms with `ds`, including boundary IDs
and Robin terms. The other dimension pairs reject global exterior assembly. The
[local exterior tensor tests](../tests/integration/test_local_exterior_assembly.py)
verify `LocalAssembler.face` on planar quadrilaterals, including grouped
`dx` and `ds` forms. Public face evaluation and Dirichlet traces are reported
above.

| Pair and reference cell | UFL lowering and JIT for H¹ cell forms | Global cell assembly and constrained solve | FEValues action | MatrixFree action | Nonlinear solve |
| --- | --- | --- | --- | --- | --- |
| `(1, 1)` interval | T · scalar and singleton Q1 | T · Q1/Q2 scalar Poisson and endpoint lifting, singleton Q1 reaction–diffusion | U | U | U |
| `(1, 2)` interval | T · scalar derivatives in two axes, ambient vector mass | T · Q1/Q2 scalar diffusion and reaction–diffusion with endpoint lifting | U | U | U |
| `(1, 3)` interval | T · scalar derivatives in three axes, ambient vector mass | T · Q1/Q2 scalar diffusion and reaction–diffusion with endpoint lifting | U | U | U |
| `(2, 2)` quadrilateral | T · scalar and vector Q1/Q2 | T · scalar Poisson, adaptive constrained assembly and singleton-vector lifting | T · scalar and vector Q1/Q2 | T · scalar and vector Q1/Q2 | T · vector hyperelasticity |
| `(2, 2)` triangle | T · scalar P1/P2 | T · scalar P1/P2 Poisson with inhomogeneous lifting and hanging-node constraints | T · scalar P1/P2 cell action | T · scalar P1/P2, simplex Gauss orders 1–4 | T · scalar P2 reaction–diffusion |
| `(2, 3)` quadrilateral | T · scalar tangent gradients in three axes, ambient vector mass | T · scalar planar lifting and sphere reaction–diffusion convergence | U | U | U |
| `(3, 3)` hexahedron | T · scalar derivatives in three axes, ambient vector mass | T · scalar Q1 convergence and constrained Q2 reproduction | U | U | U |

| Pair and reference cell | Public manual cell assembly | Local adaptation | Kelly indicators | Solution transfer | VTU |
| --- | --- | --- | --- | --- | --- |
| `(1, 1)` interval | U | U | U | U | T · scalar Q1 |
| `(1, 2)` interval | U | U | U | U | U |
| `(1, 3)` interval | U | U | U | U | U |
| `(2, 2)` quadrilateral | T · explicit cell tensors, local `dx` and exterior `ds` | T · marking and execution | T · scalar Q1/Q2 | T · Q1/Q2 | T · scalar and vector fields |
| `(2, 2)` triangle | T · scalar local `dx`. — · local `ds` | T · [local refinement](triangle-amr.md). U · [coarsening #230](https://github.com/dealii/py-dealii/issues/230) | T · scalar P1/P2 | T · scalar P1/P2 across one local refinement | T · scalar P1/P2 |
| `(2, 3)` quadrilateral | U | U | U | U | T · scalar Q1 on a tilted surface |
| `(3, 3)` hexahedron | T · explicit Q1 cell tensors and native constrained scatter. Constrained solve matches the independent [Step-4 reference](../tests/reference/README.md) | U | U | U | T · scalar Q1 |

### Dimension verification

Use the [installed runtime CI job](https://github.com/dealii/py-dealii/actions/workflows/runtime.yml)
for both tutorial snippets and the runtime regressions. The
[compiler-only CI job](https://github.com/dealii/py-dealii/actions/workflows/compiler.yml)
installs only the UFL compiler package.

The initial D8 wheel measurements use the runtime and compiler sources at
[revision `973fe87`](https://github.com/dealii/py-dealii/tree/973fe87e252f8bf27c78e594a92b8630a695a838).
Both Linux x86-64 Release builds used GCC 12.3.0, CPython 3.11.6, CMake
3.31.12, nanobind 2.13.0, UFL 2026.3.0 and NumPy 2.4.6. Both Python
distributions report version `0.0.1.dev0`.

| Linked deal.II | Native extension (bytes) | Runtime wheel (bytes) | Extension change since D5 (bytes) |
| --- | ---: | ---: | ---: |
| [9.8.0](https://github.com/dealii/dealii/tree/v9.8.0) | 9,445,888 | 3,800,103 | +8,036,944 |
| 9.9.0-pre, `5d7a2dad39c1a3b6afcf1d02d95af1e15dc9d657` | 3,563,944 | 1,546,455 | +2,046,816 |

These are installed extension and wheel sizes. The deltas span the binding
changes since the [D5 measurement](https://github.com/dealii/py-dealii/pull/125),
whose stable build also used a different toolchain. D8 changes the guide,
matrix and tests.

Each runtime passed 193 focused tests, nine selected VTU tests, the native
hexahedral oracle and three step-6 CTest checks. The VTU selection left 23
tests outside the local run, including the optional PyVista paths. The
standalone compiler passed 24 selected tests in a compiler-only environment.
The [D8 PR](https://github.com/dealii/py-dealii/pull/238) records the full
command set and tested head.

```bash
# With the two checkout wheels installed, run the dimension regressions.
python -m pytest -q tests/integration/test_mixed_dimensions.py \
  tests/integration/test_{dimensions_legacy,interval_runtime,triangular_runtime,surface_runtime,hexahedral_runtime}.py
python -m pytest -q tests/documentation/test_manual_api.py \
  tests/discretization/test_data_out.py tests/integration/test_hexahedral_manual.py
python scripts/generate_api_reference.py --output build/api-reference

# With only the compiler wheel installed, run the point-kernel regressions.
python -m pytest -q tests/jit/test_{dimensions,triangles,exterior_facets}.py

# Use the C++ step-6 oracle built from tests/reference.
python tests/integration/step6_acceptance.py --oracle "$reference_build/step6_reference" --full
```

| Case | Numerical acceptance |
| --- | --- |
| [Mixed contexts](../tests/integration/test_mixed_dimensions.py) | Six distinct kernels for the same pointwise density. Affine nodal values and cell measures within `1e-12`, and the legacy square center value `3/32` within `1e-13`. |
| [Intervals](../tests/integration/test_interval_runtime.py) | Intrinsic interval matrices, loads and lifted solutions agree with their analytic oracle. Both embeddings agree with the interval oracle in forward and reversed node order within `1e-12`. |
| [Planar simplex and tensor cells](../tests/integration/test_triangular_runtime.py) | Lifted Poisson solutions agree within `1e-12`. The P2 nonlinear problem has squared integrated error below `1e-18`. [Face evaluation](../tests/discretization/test_face_values.py) recovers perimeter 6 and integrated flux 12 within `1e-12`. |
| [Surface](../tests/integration/test_surface_runtime.py) | Tilted patch stiffness agrees with the intrinsic tensor oracle within `1e-13`. The unit-sphere Q1 L² error reached `0.003922` with rates `1.859`, `1.964` and `1.991` on both builds, within the `0.005` and `1.7` bounds. |
| [Surface output](../tests/discretization/test_data_out.py) | Native VTU preserves the four ordered quadrilateral vertices of a tilted surface and the scalar Q1 values of `1 + x + y`. The coordinates and field agree exactly with independent XML readback, and the optional PyVista test compares cell types, connectivity, coordinates and values against the saved VTU. |
| [Hexahedron](../tests/integration/test_hexahedral_runtime.py) | Single-cell Q1 stiffness and load within `1e-13` of tensor integrals. Q2 polynomial L² error below `1e-11`. The [native oracle](../tests/discretization/native_hexahedron.cc) checks unit volume, all six face areas and outward normals within `1e-12`. |
| [Actions](../tests/integration/test_operator_action.py) and [nonlinear](../tests/integration/test_hyperelastic_solve.py) | Planar actions are checked against assembled products. See [triangle action verification](#triangle-action-verification) and [Hyperelastic evidence](#hyperelastic-evidence) for the numerical references and tolerances. |
| [Local refinement on triangles](triangle-amr.md) | The native and Python comparisons cover 4, 7 and 16 cells. The Kelly tolerance is `2e-7` relative and `1e-12` absolute. |
| [Legacy adaptive step-6](../tests/integration/step6_acceptance.py) | All four assembly paths match the eight-cycle C++ trace in free and replay modes on both builds. The final grid has 2,507 cells and 11,916 DoFs with 199 CG iterations. The largest scaled solution error is `2.544e-13` against a `1e-9` tolerance. The scaled assembly tolerance is `1e-11`. |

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

D1–D8 refer to the [Dimensions tracker](https://github.com/dealii/py-dealii/issues/35).
T1–T7 refer to the [Triangulation and GridGenerator tracker](https://github.com/dealii/py-dealii/issues/48).
