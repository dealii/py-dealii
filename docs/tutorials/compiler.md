# Standalone UFL compiler on Linux

The [runnable example](../../examples/compiler/reaction_diffusion.py) constructs a
UFL reaction–diffusion residual, generates a standalone C++17 header, and checks
scalar and batched JIT evaluation. It installs and uses `dealii-ufl` independently
of the `py-dealii` runtime. Basix supplies only the UFL coordinate and field
element descriptions; it does not supply numerical basis functions, quadrature,
geometry or assembly for this example.

## Install the compiler alone

From the repository root, use Python 3.11 or newer and a Linux GCC C++ toolchain.
The C++ consumer also needs CMake 3.20 or newer. Install `g++` and `cmake` through your system's package manager if absent. On a managed cluster,
configure and compile inside an active compute allocation.

```sh
# Use the node's selected Python when provided.
"${PY_DEALII_PYTHON:-python3}" -m venv .venv
.venv/bin/python -m pip install ./compiler
.venv/bin/python -m pip install fenics-basix==0.12.0
.venv/bin/python -m pip check
```

The compiler declares `fenics-ufl==2026.3.0`. Basix is an additional dependency of
this example, not a dependency of the compiler distribution. No `runtime/`
installation, `dealii` module or historical `PyDealII` bindings are needed.

## Generate and execute

From the repository root, run

```sh
.venv/bin/python examples/compiler/reaction_diffusion.py --output-dir build/compiler-example
```

Expected checks:

```text
Scalar JIT: r=(6, 4, -1), updated r=(20, -2, 3); contractions 19, 49: PASS
Batched JIT: both samples and an inactive NaN row: PASS
Value updates reused the loaded kernel and cached artifact: PASS
```

To generate source without invoking a C++ compiler, add `--header-only`. This
writes `kernel.hpp`, `layout.json` and `sample_data.hpp`; ordinary execution also
writes the JIT library and its manifest under `jit/`. Generated files belong in
the build directory. `kernel.hpp` has no Python, Basix or deal.II dependency.
`sample_data.hpp` is separate analytic fixture data for the C++ consumer.

The UFL form is

```python
(alpha * u * v + ufl.inner(ufl.grad(u), ufl.grad(v))) * ufl.dx
```

After factoring out the test function, its pointwise result is
`r = [alpha*u, du/dx, du/dy]` in test slot order `[value, dx, dy]`. For the test
sample `[v, dv/dx, dv/dy] = [2, 3, 5]`, the independent checks are:

| State | u | grad(u) | alpha | r | Test contraction |
| --- | --- | --- | --- | --- | --- |
| Initial | 3 | (4, −1) | 2 | (6, 4, −1) | 2×6 + 3×4 − 5 = 19 |
| Updated | 5 | (−2, 3) | 4 | (20, −2, 3) | 2×20 − 3×2 + 5×3 = 49 |

Both states are realizable by affine scalar fields at a point. These are
pointwise residual coefficients and contractions. Integration would additionally
require basis evaluation, physical gradients and `JxW` from a numerical runtime.

Packing follows `lower_form(...).pointwise.inputs`, rather than assuming input
order equals output order. `layout.json` records that order and the test slots.
The example retains the same symbolic coefficient, constant, form and loaded
kernel while changing the numerical input samples. UFL terminals themselves do
not store these numerical values. A second `compile_kernel` lookup checks that
the artifact path is reused. The batch API takes sample-major rows; its mask skips
an inactive row containing NaNs and returns zeros for that row. This batch wrapper
currently loops over scalar evaluations; it does not promise SIMD acceleration.

The compiler accepts whole-domain H¹ cell forms on intervals, triangles,
quadrilaterals and hexahedra in up to three physical dimensions. On triangles,
use Lagrange elements such as P1 and P2. Supply values, physical coordinates
and gradients at the chosen points. For an embedded cell, supply tangent
gradients expressed in ambient coordinates. Quadrature, normals and cell
geometry come from the caller. Geometry terminals such as cell volume and
cell normals are rejected during lowering.

The descriptor and JIT manifest distinguish reference cell, topological
dimension and geometric dimension even when generated pointwise code is
identical. Manifest v3 builds a new cache entry for artifacts produced by
older versions. The generated C ABI is still v1.

## Piecewise coefficients

Use scalar predicates with `ufl.lt`, `ufl.le`, `ufl.gt` or `ufl.ge` in
`ufl.conditional`. The two branches must be scalar and compatible with the
form's test and trial linearity. Predicates may depend on coefficients,
constants and physical coordinates. Equality, logical operations and
predicates depending on test or trial arguments are outside this subset.

```python
x = ufl.SpatialCoordinate(mesh)
k = ufl.conditional(ufl.lt(ufl.dot(x, x), 0.25), 20.0, 1.0)
a = k * ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
```

In this step-6 coefficient, points exactly at radius 0.5 take the value 1.
The kernel evaluates only the selected branch at each point. A domain error
in that branch fails checked evaluation, and inactive JIT batch rows are
skipped. A direct `VectorizedArray` consumer evaluates one scalar lane at a
time for conditional kernels, so different lanes can take different branches.

Automatic runtime quadrature uses the nonpolynomial fallback of two extra
Gauss points per direction beyond the largest element degree. This rule
does not resolve the interface exactly. Choose an explicit rule when comparing
assembly methods, such as `quadrature=d.QGauss(3)` for step-6.

## Include the generated header from C++

The [consumer](../../examples/compiler/consume.cc) includes the generated header
and checks every output and both contractions, with failures producing a nonzero
exit status even in Release builds. Build its `double` instantiation without any
deal.II installation:

```sh
cmake -S examples/compiler -B build/compiler-double \
  -DCMAKE_BUILD_TYPE=Release \
  -DGENERATED_DIR="$PWD/build/compiler-example"
cmake --build build/compiler-double --parallel 6 --verbose
ctest --test-dir build/compiler-double --output-on-failure
build/compiler-double/consume
```

Expected output: `C++ double: 1 lane(s), contractions 19, 49: PASS`.
CMake requires ccache and sets it as the C++ compiler launcher, with path prefix
maps for source, generated files and build directory. The JIT currently compiles
and links in one invocation, which ccache may report as uncacheable; repeated JIT
lookups still reuse the compiler's own artifact cache.

In another application the essential call is:

```cpp
#include "kernel.hpp"
#include "sample_data.hpp"
double outputs[dealii_ufl_kernel::output_count];
dealii_ufl_kernel::evaluate<double>(sample_data::before.data(), outputs);
```

Supply the samples using `layout.json` or the JIT manifest. The generated kernel
writes every output; contraction and integration remain the caller's job.

For `dealii::VectorizedArray<double>`, select a complete deal.II 9.8 or newer
installation built with a compatible compiler. The per-node environment can
supply its CMake package directory:

```sh
cmake -S examples/compiler -B build/compiler-vectorized \
  -DCMAKE_BUILD_TYPE=Release \
  -DGENERATED_DIR="$PWD/build/compiler-example" \
  -DUSE_VECTORIZED_ARRAY=ON \
  -Ddeal.II_DIR=/path/to/deal.II
cmake --build build/compiler-vectorized --parallel 6 --verbose
ctest --test-dir build/compiler-vectorized --output-on-failure
build/compiler-vectorized/consume
```

The same consumer includes `<deal.II/base/vectorization.h>`, packs each SIMD lane
and calls `evaluate<dealii::VectorizedArray<double>>`. It alternates the two
states across lanes and verifies every lane; two calls also cover SIMD width one.
This direct header interface has no mask, so all lanes must contain valid inputs.

## Verification

The example checks the output of the pointwise kernel against analytic values.
Run the C++ test with the compiler used to build deal.II for the vectorized
configuration. On a cluster with a shared compiler cache, pass
`-DCMAKE_CXX_COMPILER_LAUNCHER=ccache` to CMake using the local cache settings.
