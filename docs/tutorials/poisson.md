# Scalar Poisson on triangles and quadrilaterals

Solve a scalar problem on the unit square using the same UFL forms for
P1/P2 triangles and Q1/Q2 quadrilaterals. Use the
[runnable Python example](../../examples/poisson/poisson.py) or open the
[Poisson notebook](../../notebooks/Poisson.ipynb). To run the notebook in the
pinned environment, [start the project’s Jupyter image](../../README.md#start-jupyter-locally).
The [original C++ step-4 tutorial](https://dealii.org/9.8.0/doxygen/deal.II/step_4.html)
introduces the underlying Poisson assembly.

For an example with boundary IDs from an external mesher, see the
[tagged Gmsh mesh Guide](https://dealii.github.io/py-dealii/guides/gmsh/).

## Install the two distributions

Use Python 3.11 or newer, a C++17 compiler compatible with the selected
deal.II build, and deal.II. Enable UMFPACK for the default direct solver,
or explicitly select GMRES as described below. The existing `PyDealII`
module is separate; it does not provide this variational API.

From the repository root, select the Python and deal.II CMake package for
your machine. On a managed cluster, use the existing `PY_DEALII_PYTHON`
and `PY_DEALII_DEAL_II_DIR` values and build only inside an active allocation.
For a development build, select the **build-tree** CMake package, including
its generated headers and built libraries, rather than a source-tree config
or an incomplete install. Set `CXX` to the compiler used for that deal.II
build (recorded as `DEAL_II_CXX_COMPILER` in `deal.IIConfig.cmake`).

```bash
: "${PY_DEALII_PYTHON:?Select the Python executable}"
: "${PY_DEALII_DEAL_II_DIR:?Select the deal.II CMake package directory}"
: "${CXX:?Select a compiler compatible with deal.II}"
export CXX
"$PY_DEALII_PYTHON" -m venv .venv
.venv/bin/python -m pip install ./compiler
.venv/bin/python -m pip install scikit-build-core nanobind==2.13.0 cmake==3.22.6 ninja

export CMAKE_BUILD_PARALLEL_LEVEL=6
export CCACHE_DIR="${CCACHE_DIR:?Select the existing writable compiler cache}"
export CCACHE_BASEDIR="$PWD"
export CCACHE_NOHASHDIR=true
export CXXFLAGS="-ffile-prefix-map=$PWD/build=/py-dealii/build -fdebug-prefix-map=$PWD/build=/py-dealii/build -fmacro-prefix-map=$PWD/build=/py-dealii/build -ffile-prefix-map=$PWD=/py-dealii/source -fdebug-prefix-map=$PWD=/py-dealii/source -fmacro-prefix-map=$PWD=/py-dealii/source"
export CMAKE_EXECUTABLE="$PWD/.venv/bin/cmake"
.venv/bin/python -m pip install --no-build-isolation --no-deps -v ./runtime \
  -Cbuild-dir="$PWD/build/runtime" \
  -Ccmake.define.deal.II_DIR="$PY_DEALII_DEAL_II_DIR" \
  -Ccmake.define.Python_EXECUTABLE="$PWD/.venv/bin/python" \
  -Ccmake.define.CMAKE_CXX_COMPILER_LAUNCHER="$(command -v ccache)" \
  -Ccmake.define.BUILD_TESTING=OFF -Cbuild.verbose=true
.venv/bin/python -m pip check
```

The compiler pins `fenics-ufl==2026.3.0`. These commands build and install
each distribution from its own package directory, without an editable install.
CMake 3.22.6 avoids a header file-set export error in the development
deal.II build used for this verification; it is not an API requirement.
The runtime wheel depends on the selected deal.II libraries remaining
available. It does not bundle a portable deal.II installation.

## Migrate a Poisson solve to Triangulation

Create an empty `Triangulation` and populate it with `GridGenerator`.
Use `V.triangulation` to access the grid from a function space.
The triangulation supplies the UFL domain, the default mapping, and the
geometric cells. Iterate over `V.active_cells()` to access cell DoF indices.
For 2D, the module-level API is sufficient.

Use the manufactured solution

\[
u=x(1-x)y(1-y),\qquad -\Delta u=f=2[x(1-x)+y(1-y)].
\]

The Dirichlet value is zero on the boundary. Change the generator to
switch the cell type. `FunctionSpace(tria, "Lagrange", k)` chooses the
appropriate scalar element.

```python
import numpy as np
import ufl
import dealii as d

generators = (
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices,
    d.GridGenerator.subdivided_hyper_rectangle,
)
for generate in generators:
    tria = d.Triangulation()
    generate(tria, [4, 4], (0., 0.), (1., 1.), colorize=True)
    V = d.FunctionSpace(tria, "Lagrange", 2)
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    x, y = ufl.SpatialCoordinate(tria)
    dx = ufl.dx(domain=tria)
    a = ufl.inner(ufl.grad(p), ufl.grad(v)) * dx
    L = 2 * (x * (1 - x) + y * (1 - y)) * v * dx
    bc = d.DirichletBC(V, 0., "on_boundary")
    uh = d.Function(V)
    rule = d.QGauss(4)
    report = d.solve(a == L, uh, bcs=[bc], quadrature=rule)
    assert report.converged
    assert uh.snapshot()[1].max() > 0

    # Compare the same unconstrained operator on the same DoF layout.
    implicit = d.assemble(a, quadrature=rule)
    explicit = d.assemble(a, mapping=tria.get_default_mapping(), quadrature=rule)
    direction = np.linspace(-1, 1, V.n_dofs)
    np.testing.assert_allclose(implicit.vmult(direction), explicit.vmult(direction), atol=2e-13)
```

With `colorize=True`, left, right, bottom and top have IDs 0, 1, 2 and 3.
The example also solves an affine patch with values 1 and 2 on IDs 0
and 1 and zero natural flux on top and bottom. It checks the nodal
solution against $1+x$. For lower-level assembly, distribute
`d.FE_SimplexP(k)` or `d.FE_Q(k)` on a `d.DoFHandler(tria)` and pass
the element and handler to `d.FunctionSpace(tria, element, handler)`.

## Assembly and verification

Omitting `mapping` selects the native linear triangle mapping or the
bilinear quadrilateral mapping. A `QGauss(n)` request resolves to a
Gauss-type rule on the integration cell. For quadrilaterals, `n` is the
point count per coordinate direction. Triangle rules have their own
point counts. In the comparison, each assembly path uses the same
quadrature, mapping and DoF ordering.

`d.assemble` returns the unconstrained matrix or load. To apply boundary
constraints, use `system = d.assemble_system(a, L, [bc])`. You can solve
that system with `d.solve(system, uh)`, or pass the equation as above.
The solution is reconstructed at the boundary. The report's residual
history measures the algebraic system. Use `d.FEValues` with a higher
quadrature rule to integrate the L² error and H¹ seminorm error against
the known solution and its gradient.

On independently generated meshes, the expected rates are $k+1$ in L²
and $k$ in the H¹ seminorm. The comparison allows 0.2 around those rates
for the coarse grids. The manufactured polynomial belongs to Q2, which
has degree two in each coordinate. Its Q2 errors are checked against
absolute tolerances of $2\times10^{-13}$ in L² and $2\times10^{-12}$ in
the H¹ seminorm. The supplementary sine solution
$u=\sin(\pi x)\sin(\pi y)$ gives measurable Q2 convergence with the same
zero Dirichlet condition.

## Run with the installed packages

The command works from any directory. Use an absolute path for the
script when running outside the repository. The default run adds a
64-subdivision grid and selects the quadrature automatically.

```bash
.venv/bin/python examples/poisson/poisson.py --cells 8 16 32 --quadrature 4
```

Use `--json` to record the full-precision values and package versions.
Specify `--compiler` to use a C++ compiler wrapper and `--cache-dir` to
retain the generated kernels. The example uses UMFPACK. The runtime
also supports selecting `backend="gmres"` in the solve API. For a
symmetric positive definite Poisson system, use `backend="cg"`. These
options match step-6. To use the step-3 or step-4 identity preconditioner,
set `preconditioner="identity"` and omit `omega`.

```python
options = dict(backend="cg", preconditioner="ssor", omega=1.2,
               rtol=1e-6, atol=0.0, max_iterations=1000)
system = d.assemble_system(a, L, [bc])
report = d.solve(system, uh, **options)
```

The CG stopping target is `max(atol, rtol * ||rhs||₂)` on the lifted
algebraic system. Deal.II's solver control provides the iteration count
and monitored residual. Compare `report.algebraic_residual_norm` before
reconstruction with `report.free_residual_norm` on the reconstructed
free equations. See the [solver reference](../reference/python.md#solves-and-reports)
for failures and report fields.

The example uses homogeneous 2D grids and serial assembled systems.

## Preview the computed field

Put `uh.plot(show_edges=True)` last in a notebook cell for a static
preview of the current scalar field. The Poisson notebook renders the
manufactured solution on four Q1 cells and on one Q2 cell with a
nonzero interior value. The two images share a color scale.

Use the native FE grid in PyVista to change the view. This example
saves a surface whose height is the computed solution.

```python
grid = d.DataOut(solution=uh).to_pyvista()
grid.warp_by_scalar("solution").plot(
    show_edges=True, cmap="viridis", off_screen=True, screenshot="poisson-warped.png"
)
```

See the [Python reference](../reference/python.md#fields-and-mutation)
for the static preview options.

## Run the notebook headlessly

The notebook image includes PyVista and the OSMesa software renderer.
In a separate Linux environment, install `libosmesa6`, Jupyter and the
plotting dependencies before running the notebook in a fresh kernel.

```bash
.venv/bin/python -m pip install notebook==7.7.0 pyvista==0.46.4 vtk==9.5.2
mkdir -p build/poisson-results
VTK_DEFAULT_OPENGL_WINDOW=vtkOSOpenGLRenderWindow PYVISTA_OFF_SCREEN=true \
  .venv/bin/jupyter nbconvert --execute --to notebook --ExecutePreprocessor.timeout=180 \
  --output-dir=build/poisson-results --output=Poisson.executed.ipynb notebooks/Poisson.ipynb
```

Choose the installed environment's Python kernel. Set `POISSON_CXX` to a
C++ compiler wrapper when the default compiler is unsuitable. The downloadable
notebook already includes the verified table and field images. Run the cells to
reproduce the results in your environment.

## Verification record

The table records the Poisson notebook convergence run with deal.II 9.8.0
and explicit `QGauss(4)`. Subdivisions are counted along each axis before
a square is split into two triangles. The field image is the notebook's
Q1 preview.

| Mesh | Space | Solution | Subdivisions per axis | DoFs | L² error | Rate | H¹ seminorm error | Rate | Residual | Boundary error |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| triangle | P1 | polynomial | 8 | 81 | 1.4414e-03 | — | 3.0161e-02 | — | 1.23e-16 | 0.00e+00 |
| triangle | P1 | polynomial | 16 | 289 | 3.6557e-04 | 1.98 | 1.5181e-02 | 0.99 | 1.78e-16 | 0.00e+00 |
| triangle | P1 | polynomial | 32 | 1089 | 9.1723e-05 | 1.99 | 7.6030e-03 | 1.00 | 3.15e-16 | 0.00e+00 |
| triangle | P2 | polynomial | 8 | 289 | 3.1953e-05 | — | 2.1106e-03 | — | 4.81e-16 | 0.00e+00 |
| triangle | P2 | polynomial | 16 | 1089 | 3.9764e-06 | 3.01 | 5.3056e-04 | 1.99 | 6.05e-16 | 0.00e+00 |
| triangle | P2 | polynomial | 32 | 4225 | 4.9653e-07 | 3.00 | 1.3283e-04 | 2.00 | 1.28e-15 | 0.00e+00 |
| quadrilateral | Q1 | polynomial | 8 | 81 | 5.9342e-04 | — | 1.8677e-02 | — | 1.17e-16 | 0.00e+00 |
| quadrilateral | Q1 | polynomial | 16 | 289 | 1.4810e-04 | 2.00 | 9.3224e-03 | 1.00 | 1.65e-16 | 0.00e+00 |
| quadrilateral | Q1 | polynomial | 32 | 1089 | 3.7008e-05 | 2.00 | 4.6592e-03 | 1.00 | 3.37e-16 | 0.00e+00 |
| quadrilateral | Q2 | polynomial | 8 | 289 | 5.1104e-17 | — | 2.7802e-16 | — | 3.51e-16 | 0.00e+00 |
| quadrilateral | Q2 | polynomial | 16 | 1089 | 2.7899e-16 | — | 1.2872e-15 | — | 7.08e-16 | 0.00e+00 |
| quadrilateral | Q2 | polynomial | 32 | 4225 | 1.1894e-15 | — | 5.3402e-15 | — | 1.38e-15 | 0.00e+00 |
| quadrilateral | Q2 | sine | 8 | 289 | 2.4511e-04 | — | 1.2762e-02 | — | 5.45e-15 | 0.00e+00 |
| quadrilateral | Q2 | sine | 16 | 1089 | 3.0746e-05 | 2.99 | 3.1914e-03 | 2.00 | 1.03e-14 | 0.00e+00 |
| quadrilateral | Q2 | sine | 32 | 4225 | 3.8465e-06 | 3.00 | 7.9792e-04 | 2.00 | 2.16e-14 | 0.00e+00 |

![Computed scalar Poisson solution on a 2 by 2 quadrilateral Q1 mesh](assets/poisson-solution.png)

![Measured L² error under mesh refinement for P1, P2, Q1 and Q2](assets/poisson-convergence.png)
