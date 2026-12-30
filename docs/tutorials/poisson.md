# Scalar Poisson: reproduce and verify

This tutorial uses the implemented scalar `dealii` API, the `dealii-ufl`
compiler and real UFL forms. It solves a serial, assembled problem with
UMFPACK by default on affine quadrilateral cells with Q1 geometry and scalar Q1/Q2
fields. The runnable artifacts are
[poisson.py](../../examples/poisson/poisson.py) and the self-contained
[Poisson notebook](../../notebooks/Poisson.ipynb).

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

## The equation and the actual solve API

On the unit square choose

\[
u_\mathrm{exact}=1+\sin(\pi x)\sin(\pi y),\qquad
f=2\pi^2\sin(\pi x)\sin(\pi y).
\]

Then $-\Delta u=f$ with the constant boundary value $u=1$. The smooth
solution lies outside both spaces, so it tests convergence rather than
exact polynomial reproduction.

```python
import math
import ufl
import dealii as d

mesh = d.Triangulation()
d.GridGenerator.subdivided_hyper_rectangle(mesh, [8, 8], (0., 0.), (1., 1.), colorize=True)
V = d.FunctionSpace(mesh, "Q", 2)
p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
x, y = ufl.SpatialCoordinate(mesh)
wave = ufl.sin(math.pi * x) * ufl.sin(math.pi * y)
a = ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
L = (2 * math.pi**2 * wave) * v * ufl.dx
u = d.Function(V)
bcs = [d.DirichletBC(V, 1.0, boundary) for boundary in range(4)]
report = d.solve(a == L, u, bcs=bcs)
print(report.converged, report.iterations, report.residual_history,
      report.termination_reason)
```

With `colorize=True`, the numeric IDs are left=0, right=1, bottom=2 and
top=3. The four conditions above are equivalent to
`[d.DirichletBC(V, 1.0, "on_boundary")]`. To prescribe a quadratic trace on
the same space, use `g = ufl.SpatialCoordinate(mesh)` and
`d.DirichletBC(V, ufl.dot(g, g), "on_boundary")`. deal.II evaluates it at the
mapped boundary nodes when it builds the constraints. The example also
solves the independent affine patch $u=1+x$ using only IDs 0 and 1, with
values 1 and 2, and zero natural flux on top/bottom. That check distinguishes the left/right IDs
and verifies nonzero lifting.

`solve` updates the supplied `u` and reconstructs its boundary values.
UMFPACK is the default backend. To request the serial assembled GMRES solver,
use `d.solve(a == L, u, bcs=bcs, backend="gmres")`. GMRES starts from zero,
uses identity preconditioning and at most 1000 iterations, and requires the
Euclidean algebraic residual to be at most `max(1e-14, 1e-12 * ||rhs||_2)`.
The residual is recomputed before reconstructing boundary and hanging-node
values. This unpreconditioned solver may fail on difficult systems.

Missing UMFPACK raises `d.LinearSolveError` carrying `.report` and guidance
to select `backend="gmres"` explicitly or rebuild deal.II with
`DEAL_II_WITH_UMFPACK=ON`. There is no automatic fallback. A failed GMRES
solve uses the same exception with termination reason `"solve_failed"`;
non-finite results use `"non_finite_result"`. The supplied field and
constraints remain unchanged on either failure. Unknown backend names
raise `ValueError` listing the supported choices.

For a symmetric positive definite Poisson system, use `backend="cg"`.
The options below match step-6. To use the step-3 or step-4 identity
preconditioner, set `preconditioner="identity"` and omit `omega`.

```python
options = dict(backend="cg", preconditioner="ssor", omega=1.2,
               rtol=1e-6, atol=0.0, max_iterations=1000)
system = d.assemble_system(a, L, bcs)
report = d.solve(system, u, **options)
report = d.solve(a == L, u, bcs, **options)
```

The CG stopping target is `max(atol, rtol * ||rhs||₂)` on the lifted
algebraic system. The iteration count and monitored residual come from
deal.II's solver control. Compare `report.algebraic_residual_norm` before
reconstruction with `report.free_residual_norm` on the reconstructed
free equations. See the [solver reference](../reference/python.md#solves-and-reports)
for failures and report fields.

`d.assemble(form)` returns a raw functional, vector or sparse operator.
`system = d.assemble_system(a, L, bcs)` retains all DoFs; unpack it as
`A, b = system` and inspect `system.constraints`. Use `A.vmult(values)`
to apply the assembled sparse operator. Obtain a copy of the solution with
`generation, values = u.snapshot()`.

## Assignment and quadrature

Updating a coefficient preserves its symbolic identity and existing forms:

```python
import numpy as np

field = d.Function(V)
c = d.Constant(mesh, 2.0)
integral = (c * field + x) * ufl.dx
field.assign(np.ones(V.n_dofs))
print(d.assemble(integral))                         # 2.5
field.assign(np.full(V.n_dofs, 3.0))
print(d.assemble(integral, quadrature=d.QGauss(4)))  # 6.5
c.assign(4.0)
print(d.assemble(integral))                         # 12.5
copy = d.Function(V)
copy.assign(u)
```

`Function.assign` accepts a real array of length `V.n_dofs` or another
function in the **same space object**. It does not interpolate a symbolic
expression, transfer between meshes, or assume tensor-grid DoF ordering.
Changing a `snapshot()` array does not change the function.

Omitting `quadrature` requests automatic integration. For polynomial forms
on affine cells the runtime uses a conservative degree bound. When the
degree estimate is inconclusive, as for this sine source, the fallback is
the largest field/argument degree plus two points per direction. It is not
an adaptive accuracy guarantee. Override it with
`d.solve(a == L, u, bcs=bcs, quadrature=d.QGauss(5))`; the same keyword is
available on `assemble` and `assemble_system`. `QGauss(n)` means **n points
per coordinate direction**, not polynomial exactness degree n.

## Run outside the checkout

Use one thread per library for these serial reproducibility checks. The
small compiler wrapper also routes JIT compilation through ccache; keep
`CXX` exported when using it.

```bash
repo="$PWD"
mkdir -p build/poisson-results
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
cat > build/poisson-cxx <<'SH'
#!/bin/sh
exec ccache "$CXX" "-ffile-prefix-map=$PWD=/py-dealii/jit" \
  "-fdebug-prefix-map=$PWD=/py-dealii/jit" "-fmacro-prefix-map=$PWD=/py-dealii/jit" "$@"
SH
chmod +x build/poisson-cxx
cd /tmp
"$repo/.venv/bin/python" "$repo/examples/poisson/poisson.py" \
  --compiler "$repo/build/poisson-cxx" --cache-dir "$repo/build/poisson-cache" \
  --json "$repo/build/poisson-results/automatic.json"
"$repo/.venv/bin/python" "$repo/examples/poisson/poisson.py" \
  --compiler "$repo/build/poisson-cxx" --quadrature 5 --cache-dir "$repo/build/poisson-cache" \
  --json "$repo/build/poisson-results/explicit.json"
cd "$repo"
```

Each run solves Q1 and Q2 on 8, 16, 32 and 64 cells per direction. It
prints DoFs, L² errors, H¹ seminorm errors, successive log₂ ratios and
algebraic residuals. The JSON includes package versions, quadrature choice
and numerical checks. The final `PASS` is emitted only after these checks:

- Left/right affine patch L² error below 1e-12; assignment integrals
  2.5, 6.5 and 12.5 within 1e-12.
- Error norms measured independently with QGauss(k+4) and QGauss(k+6),
  stable to relative 1e-6 plus absolute 1e-12.
- Reassembled and reported residuals below 1e-9, with the reassembled
  residual also below 1e-3 times the L² error; boundary mismatch below 1e-12.
- Both final refinement ratios at least k+1−0.2 in L² and k−0.2 in the
  H¹ seminorm, as specified by the [verification plan](../verification.md).

Use `--cells 8 16 32` for a shorter check. At least three successive mesh
doublings are required. A failed numerical check exits with an exception.
No plotting, network service, or external reference solution is needed.

## Run the notebook headlessly

The notebook contains its own code and imports only installed packages.
It uses the shorter three-mesh study plus an explicit QGauss(5) solve
compared with the automatic rule. Its last cell shows computed values and
element edges on a four-cell Q1 grid. The notebook image supplies PyVista,
VTK and Mesa for rendering on the kernel side. The static inline image uses
the existing authenticated Jupyter connection.

For a separate Linux kernel, install the host Mesa OSMesa library
(`libosmesa6` on Ubuntu) and the notebook dependencies below. Keep the
tracked notebook outputs empty and write executed copies under `build/`.

```bash
.venv/bin/python -m pip install nbclient nbformat ipykernel pyvista==0.46.4 vtk==9.5.2
export VTK_DEFAULT_OPENGL_WINDOW=vtkOSOpenGLRenderWindow
export PYVISTA_OFF_SCREEN=true
.venv/bin/python -m ipykernel install --prefix "$PWD/.venv" --name py-dealii-poisson
export JUPYTER_PATH="$PWD/.venv/share/jupyter"
export JUPYTER_RUNTIME_DIR="$PWD/build/jupyter-runtime"
export IPYTHONDIR="$PWD/build/ipython"
export POISSON_CXX="$PWD/build/poisson-cxx"
.venv/bin/python - <<'PY'
from pathlib import Path
import nbformat
from nbclient import NotebookClient

root = Path.cwd()
notebook = nbformat.read(root / "notebooks/Poisson.ipynb", as_version=4)
nbformat.validate(notebook)
NotebookClient(notebook, timeout=600, kernel_name="py-dealii-poisson",
               resources={"metadata": {"path": "/tmp"}}).execute()
output = root / "build/poisson-results/Poisson.executed.ipynb"
output.parent.mkdir(parents=True, exist_ok=True)
nbformat.write(notebook, output)
for cell in notebook.cells:
    for item in cell.get("outputs", []):
        if item.output_type == "stream":
            print(item.text, end="")
PY
```

For a VTU result produced by an adaptive run, load the mesh and its arrays
together with `pv.read(path)`. Inspect `grid.point_data.keys()` for nodal
fields and `grid.cell_data.keys()` for per-cell indicators. Select the named
array in `add_mesh` with `show_edges=True` to see the refined cells. Use
`preference="cell"` when an indicator shares a name with point data.

## Verification record

Local verification results and exact commands accompany the review handoff.
The tracked support record below distinguishes a tested configuration from
an untested target; it does not imply a release compatibility matrix.

| Configuration | Status |
| --- | --- |
| deal.II 9.9.0-pre, revision `5d7a2dad39c1a3b6afcf1d02d95af1e15dc9d657`, build-tree package; GCC 12.3, Python 3.11.6, UFL 2026.3.0 | Passed: installed packages, both four-mesh script runs, six notebook code cells, four existing scalar integration tests |
| Official 9.8.0-derived notebook image | Not run in this work item |

Verified on 2026-12-29 with `py-dealii==0.0.1.dev0`,
`dealii-ufl==0.0.1.dev0`, NumPy 2.4.6 and nanobind 2.13.0. The installed
native extension resolved the selected build-tree `libdeal_II.so.9.9.0-pre`.
Script and notebook execution used a working directory outside the checkout.

Automatic-rule results (explicit QGauss(5) gives the same displayed errors):

| Space | Cells per direction | DoFs | L² error | H¹ seminorm error |
| --- | ---: | ---: | ---: | ---: |
| Q1 | 8 | 81 | 7.6010e-3 | 2.5151e-1 |
| Q1 | 16 | 289 | 1.9006e-3 | 1.2587e-1 |
| Q1 | 32 | 1089 | 4.7517e-4 | 6.2952e-2 |
| Q1 | 64 | 4225 | 1.1879e-4 | 3.1478e-2 |
| Q2 | 8 | 289 | 2.4511e-4 | 1.2762e-2 |
| Q2 | 16 | 1089 | 3.0746e-5 | 3.1914e-3 |
| Q2 | 32 | 4225 | 3.8465e-6 | 7.9792e-4 |
| Q2 | 64 | 16641 | 4.8092e-7 | 1.9948e-4 |

![Measured L² error under mesh refinement for Q1 and Q2](assets/poisson-convergence.png)

The final two L² ratios were 1.99993, 1.99998 for Q1 and 2.99876,
2.99969 for Q2. The corresponding H¹ seminorm ratios were 0.99966,
0.99991 and 1.99990, 1.99998. Across both script runs the largest
reassembled residual was 1.17e-13 and the boundary mismatch was zero.
The affine patch L² error was 2.23e-16 or less. Error quadrature stability
and all assignment checks passed. The existing scalar regression command
was `python -m pytest -q tests/integration/test_poisson.py tests/integration/test_solve.py`:
`4 passed in 5.10s`.

The original starter notebook remains separate. These checks cover scalar
assembly and linear solution on uniform affine meshes; they do not close
all assembly, installation or release gates in the project plan.
