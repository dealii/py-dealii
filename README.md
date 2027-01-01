# py-dealii

Assemble and solve variational problems written in UFL with [deal.II](https://www.dealii.org/). The Jupyter image includes deal.II 9.8.0 and the two Python packages built from this repository.

Read the [py-dealii manual](https://dealii.github.io/py-dealii/) for installation, tutorials and API references.

<!-- project-status:start -->
## Project status

| Workflow | Scope / trigger | Status | Results |
| --- | --- | --- | --- |
| [Pull request checks](https://github.com/dealii/py-dealii/actions/workflows/pr.yml) | Pull requests | [![Pull request checks status](https://github.com/dealii/py-dealii/actions/workflows/pr.yml/badge.svg?event=pull_request)](https://github.com/dealii/py-dealii/actions/workflows/pr.yml) | [Runs](https://github.com/dealii/py-dealii/actions/workflows/pr.yml) |
| [UFL compiler](https://github.com/dealii/py-dealii/actions/workflows/compiler.yml) | Selected pull requests · Main pushes · Manual | [![UFL compiler status](https://github.com/dealii/py-dealii/actions/workflows/compiler.yml/badge.svg?event=push&branch=main)](https://github.com/dealii/py-dealii/actions/workflows/compiler.yml) | [Runs](https://github.com/dealii/py-dealii/actions/workflows/compiler.yml) |
| [Runtime on deal.II 9.8.0](https://github.com/dealii/py-dealii/actions/workflows/runtime.yml) | Selected pull requests · Main pushes · Manual | [![Runtime on deal.II 9.8.0 status](https://github.com/dealii/py-dealii/actions/workflows/runtime.yml/badge.svg?event=push&branch=main)](https://github.com/dealii/py-dealii/actions/workflows/runtime.yml) | [Runs](https://github.com/dealii/py-dealii/actions/workflows/runtime.yml) |
| [Documentation](https://github.com/dealii/py-dealii/actions/workflows/docs.yml) | Selected pull requests · Pages builds | [![Documentation status](https://dealii.github.io/py-dealii/project-status/docs.svg)](https://dealii.github.io/py-dealii/project-status/#docs) | [Caller jobs](https://dealii.github.io/py-dealii/project-status/#docs) |
| [Publish documentation](https://github.com/dealii/py-dealii/actions/workflows/pages.yml) | Main pushes · Manual · After Full verification / Code coverage | [![Publish documentation status](https://github.com/dealii/py-dealii/actions/workflows/pages.yml/badge.svg?event=push&branch=main)](https://github.com/dealii/py-dealii/actions/workflows/pages.yml) | [Publication evidence](https://dealii.github.io/py-dealii/project-status/#pages) · [Manual](https://dealii.github.io/py-dealii/) |
| [Notebook generation](https://github.com/dealii/py-dealii/actions/workflows/notebook-generation.yml) | Selected pull requests | [![Notebook generation status](https://dealii.github.io/py-dealii/project-status/notebook-generation.svg)](https://dealii.github.io/py-dealii/project-status/#notebook-generation) | [Caller jobs](https://dealii.github.io/py-dealii/project-status/#notebook-generation) |
| [Notebook image checks](https://github.com/dealii/py-dealii/actions/workflows/notebook-check.yml) | Selected pull requests | [![Notebook image checks status](https://dealii.github.io/py-dealii/project-status/notebook-check.svg)](https://dealii.github.io/py-dealii/project-status/#notebook-check) | [Caller jobs](https://dealii.github.io/py-dealii/project-status/#notebook-check) |
| [Notebook image](https://github.com/dealii/py-dealii/actions/workflows/notebook.yml) | Manual · Main pushes | [![Notebook image status](https://github.com/dealii/py-dealii/actions/workflows/notebook.yml/badge.svg?event=push&branch=main)](https://github.com/dealii/py-dealii/actions/workflows/notebook.yml) | [Publication evidence](https://dealii.github.io/py-dealii/project-status/#notebook) · [Notebook package (access required)](https://github.com/orgs/dealii/packages/container/package/py-dealii) |
| [Dependency image checks](https://github.com/dealii/py-dealii/actions/workflows/dependencies-check.yml) | Selected pull requests | [![Dependency image checks status](https://dealii.github.io/py-dealii/project-status/dependencies-check.svg)](https://dealii.github.io/py-dealii/project-status/#dependencies-check) | [Caller jobs](https://dealii.github.io/py-dealii/project-status/#dependencies-check) |
| [Publish dependency image](https://github.com/dealii/py-dealii/actions/workflows/dependencies.yml) | Manual | [![Publish dependency image status](https://github.com/dealii/py-dealii/actions/workflows/dependencies.yml/badge.svg?event=workflow_dispatch)](https://github.com/dealii/py-dealii/actions/workflows/dependencies.yml) | [Publication evidence](https://dealii.github.io/py-dealii/project-status/#dependencies) · [Dependency package (access required)](https://github.com/orgs/dealii/packages/container/package/py-dealii-dependencies) |
| [Code coverage](https://github.com/dealii/py-dealii/actions/workflows/coverage.yml) | Pull requests · Main pushes · Manual | [![Code coverage status](https://github.com/dealii/py-dealii/actions/workflows/coverage.yml/badge.svg?event=pull_request)](https://github.com/dealii/py-dealii/actions/workflows/coverage.yml) | [Runs](https://github.com/dealii/py-dealii/actions/workflows/coverage.yml) |
| [Full verification](https://github.com/dealii/py-dealii/actions/workflows/full-verification.yml) | Scheduled · Manual | [![Full verification status](https://github.com/dealii/py-dealii/actions/workflows/full-verification.yml/badge.svg?event=schedule)](https://github.com/dealii/py-dealii/actions/workflows/full-verification.yml) | [Runs](https://github.com/dealii/py-dealii/actions/workflows/full-verification.yml) |
| Python code coverage | Informational · Main | [![Python code coverage job outcome](https://dealii.github.io/py-dealii/project-status/coverage-python-outcome.svg)](https://dealii.github.io/py-dealii/project-status/#coverage-python) · [![Python code coverage measured lines](https://dealii.github.io/py-dealii/project-status/coverage-python.svg)](https://dealii.github.io/py-dealii/project-status/#coverage-python) | [Measurement details](https://dealii.github.io/py-dealii/project-status/#coverage-python) · [Test dashboard](https://dealii.github.io/py-dealii/verification/dashboard/) |
| C++ code coverage | Informational · Main | [![C++ code coverage job outcome](https://dealii.github.io/py-dealii/project-status/coverage-cpp-outcome.svg)](https://dealii.github.io/py-dealii/project-status/#coverage-cpp) · [![C++ code coverage measured lines](https://dealii.github.io/py-dealii/project-status/coverage-cpp.svg)](https://dealii.github.io/py-dealii/project-status/#coverage-cpp) | [Measurement details](https://dealii.github.io/py-dealii/project-status/#coverage-cpp) · [Test dashboard](https://dealii.github.io/py-dealii/verification/dashboard/) |
<!-- project-status:end -->

## Start Jupyter locally

From the repository root on Linux or macOS, build the dependencies locally and
use them as the base for the notebook image. These commands use the upstream
deal.II image and build both project packages from your checkout.

```sh
docker build -f .github/dependencies/Dockerfile -t py-dealii-dependencies:local .github/dependencies
docker build -f docker/Dockerfile --build-arg BASE_IMAGE=py-dealii-dependencies:local -t py-dealii:local .
```

Start the server each time with the port published on the host's loopback interface.

```sh
docker run --rm -it -p 127.0.0.1:8888:8888 py-dealii:local
```

The `-p` option connects port 8888 on your computer to port 8888 in the container. If you omitted it, stop the container and run the command above. Each new server prints a fresh login link.

Open the **127.0.0.1** link printed by Jupyter, including its generated token. Keep the token private. Choose **Run → Run All Cells** in [Start.ipynb](notebooks/Start.ipynb) to solve a small Poisson problem with a nonzero Dirichlet condition. Use [Poisson.ipynb](notebooks/Poisson.ipynb) to compare Poisson on P1/P2 triangles and Q1/Q2 quadrilaterals.

Start also lists implemented and published tutorials and Code Gallery entries.
The image build executes them with the catalog's short profile, saves verified
inline results, and stages notebooks, Python sources and declared inputs under
`downloads/<collection>/<slug>/`. This is the same bundle layout used for the
manual downloads. Open a notebook from Start to see its saved results and
original chapter link. The [adaptive Step 6 chapter](https://dealii.github.io/py-dealii/tutorials/step-6/)
shows the disk solution,
Kelly indicators and the mesh changes. Run all cells to recreate its VTUs
in `step6-output/`, then download them from Jupyter's file browser. The
notebook starts with three solves. Set `cycles = 8` for the full sequence,
or run `python examples/step6/step6.py --mode numpy --cycles 8` with the
installed packages.

To keep an editable copy of a tutorial outside the container, copy its whole
bundle so the relative inputs and helper modules travel with it.

Stop the server with Ctrl+C and confirm shutdown. The container is disposable. To keep your own notebooks, run the following command and save copies in the `work` folder. This leaves the bundled example visible.

```sh
mkdir -p work
docker run --rm -it -p 127.0.0.1:8888:8888 \
  -v "$PWD/work:/home/dealii/notebooks/work" py-dealii:local
```

The container runs as the base image's `dealii` user (UID 1001). On Linux, grant that user write access to the mounted directory if needed.

### CI images and local checks

Once the multi-architecture build has completed, users with [package access](https://github.com/orgs/dealii/packages/container/package/py-dealii) can skip the local build. If the registry denies access, use the local instructions above.

```sh
docker run --rm -it --pull=always -p 127.0.0.1:8888:8888 ghcr.io/dealii/py-dealii:9.8.0
```

From the same checkout used to build the image, run the CI smoke checks locally.

```sh
bash docker/smoke-test.sh py-dealii:local
```

Both the [pull request checks](https://github.com/dealii/py-dealii/actions/workflows/pr.yml)
and the [image workflow](https://github.com/dealii/py-dealii/actions/workflows/notebook.yml)
test AMD64 and ARM64 on native runners. Pull request jobs have read access to
the dependency package. Successful builds on upstream `main` publish `latest`,
`9.8.0` and `sha-<full commit>` to GHCR. A manual run on `main` can rebuild the image.
The build can reuse a bundle from the previous published image after checking
the dependency image, runtime and compiler sources, execution environment,
current notebook source and inputs, and stored results. It builds missing or
stale bundles from the current catalog. PR builds can read the prior image and
verify their own output. Publication uses the independently built images
from trusted `main`.

#### Dependency image

The separate [dependency image workflow](https://github.com/dealii/py-dealii/actions/workflows/dependencies.yml)
prepares the deal.II toolchain and Python environment on native AMD64 and ARM64
runners. The image contains the external dependencies for CI and notebooks.
Each validation run builds both project wheels from its checkout in a container
with networking disabled.

Dispatch from upstream `main` to rebuild the default release. The deal.II version
and output tag are independent. For a toolchain rebuild under a separate tag,
keep `dealii_version=9.8.0` and use `image_tag=9.8.0-r2`.

```sh
gh workflow run dependencies.yml -R dealii/py-dealii --ref main \
  -f dealii_version=9.8.0 -f image_tag=9.8.0
```

The run summary records the upstream and published index digests, the tested
platform digests and their compressed layer sizes, and the Python package lock
checksum. A failed platform build leaves the requested tag as it was. After
publication, read-only jobs verify the index by digest and pull both native
platforms with the GitHub Actions token. The repository needs Actions read
access to the dependency package. A package admin can optionally make the
[dependency package](https://github.com/orgs/dealii/packages/container/package/py-dealii-dependencies)
public for external users.

Runtime CI and the notebook build share the `BASE_IMAGE` default in
[docker/Dockerfile](docker/Dockerfile). For a CI digest update, use the index
digest from the authenticated verification jobs in
`ghcr.io/dealii/py-dealii-dependencies:<tag>@sha256:<index-digest>`. Run the runtime
and notebook checks. To roll back, restore the previous reference in that file.

From a committed checkout, build and test the recipe locally with Docker and
Buildx. Use `amd64` on x86-64 or `arm64` on AArch64. To override the upstream
base locally, pass a matching digest-pinned deal.II image as
`--build-arg BASE_IMAGE=<image>@sha256:<index-digest>`.

```sh
docker build -f .github/dependencies/Dockerfile -t py-dealii-dependencies:local .github/dependencies
bash .github/dependencies/smoke-test.sh py-dealii-dependencies:local 9.8.0 amd64
```

Update the direct Python pins in [requirements.in](.github/dependencies/requirements.in)
and regenerate the checked-in lock with the command in its header.

The recipe installs Ubuntu Noble's `python3-gmsh` at the version of the
upstream image's installed `libgmsh-dev`. Both deal.II 9.8.0 platforms use
Ubuntu version `4.12.1+ds1-1.1build2`. The isolated notebook environment
links to the distro's `gmsh.py`, and deal.II and the wrapper share
`libgmsh.so.4.12` under `/usr/lib/x86_64-linux-gnu/` on AMD64 and
`/usr/lib/aarch64-linux-gnu/` on ARM64. The Ubuntu package records the
GPL-2-or-later license and Gmsh exception in
`/usr/share/doc/python3-gmsh/copyright`.
See the [official Gmsh Python API](https://gmsh.info/doc/texinfo/gmsh.html#Gmsh-API).

The offline dependency smoke test builds a tagged triangular mesh and renders
it with the pinned VTK and PyVista versions and Mesa OSMesa. It runs both import
orders in fresh processes and verifies that the wrapper and native deal.II
load a single Gmsh library.

## Build locally

You need Python 3.11 or newer with development headers and `venv`, CMake 3.20
or newer, a build tool such as Ninja, and a C++17 compiler compatible with an
installed deal.II 9.8 or newer CMake package. Use a deal.II build with UMFPACK
for the Poisson example below and keep its libraries installed after building.

From the repository root, create a fresh environment. Replace the example
paths with the compiler and the directory that contains your
`deal.IIConfig.cmake`. Use a versioned Python executable if `python3` is older
than 3.11.

```bash
python3 -m venv .venv
source .venv/bin/activate
export CXX=/path/to/compatible/c++
export CMAKE_BUILD_PARALLEL_LEVEL=6
export CMAKE_ARGS="-Ddeal.II_DIR=/path/to/deal.II/lib/cmake/deal.II -DBUILD_TESTING=OFF"
```

For example, on Apple Silicon with the deal.II app bundle and Anaconda Python,
use this setup instead.

```bash
~/anaconda3/bin/python -m venv .venv
source .venv/bin/activate
export CXX=/usr/bin/clang++
export CMAKE_BUILD_PARALLEL_LEVEL=6
export CMAKE_ARGS="-Ddeal.II_DIR=/Applications/deal.II.app/Contents/Resources/Libraries/lib/cmake/deal.II -DBUILD_TESTING=OFF"
```

Install `dealii-ufl` first because the `py-dealii` runtime depends on the
compiler distribution from this checkout. `BUILD_TESTING=OFF` leaves auxiliary
CMake test targets out of the wheel build. Choose a lower build parallelism
if your machine has limited memory.

```bash
python -m pip install ./compiler
python -m pip install ./runtime
python -m pip check
python -c 'import dealii, ufl; print(dealii.__file__, ufl.__version__)'
python examples/poisson/poisson.py --cells 8 16 32 --degrees 1
```

The example checks P1 triangles and Q1 quadrilaterals. It uses `c++` on
`PATH` for JIT compilation. Pass `--compiler "$CXX"` to select the build
compiler explicitly. For optional Matplotlib and SciPy support,
install `'./runtime[plot,scipy]'` in place of `./runtime`. In a new shell,
reactivate `.venv`. To reinstall a changed package with the same dependencies,
repeat its install command with `--force-reinstall --no-deps`. For runtime
rebuilds, set the compiler and CMake options again.

For MPI programs, install `'./runtime[mpi]'` with an MPI-enabled deal.II
build. Use the deal.II build's MPI launcher and a matching mpi4py installation.
For example, save this as `mpi_example.py`:

```python
from mpi4py import MPI
import dealii as d

comm = MPI.COMM_WORLD
context = d.Dimensions(2, comm=comm)
grid = context.Triangulation()
context.GridGenerator.hyper_cube(grid)
print(comm.rank, grid.n_active_cells())
```

```bash
mpiexec -n 2 python mpi_example.py
bash tests/mpi/run.sh
```

Each rank owns a local copy of the mesh. See the
[MPI communicator contract](docs/contracts.md#4-numerical-runtime)
for lifetime, validation and serial assembly behavior.

- **CMake cannot find deal.II.** Check that `deal.II_DIR` names the directory
  containing `deal.IIConfig.cmake`.
- **The compiler is incompatible.** Set `CXX` to a compiler compatible with the
  deal.II build. Check `DEAL_II_CXX_COMPILER` in its CMake config.
- **Python imports the wrong package.** Reactivate the environment and check
  `python -m pip --version` and the import path printed above.

For advanced build options, see the
[Poisson installation notes](docs/tutorials/poisson.md#install-the-two-distributions).

## Python packages

The goal is to write a variational problem in [UFL](https://docs.fenicsproject.org/ufl/main/manual/form_language.html) and solve it with deal.II. The repository contains two separately installable packages.

| Package | What it provides |
| --- | --- |
| `dealii-ufl` | A pure Python form compiler that emits a templated C++ header or builds a pointwise kernel just in time. It can run independently of deal.II. |
| `py-dealii` | The Python module `dealii` and a C++ runtime for meshes, finite elements, quadrature, assembly, constraints and solvers. It consumes the compiler's output. |

Generating source requires Python and UFL. Running the JIT also requires a C++ toolchain. A C++ application can include the generated header and instantiate the kernel with `double` or `dealii::VectorizedArray<double>`.

## Solve Poisson from Python

```python
import dealii as d
import ufl

tria = d.Triangulation()
d.GridGenerator.subdivided_hyper_rectangle(tria, [16, 16], (0., 0.), (1., 1.))
V = d.FunctionSpace(tria, "Lagrange", 2)
p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
x = ufl.SpatialCoordinate(tria)

a = ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
L = (1 + x[0]) * v * ufl.dx
u = d.Function(V)
bc = d.DirichletBC(V, 0.0, "on_boundary")
report = d.solve(a == L, u, bcs=[bc])
print(report.iterations, report.residual_history)
```

The prototype now constructs grids with `Triangulation` and `GridGenerator`.
The example above replaces the former `UnitSquareMesh` shortcut. Use
`V.triangulation` to retrieve a space's triangulation, and
`ufl.dx(domain=tria)` for integrals without a field.

To supply the layout explicitly, create `fe = d.FE_Q(2)`, `dh = d.DoFHandler(tria)`,
call `dh.distribute_dofs(fe)` and construct `d.FunctionSpace(tria, fe, dh)`.
Updating a field with `u.assign(u_new)` preserves existing forms.

For solver selection, replace `backend=` with `solver=` or `linear_solver=`.
For a nonlinear residual, the selector still chooses the inner linear solver.
The outer method defaults to Newton and can be selected with `nonlinear_solver="newton"`.

See the [Poisson tutorial](docs/tutorials/poisson.md) for wheel installation, migration to Triangulation and an independent convergence check. The [compiler tutorial](docs/tutorials/compiler.md) runs the UFL compiler on its own and builds a C++ consumer for the generated header.

## Hyperelasticity and operator actions

The [hyperelastic tutorial](docs/tutorials/hyperelastic.md) starts from a stored energy, derives both variations with UFL, and solves equilibrium with prescribed displacements and free boundaries. For a bilinear form and a compatible increment, `d.apply(form, direction, bcs, method="matrix_free")` applies the operator with homogeneous constraints. Use `method="fe_values"` to compare with direct directional integration. Both paths support scalar and two-component Q1/Q2 fields on the current serial 2D meshes.

The [dimensions tutorial](docs/tutorials/dimensions.md) solves on a tilted surface alongside the original planar API. See the [capability matrix](docs/development-status.md#dimension-capabilities) for verified operations by dimension pair and reference cell.

See the [verification record](docs/development-status.md) for the tested configurations and reproduction steps.

## Planning documents

| If you want to… | Read |
| --- | --- |
| Review the scope, nonlinear example and decisions still open | [Project plan](docs/plan.md) |
| Define the interface between Python, the form compiler and deal.II | [Component contracts](docs/contracts.md) |
| Assign independent work, choose dependencies and review handoffs | [Parallel work packages](docs/work-packages.md) |
| Check the mathematics and decide when a milestone is complete | [Verification plan](docs/verification.md) |

The [project plan](docs/plan.md) records the first-release scope and future milestones.

See the [documentation site guide](site/README.md) to build the manual locally.
