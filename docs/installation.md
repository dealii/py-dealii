# Install py-dealii

The notebook image provides deal.II 9.8.0 and both Python distributions.
Use a source installation to select a different local deal.II build.

| Distribution | Python import | Requirements |
| --- | --- | --- |
| `dealii-ufl` | `dealii_ufl` | Python 3.11 or newer and `fenics-ufl==2026.3.0`. Use a C++17 compiler for JIT evaluation. Header generation needs only Python. |
| `py-dealii` | `dealii` | The matching `dealii-ufl` distribution, a compatible C++ toolchain, CMake 3.20 or newer, and an available deal.II 9.8 or newer build including its headers and libraries. Source builds use nanobind 2.13.0. |

## Notebook image

Follow the [local Docker and Jupyter instructions](../README.md#start-jupyter-locally)
to build the dependency image and use it as the base for the notebook image
from your checkout.
Run the container with `-p 127.0.0.1:8888:8888`, then open the loopback URL
printed by Jupyter. Its per-run token authenticates that session. Run
**Kernel → Restart Kernel and Run All Cells** in `Start.ipynb` or
`Poisson.ipynb`.

Users with [package access](https://github.com/orgs/dealii/packages/container/package/py-dealii)
can use the published `ghcr.io/dealii/py-dealii:9.8.0` image. If the registry
denies access, build locally with the same Dockerfile. The
[image workflow](https://github.com/dealii/py-dealii/actions/runs/52735705369)
published the PyVista-enabled image on AMD64 and ARM64 from revision
`d2b12380793b0ec88eae1e12be979baa47ae589d`. A previously pulled image can
predate that change. Build from the current source or pull the updated tag
before starting a container.

### Inline plots and headless rendering

The notebook image includes Matplotlib. For a source installation, select
the optional dependencies with `python -m pip install './runtime[plot]'`
when installing the runtime. See the [triangulation plotting
reference](reference/python.md#plotting-a-triangulation) for inline display
and saving figures.

The image supplies PyVista 0.46.4, VTK 9.5.2 and Mesa software rendering.
The [Poisson notebook](../notebooks/Poisson.ipynb) ends with a plotting cell
that solves a four-cell Q1 problem, checks the mapping between deal.II DoFs
and VTK points, and attaches the computed field as point data. In a fresh
kernel, running all cells should display the mesh edges, the solution color
scale, and the text output `Solution extrema: 1.000000, 1.093750`.
The plotting cell creates `pv.Plotter(off_screen=True)`, passes
`jupyter_backend="static"` to `show`, and closes the plotter. The notebook
connection serves the static output alongside the numerical results.

If a fresh kernel raises an import error, confirm that it belongs to the
PyVista-enabled image or install the visualization packages into that kernel's
environment. For a separate headless Linux kernel, follow the
[Poisson rendering setup](tutorials/poisson.md#run-the-notebook-headlessly).
Install the host OSMesa library, set `VTK_DEFAULT_OPENGL_WINDOW=vtkOSOpenGLRenderWindow`
and `PYVISTA_OFF_SCREEN=true` before importing PyVista or VTK, and restart the
kernel. Visualization is optional for source installations of both packages.

### SciPy sparsity conversion

The notebook image includes SciPy. When installing the runtime from source,
use `python -m pip install './runtime[scipy]'` with the same build options as
the source installation below. This extra enables
[`SparseMatrix.to_csr()`](reference/python.md#numpy-matvec-and-scipy-export)
and [`SparsityPattern.to_csr()`](reference/python.md#dof-sparsity-patterns).

### Tagged meshes with Gmsh

The notebook image provides the official Gmsh Python API 4.12.1 through the
Ubuntu Noble `python3-gmsh` package. A fresh kernel can import `gmsh` and
`dealii` in either order alongside `vtk` and `pyvista`. The wrapper and deal.II use
the same Ubuntu `libgmsh.so.4.12` on AMD64 and ARM64. The image smoke test
generates two tagged triangular meshes in each fresh kernel, writes ASCII
MSH 4.1 files and renders the triangulations with Mesa OSMesa.

For a separate Ubuntu Noble kernel that uses the distro Gmsh library,
follow [Source installation](#source-installation) to install `py-dealii`
in `.venv`. With `libgmsh-dev` already installed, expose the matching
wrapper to this environment and register it with Jupyter.

```sh
gmsh_version=$(dpkg-query -W -f='${Version}' libgmsh-dev)
sudo apt-get install "python3-gmsh=$gmsh_version" libosmesa6
kernel_python=.venv/bin/python
"$kernel_python" -m pip install 'ipykernel==7.4.0' 'vtk==9.5.2' 'pyvista==0.46.4'
site_packages=$("$kernel_python" -c 'import site; print(site.getsitepackages()[0])')
ln -s /usr/lib/python3/dist-packages/gmsh.py "$site_packages/gmsh.py"
"$kernel_python" -c 'import gmsh, dealii, vtk, pyvista; print(gmsh.__version__)'
"$kernel_python" -m ipykernel install --user --name py-dealii-gmsh
```

Select the `py-dealii-gmsh` kernel and set the headless rendering variables
described above before importing VTK. If deal.II was built against a
different Gmsh installation, use the Python wrapper from that installation.
Gmsh and visualization remain optional for a source installation of
`py-dealii` and the standalone UFL compiler.
See the [official Gmsh Python API](https://gmsh.info/doc/texinfo/gmsh.html#Gmsh-API).

## Source installation

Start from the repository root and install the standalone compiler in a
Python 3.11 or newer environment.

```sh
"${PY_DEALII_PYTHON:-python3}" -m venv .venv
.venv/bin/python -m pip install ./compiler
```

For the runtime, select the CMake package directory for your deal.II build
and the C++ compiler used for that build. A development build can provide a
build-tree CMake package in place of an installation. Use a compute
allocation when required by your cluster.

```sh
: "${PY_DEALII_DEAL_II_DIR:?Select the deal.II CMake package directory}"
: "${CXX:?Select the compatible C++ compiler}"
export CXX
.venv/bin/python -m pip install ./runtime \
  -Ccmake.define.deal.II_DIR="$PY_DEALII_DEAL_II_DIR" \
  -Ccmake.define.BUILD_TESTING=OFF \
  -Ccmake.define.CMAKE_CXX_COMPILER_LAUNCHER="$(command -v ccache)"
.venv/bin/python -m pip check
.venv/bin/python -c 'import dealii, dealii._native, dealii_ufl, ufl; print(ufl.__version__)'
```

The runtime wheel loads the deal.II libraries it was built against. Keep
that installation or build tree available when importing `dealii._native`.
Use the [tested Poisson build procedure](tutorials/poisson.md#install-the-two-distributions)
for development-toolchain, cache and CMake compatibility details.

To install only the compiler, stop after installing `./compiler`.
The [standalone example](tutorials/compiler.md) installs Basix separately as
a UFL element descriptor and exercises the generated header and JIT kernel.

## Next steps

- [Solve Poisson](tutorials/poisson.md) and check convergence.
- [Reproduce the hyperelastic example](tutorials/hyperelastic.md) with a derived or supplied tangent.
- [Find a runtime signature](reference/python.md) or [compiler entry point](reference/ufl.md).
