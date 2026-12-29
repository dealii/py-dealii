# py-dealii

Experiment with [deal.II](https://www.dealii.org/) 9.8.0 and UFL in Jupyter Notebook. The new variational interface is still at the design stage.

## Start Jupyter locally

From the repository root on Linux or macOS, build the image once. This works without access to the project's GitHub Container Registry (GHCR) package.

```sh
docker build -f docker/Dockerfile -t py-dealii:local .
```

Start the server each time with the port published on the host's loopback interface.

```sh
docker run --rm -it -p 127.0.0.1:8888:8888 py-dealii:local
```

The `-p` option connects port 8888 on your computer to port 8888 in the container. If you omitted it, stop the container and run the command above. Each new server prints a fresh login link.

Open the **127.0.0.1** link printed by Jupyter, including its generated token. Keep the token private. The [starter notebook](notebooks/Start.ipynb) opens by default. Choose **Run → Run All Cells**. Refine a unit square with the existing `PyDealII.Release` bindings, then use UFL and Basix to explore Poisson and both variations of a hyperelastic energy. The mesh and symbolic examples run independently. The proposed `dealii` module and solve calls below are future work.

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

To run the same checks as CI against a locally built image, use

```sh
bash docker/smoke-test.sh py-dealii:local
```

The [image workflow](https://github.com/dealii/py-dealii/actions/workflows/notebook.yml) tests AMD64 and ARM64 on native runners. Changes to the image, notebook or workflow trigger a build. Pull requests only run checks. Successful builds on `main` publish `latest`, `9.8.0` and `sha-<full commit>` to GHCR. A manual run on `main` can rebuild the image.

## Planned packages

The goal is to write a variational problem in [UFL](https://docs.fenicsproject.org/ufl/main/manual/form_language.html) and solve it with deal.II. The design has two separately installable packages in this repository. Their names are provisional.

| Package | What it provides |
| --- | --- |
| `dealii-ufl` | A pure Python form compiler that emits a templated C++ header or builds a pointwise kernel just in time. It can run independently of deal.II. |
| `py-dealii` | The Python module `dealii` and a C++ runtime for meshes, finite elements, quadrature, assembly, constraints and solvers. It consumes the compiler's output. |

Generating source requires Python and UFL. Running the JIT also requires a C++ toolchain. A C++ application can include the generated header and instantiate the kernel with `double` or `dealii::VectorizedArray<double>`.

## What should a user be able to write?

This is a proposed Poisson example. It illustrates the intended API.

```python
import dealii as d
import ufl

mesh = d.UnitSquareMesh(16, 16)
V = d.FunctionSpace(mesh, "Q", 2)
p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
x = ufl.SpatialCoordinate(mesh)

a = ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
L = (1 + x[0]) * v * ufl.dx
u = d.Function(V)
bc = d.DirichletBC(V, 0.0, "on_boundary")
report = d.solve(a == L, u, bcs=[bc])
print(report.iterations, report.residual_history)
```

Users can also construct a `Triangulation`, `Mapping`, `FE_Q` and `DoFHandler` in Python and pass them to `FunctionSpace`. Both paths expose the same objects to UFL. Updating a field with `u.assign(u_new)` preserves existing forms.

The [second example](docs/plan.md) starts with a hyperelastic energy. UFL takes its first and second variations. A matrix assembled with `FEValues` and an action evaluated with `FEEvaluation` should agree on every admissible increment.

## Planning documents

| If you want to… | Read |
| --- | --- |
| Review the scope, nonlinear example and decisions still open | [Project plan](docs/plan.md) |
| Define the interface between Python, the form compiler and deal.II | [Component contracts](docs/contracts.md) |
| Assign independent work, choose dependencies and review handoffs | [Parallel work packages](docs/work-packages.md) |
| Check the mathematics and decide when a milestone is complete | [Verification plan](docs/verification.md) |

The [project plan](docs/plan.md) records decisions D1–D5. The next review covers native object lifetimes, form factorization, the generated C++ interface and invalidation after mesh changes. All implementation packages remain unassigned.
