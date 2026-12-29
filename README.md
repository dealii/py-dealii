# py-dealii

**Design proposal · Planning only.** This repository contains the design for a Python interface to [deal.II](https://www.dealii.org/). There is no installable package yet.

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
