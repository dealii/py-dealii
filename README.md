# py-dealii

**Design proposal · Planning only.** This repository contains the design for a Python interface to [deal.II](https://www.dealii.org/). There is no installable package yet.

The goal is to write a variational problem in [UFL](https://docs.fenicsproject.org/ufl/main/manual/form_language.html) and solve it with deal.II. A small just-in-time compiler would translate the integrand into pointwise C++. The deal.II runtime would own the mesh, finite elements, quadrature loops, constraints and solvers.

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
d.solve(a == L, u, bcs=[bc])
```

The next example starts with a hyperelastic energy. UFL takes its first and second variations. A matrix assembled with `FEValues` and an action evaluated with `FEEvaluation` should agree on every admissible increment.

## Planning documents

| If you want to… | Read |
| --- | --- |
| Review the scope, nonlinear example and decisions still open | [Project plan](docs/plan.md) |
| Define the interface between Python, the form compiler and deal.II | [Component contracts](docs/contracts.md) |
| Assign independent work, choose dependencies and review handoffs | [Parallel work packages](docs/work-packages.md) |
| Check the mathematics and decide when a milestone is complete | [Verification plan](docs/verification.md) |

The next step is a design review of the public object model and the pointwise kernel interface. Work packages are proposals for later assignment. No implementation has started.
