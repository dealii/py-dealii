# Reproducible scalar Poisson

Install both distributions as described in the
[tutorial](../../docs/tutorials/poisson.md), then run

```bash
.venv/bin/python examples/poisson/poisson.py
.venv/bin/python examples/poisson/poisson.py --cells 8 16 32 --quadrature 4 --json build/poisson.json
```

The example runs against installed packages from any working directory.
It requires UMFPACK and a C++17 compiler. Use `--compiler` to select an
executable and `--cache-dir` to retain generated kernels. The JSON
output is optional and its parent directory must exist.

The four spaces use the manufactured solution `x*(1-x)*y*(1-y)` on
uniform grids built independently with `GridGenerator`. Q2 reproduces
that polynomial, so the example also measures Q2 convergence for a
sine solution. It verifies the L² and H¹ seminorm errors, refinement
rates, residuals, boundary values, and an affine patch with nonzero
Dirichlet data.

The [Poisson notebook](../../notebooks/Poisson.ipynb) uses the same
percent cells with a three-grid run and an inline field plot.

## Interval Poisson

Use `Dimensions(1)` or `Dimensions(1, 1)` for the interval. This example
uses four cells and finds the Q2 solution `u = x(1-x)` of `-u'' = 2`
with zero endpoint values. deal.II assigns IDs 0 and 1 to the left and right
endpoints, respectively, independently of `colorize` in 1D.

```python
import numpy as np
import ufl
import dealii as d

s = d.Dimensions(1)
tria = s.Triangulation()
s.GridGenerator.subdivided_hyper_rectangle(tria, [4], (0.,), (1.,))
V = s.FunctionSpace(tria, "Q", 2)
p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
a = ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
L = 2 * v * ufl.dx
u = s.Function(V)
bcs = [s.DirichletBC(V, 0., endpoint) for endpoint in tria.boundary_ids()]
report = s.solve(a == L, u, bcs, quadrature=s.QGauss(3), backend="gmres")
assert report.converged
x = s.DoFTools.map_dofs_to_support_points(V.dof_handler)[:, 0]
np.testing.assert_allclose(u.snapshot()[1], x * (1 - x), atol=1e-12, rtol=0)
```

`s.VectorFunctionSpace(tria, "Q", 1)` has one component and UFL value shape
`(1,)`. The scalar space above has value shape `()`. The interval supports
global refinement, cell integration, endpoint constraints and assembled linear
solves. `s.FEFaceValues` raises `NotImplementedError` for zero-dimensional
faces. Public FEValues and cell traversal, local adaptation, operator action
and nonlinear solves are also unavailable for this pair.
