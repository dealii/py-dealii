# Reproducible scalar Poisson

Install both distributions as described in the
[tutorial](../../docs/tutorials/poisson.md), then run:

```bash
.venv/bin/python examples/poisson/poisson.py
.venv/bin/python examples/poisson/poisson.py --quadrature 5 --json build/poisson.json
```

The script uses installed packages and can run from any directory. It
requires UMFPACK and a C++17 compiler (`--compiler` selects its executable).
The default kernel cache is temporary; `--cache-dir` preserves it.
No output files are written unless `--json` is supplied; its parent
directory must already exist.

Both Q1 and Q2 use the manufactured solution
`1 + sin(pi*x)*sin(pi*y)` on 8, 16, 32 and 64 cells per direction.
The script checks error quadrature stability, convergence rates, boundary
values, algebraic residuals, numeric IDs and assignment into existing forms.
Use `--cells 8 16 32` for a shorter run. Errors raise exceptions and produce
a nonzero exit status.

The self-contained [notebook](../../notebooks/Poisson.ipynb) presents the
same verification on three meshes, including an explicit quadrature solve.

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
