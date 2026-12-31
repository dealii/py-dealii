# dealii.assemble_system

## A Robin condition with a nonzero load

For $-\Delta u+u=f$ with $\partial_n u+\alpha u=r$ on boundary ID 1,
add $\alpha u v\,ds(1)$ to the bilinear form and $rv\,ds(1)$ to the
linear form. On the colorized unit square, $u=1+x$ gives $f=1+x$ and
$r=5$ on the right edge when $\alpha=2$. Prescribe $u=1$ on the left,
and use the natural zero flux on the horizontal edges.

```python
import dealii as d
import numpy as np
import ufl

s = d.Dimensions(2)
tria = s.Triangulation()
s.GridGenerator.hyper_cube(tria, 0.0, 1.0, colorize=True)
tria.refine_global(1)
V = s.FunctionSpace(tria, "Q", 1)
x = ufl.SpatialCoordinate(tria)
p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
a = (ufl.inner(ufl.grad(p), ufl.grad(v)) + p * v) * ufl.dx + 2 * p * v * ufl.ds(1)
L = (1 + x[0]) * v * ufl.dx + 5 * v * ufl.ds(1)
bc = s.DirichletBC(V, 1.0, 0)
system = s.assemble_system(a, L, bcs=[bc], quadrature=s.QGauss(2))
u = s.Function(V)
s.solve(system, u, backend="cg", rtol=1e-12)
points = s.DoFTools.map_dofs_to_support_points(V.dof_handler)
np.testing.assert_allclose(u.snapshot()[1], 1 + points[:, 0], rtol=0, atol=1e-11)
```
