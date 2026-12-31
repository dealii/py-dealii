# Solve on a surface and a plane in one Python session

Install the [compiler and runtime wheels](../installation.md) and run the
Python blocks in order. The [capability matrix](../development-status.md#dimension-capabilities)
shows which operations were verified for each cell family. See the
[Python API reference](../reference/python.md) for call signatures and
[#218](https://github.com/dealii/py-dealii/issues/218) for generated signatures.

## Choose a dimension context

In Step 4, the context selects a square or a cube. The embedded surface in
this guide uses `dim=2` and `spacedim=3`.

`d.Dimensions(dim, spacedim)` selects a deal.II specialization. When
`spacedim` is omitted, it equals `dim`. The topological dimension `dim`
sets the number of integration axes on a cell. Its boundary facets use
`dim - 1` axes. The physical points and scalar gradients have `spacedim`
Cartesian entries.

| Context | Typical domain | Cell / facet integration axes | Cartesian axes |
| --- | --- | --- | --- |
| `d.Dimensions(1)` | Interval on the real line | 1 / 0 | 1 |
| `d.Dimensions(1, 2)` | Straight segment in the plane | 1 / 0 | 2 |
| `d.Dimensions(1, 3)` | Straight segment in space | 1 / 0 | 3 |
| `d` or `d.Dimensions(2)` | Planar triangles or quadrilaterals, with the original module API | 2 / 1 | 2 |
| `d.Dimensions(2, 3)` | Quadrilateral surface in space | 2 / 1 | 3 |
| `d.Dimensions(3)` | Hexahedral volume | 3 / 2 | 3 |

Populate a triangulation before constructing spaces or forms. The grid
chooses the reference cell, and `"Lagrange"` selects its scalar element
family. A `QGauss(n)` prescription can be shared across contexts. Its
consumer chooses a rule for the reference cell and measure.

On an embedded cell, the gradient of a scalar is tangent to the cell
and expressed in ambient coordinates. Cell integrals use `ufl.dx` and
the induced length or area element. The value shape is a separate choice.
A scalar has shape `()`. Where available, `VectorFunctionSpace` defaults to
`spacedim` Cartesian components, and a vector with `c` components has gradient
shape `(c, spacedim)`. A tangent vector field requires an explicit tangency
condition.

Boundary IDs select Dirichlet traces. A boundary normal in full dimension
points out of the domain. The corresponding direction on a surface boundary
is the outward co-normal, tangent to the surface and perpendicular to the
edge. At an interval endpoint it is the outward unit tangent. A curve in
three-dimensional space has a two-dimensional normal plane. These geometric
definitions apply independently of which public face evaluators and UFL
facet forms are available.

## Solve on a tilted surface

The two tangent directions of the patch are `(1, 0, 1)` and `(0, 1, 0)`.
They span a patch of area √2. The restriction of `1 + x[0] + x[1]` is affine
and has zero surface Laplacian there. Use it as both the forcing for
`(-ΔΓ + I)u = f` and the prescribed boundary value. Q1 can represent this
solution on the affine cells.

```python
import dealii as d
import numpy as np
import ufl

surface = d.Dimensions(2, 3)
patch = surface.Triangulation()
surface.GridGenerator.parallelogram(patch, (0., 0., 0.), (1., 0., 1.), (0., 1., 0.))
patch.refine_global(1)
V = surface.FunctionSpace(patch, "Lagrange", 1)
p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
x = ufl.SpatialCoordinate(patch)
dx = ufl.dx(domain=patch)
exact = 1 + x[0] + x[1]
a = (ufl.inner(ufl.grad(p), ufl.grad(v)) + p * v) * dx
bc = surface.DirichletBC(V, exact, "on_boundary")
rule = d.QGauss(3)

area = surface.assemble(1 * dx, quadrature=rule)
np.testing.assert_allclose(area, np.sqrt(2.), atol=1e-13, rtol=0)
system = surface.assemble_system(a, exact * v * dx, [bc], quadrature=rule)
u = surface.Function(V)
assert surface.solve(system, u, backend="gmres").converged

points = surface.DoFTools.map_dofs_to_support_points(V.dof_handler)
expected = 1 + points[:, 0] + points[:, 1]
np.testing.assert_allclose(u.snapshot()[1], expected, atol=1e-12, rtol=0)
```

## Reuse the surface system alongside the module API

Keep the surface system and its field while creating and solving a planar
problem with `d`. The new surface context selects the same registrations,
so it can solve on the retained layout after deleting the original context.
The planar Q1 problem on a 2 × 2 unit-square grid has one interior DoF with
value `3/32`. The surface solution is still available in the same interpreter.

```python
square = d.Triangulation()
d.GridGenerator.subdivided_hyper_rectangle(square, [2, 2], (0., 0.), (1., 1.))
W = d.FunctionSpace(square, "Q", 1)
w = d.Function(W)
q, z = ufl.TrialFunction(W), ufl.TestFunction(W)
poisson = ufl.inner(ufl.grad(q), ufl.grad(z)) * ufl.dx
zero = d.DirichletBC(W, 0., "on_boundary")

del surface
assert d.solve(poisson == z * ufl.dx, w, [zero], backend="gmres", quadrature=rule).converged
np.testing.assert_allclose(np.sort(w.snapshot()[1]), [0.] * 8 + [3 / 32], atol=1e-13, rtol=0)

another_surface = d.Dimensions(2, 3)
assert another_surface.solve(system, u, backend="gmres").converged
np.testing.assert_allclose(u.snapshot()[1], expected, atol=1e-12, rtol=0)
```

The system and function retain the layout they were built with. A same-pair
context can operate on that layout, while a field from a different
triangulation or DoF handler fails the owner check. After a mesh change or DoF
redistribution, rebuild the spaces and assemble again. The JIT can reuse a
pointwise kernel on a different compatible mesh, and uses distinct kernels
when the dimension pair or reference cell changes.
