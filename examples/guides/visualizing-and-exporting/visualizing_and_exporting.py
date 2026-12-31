# %% [markdown] id="intro"
# # Visualizing and exporting a solution
#
# How do I see a computed field on its mesh and open it in a VTK viewer?
# Use the same scalar `Function` for both. The
# [Poisson assembly recipe](https://dealii.github.io/py-dealii/tutorials/poisson/#assembly-and-verification)
# shows how to assemble the system for this same problem.

# %% id="solve"
import dealii as d
import ufl

mesh = d.Triangulation()
d.GridGenerator.hyper_cube(mesh)
mesh.refine_global(2)

V = d.FunctionSpace(mesh, "Q", 2)
p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
x, y = ufl.SpatialCoordinate(mesh)
a = ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
f = 2 * (x * (1 - x) + y * (1 - y))
u = d.Function(V)
_ = d.solve(
    a == f * v * ufl.dx, u, bcs=[d.DirichletBC(V, 0.0, 0)],
    quadrature=d.QGauss(3), backend="cg", rtol=1e-12,
)

# %% [markdown] id="plot-note"
# ## Display the field and the mesh edges
#
# The colors show the solution, which is zero along the boundary and
# largest near the center. The black lines mark the active cell edges.
# They help you see the grid underneath the field. The notebook image
# includes PyVista and Pillow. Install both when running locally.

# %% id="solution-with-mesh-edges"
u.plot(show_edges=True)

# %% [markdown] id="export-note"
# ## Open the exported field in a viewer
#
# The command writes `solution.vtu` in the current directory. Open it in
# a VTK-compatible viewer such as ParaView and color by the `solution`
# point-data array. The file contains the cells and the values at their
# output points.

# %% id="export"
d.DataOut(solution=u).write_vtu("solution.vtu")
