# %% [markdown] id="intro"
# # Step-5 · Solve on an imported grid
#
# Read the supplied UCD grid, attach a spherical manifold to its
# boundary, and solve diffusion on the refined disk. Keep
# `circle-grid.inp` in the working directory when running this example.

# %% id="import-grid"
import dealii as d
import matplotlib.pyplot as plt
import ufl

s = d.Dimensions(2)
mesh = s.Triangulation()
s.GridIn(mesh).read_ucd("circle-grid.inp")
mesh.set_all_manifold_ids_on_boundary(0)
mesh.set_manifold(0, s.SphericalManifold())
mesh.refine_global(2)

# %% [markdown] id="solve"
# ## Solve on the imported mesh
#
# The manifold places new boundary vertices on the circle. The finite
# element mapping still uses straight edges between them. The diffusion
# coefficient is 20 inside radius 0.5 and 1 outside. The discrete system
# imposes zero values along the outer boundary.

# %% id="solution"
V = s.FunctionSpace(mesh, "Q", 1)
x = ufl.SpatialCoordinate(mesh)
k = ufl.conditional(ufl.lt(ufl.dot(x, x), 0.25), 20.0, 1.0)
p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
a = k * ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
L = v * ufl.dx
bc = s.DirichletBC(V, 0.0, 0)
system = s.assemble_system(a, L, [bc], quadrature=s.QGauss(2))
solution = s.Function(V)
s.solve(system, solution, backend="cg", preconditioner="ssor", omega=1.2, rtol=1e-6)

fig, ax = plt.subplots()
ax.imshow(solution.plot(title="Diffusion on the imported disk"))
ax.set_axis_off()
plt.show()
