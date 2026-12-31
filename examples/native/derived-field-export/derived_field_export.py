# %% [markdown] id="intro"
# # Export heat flux from a finite-element solution
#
# A conduction solve gives the temperature. Its gradient and the local
# conductivity give the heat flux. We write all three quantities to one VTU
# file and plot the sampled flux as arrows.
#
# ## Solve a manufactured conduction problem
#
# On the unit square use conductivity $k=1+x$ and prescribe the temperature
# $x^2+2xy+3y^2$ along the boundary. The source $-(8+10x+2y)$ gives this same
# polynomial throughout the domain. A Q2 space can represent it exactly.

# %% id="solve"
import dealii as d
import matplotlib.pyplot as plt
import ufl

mesh = d.Triangulation()
d.GridGenerator.hyper_cube(mesh, 0.0, 1.0)
mesh.refine_global(1)
V = d.FunctionSpace(mesh, "Q", 2)
x, y = ufl.SpatialCoordinate(mesh)
conductivity = 1 + x
trial = ufl.TrialFunction(V)
test = ufl.TestFunction(V)
temperature = d.Function(V)


def boundary_temperature(point):
    px, py = point
    return px**2 + 2 * px * py + 3 * py**2


balance = ufl.inner(conductivity * ufl.grad(trial), ufl.grad(test)) * ufl.dx
source = -(8 + 10 * x + 2 * y) * test * ufl.dx
d.solve(balance == source, temperature,
        bcs=[d.DirichletBC(V, boundary_temperature, "on_boundary")],
        quadrature=d.QGauss(3))

# %% [markdown] id="field-export"
# ## Export the gradient and flux
#
# Pass the computed temperature and the two UFL expressions to `DataOut`.
# It evaluates the expressions at the output points. The flux $-k\nabla u$
# points down the temperature gradient and increases with conductivity.

# %% id="export"
gradient = ufl.grad(temperature)
flux = -conductivity * gradient
output = d.DataOut(solution=temperature, gradient=gradient, flux=flux)
output.write_vtu("fields.vtu")

# %% id="result"
grid = output.to_pyvista()
px, py = grid.points[:, :2].T
fx, fy = grid.point_data["flux"][:, :2].T
figure, ax = plt.subplots(layout="constrained")
colors = ax.scatter(px, py, c=grid.point_data["solution"], cmap="viridis")
figure.colorbar(colors, ax=ax, label="Temperature")
ax.quiver(px, py, fx, fy, angles="xy", scale_units="xy", scale=30)
ax.set(xlabel="x", ylabel="y", aspect="equal")
figure.savefig("derived-field-export.png")
