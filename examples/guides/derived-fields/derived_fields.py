# %% [markdown] id="intro"
# # Export gradients and fluxes with DataOut
#
# Start with a scalar `Function` on a Q2 space and a conductivity. This
# example assigns the quadratic $u=x^2+2xy+3y^2$ to its support points so
# the export needs no PDE solve.

# %% id="quadratic-output"
import dealii as d
import matplotlib.pyplot as plt
import ufl

mesh = d.Triangulation()
d.GridGenerator.hyper_cube(mesh, 0.0, 1.0)
V = d.FunctionSpace(mesh, "Q", 2)
x, y = d.DoFTools.map_dofs_to_support_points(V.dof_handler).T
u = d.Function(V).assign(x*x + 2*x*y + 3*y*y)

# %% [markdown] id="export-fields"
# ## Export the field and its flux
#
# Set $k=1+x$ and pass the UFL expressions to `DataOut`. The output
# evaluates $\nabla u$ and $-k\nabla u$ at the patch points. It does not
# project either expression into a new finite-element space. The VTU file
# names the arrays `solution`, `gradient` and `flux`.
# [Step 3 exports the scalar field to VTU](https://dealii.github.io/py-dealii/tutorials/step-3/#export-and-view-the-solution).

# %% id="export"
coordinate = ufl.SpatialCoordinate(mesh)
gradient = ufl.grad(u)
flux = -(1 + coordinate[0]) * gradient
out = d.DataOut(solution=u, gradient=gradient, flux=flux)
out.write_vtu("fields.vtu")

# %% [markdown] id="figure-notes"
# ## Inspect the sampled vectors
#
# The colors show the solution at the Q2 nodes, including the edge
# midpoints and center. The arrows show the flux at those same points.
# Planar vectors have a zero third component in the exported grid.

# %% id="figure"
grid = out.to_pyvista()
px, py = grid.points[:, :2].T
fx, fy = grid.point_data["flux"][:, :2].T
figure, ax = plt.subplots(layout="constrained")
colors = ax.scatter(px, py, c=grid.point_data["solution"], cmap="viridis")
figure.colorbar(colors, ax=ax, label="Solution u")
ax.quiver(px, py, fx, fy, angles="xy", scale_units="xy", scale=30)
ax.set(xlabel="x", ylabel="y", aspect="equal")
figure.savefig("derived-fields.png")
