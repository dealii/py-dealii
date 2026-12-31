# %% [markdown] id="intro"
# # Solve reaction–diffusion on a tilted surface
#
# Use a two-dimensional triangulation embedded in three-dimensional space.
# The diffusion operator acts along the surface, even though its gradient
# has three Cartesian components.

# %% id="tilted-mesh"
import dealii as d
import numpy as np
import ufl

surface = d.Dimensions(2, 3)
patch = surface.Triangulation()
surface.GridGenerator.parallelogram(patch, (0., 0., 0.), (1., 0., 1.), (0., 1., 0.))
patch.refine_global(1)
V = surface.FunctionSpace(patch, "Q", 1)

# %% [markdown] id="surface-solve"
# ## Assemble and solve on the surface
#
# Solve $(-\Delta_\Gamma + I)u=f$ with the boundary value $f=1+x+y$.
# This function is affine along the patch, so its surface Laplacian vanishes.
# Integrating with `dx` on this mesh uses the surface area element.

# %% id="reaction-diffusion"
p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
x = ufl.SpatialCoordinate(patch)
dx = ufl.dx(domain=patch)
f = 1 + x[0] + x[1]
a = (ufl.inner(ufl.grad(p), ufl.grad(v)) + p * v) * dx
bc = surface.DirichletBC(V, f, "on_boundary")
rule = surface.QGauss(3)
system = surface.assemble_system(a, f * v * dx, [bc], quadrature=rule)
solution = surface.Function(V)
report = surface.solve(system, solution, backend="gmres")

# %% [markdown] id="surface-result"
# The patch has area $\sqrt{2}$. Its center is at $(0.5, 0.5, 0.5)$,
# where the solution has the value $2$.

# %% id="show-center"
area = surface.assemble(1 * dx, quadrature=rule)
points = surface.DoFTools.map_dofs_to_support_points(V.dof_handler)
center = np.argmin(np.sum((points - (0.5, 0.5, 0.5))**2, axis=1))
print(f"Surface area: {area:.6f}")
print(f"Solution at the center: {solution.snapshot()[1][center]:.6f}")
