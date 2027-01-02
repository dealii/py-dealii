# %% [markdown] id="intro"
# # Step-12 · Transport a discontinuous field
#
# On the unit square, the velocity turns counterclockwise around the
# origin. On inflow, prescribe one to the left of $x=1/2$ and zero to its
# right. The transported jump follows the flow. Discontinuous Q1
# elements give each cell its own trace on a shared face.

# %% id="setup"
import matplotlib.pyplot as plt
import ufl

import dealii as d

tria = d.Triangulation()
d.GridGenerator.hyper_cube(tria)
tria.refine_global(3)
rule = d.QGauss(2)

# %% [markdown] id="upwind-flux"
# ## Choose a single upwind flux
#
# Use the outward normal of the plus cell for both traces.
# When $b=\beta^+\cdot n^+$ is positive, the flux carries the plus
# value across the face. When $b$ is negative, it carries the minus
# value in the opposite direction. Multiplying by $[v]=v^+-v^-$
# gives the two cells equal and opposite fluxes. At the exterior,
# a positive speed multiplies the interior value, and a negative
# speed uses the prescribed incoming value on the right-hand side.

# %% id="forms"
def transport_forms(V):
    mesh = V.triangulation
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    x, y = ufl.SpatialCoordinate(mesh)
    radius = ufl.sqrt(x*x + y*y)
    scale = ufl.conditional(ufl.gt(radius, 1e-10), radius, 1.0)
    beta = ufl.as_vector((-y, x)) / scale
    g = ufl.conditional(ufl.lt(x, 0.5), 1.0, 0.0)

    n = ufl.FacetNormal(mesh)
    b = ufl.dot(beta("+"), n("+"))
    upwind = ufl.conditional(ufl.gt(b, 0), u("+"), u("-"))
    c = ufl.dot(beta, n)
    outflow = ufl.conditional(ufl.gt(c, 0), c, 0)
    inflow = ufl.conditional(ufl.lt(c, 0), -c, 0)

    a = (-u * ufl.dot(beta, ufl.grad(v)) * ufl.dx
         + b * upwind * ufl.jump(v) * ufl.dS
         + outflow * u * v * ufl.ds)
    L = inflow * g * v * ufl.ds
    return a, L

# %% [markdown] id="adaptation"
# ## Follow the transported jump
#
# GMRES uses BlockSSOR with one block per cell. The indicator
# $h^2|\nabla_h u|$ uses a reconstructed gradient across neighboring
# cells. Mark 30% for refinement and 10% for coarsening. This lesson
# shows three solves from the six-solve reference study.

# %% id="solve"
data = d.SolverGMRES.AdditionalData()
data.max_basis_size = 100

for cycle in range(3):
    V = d.FunctionSpace(tria, "DG", 1)
    a, L = transport_forms(V)
    solution = d.Function(V)
    d.solve(a == L, solution, quadrature=rule, solver="gmres", additional_data=data,
            preconditioner="block_ssor", rtol=1e-6, atol=0.0, max_iterations=1000)
    if cycle < 2:
        eta = tria.cell_diameters()**2 * d.DerivativeApproximation.approximate_gradient(solution)
        d.GridRefinement.refine_and_coarsen_fixed_number(
            tria, eta, refine_fraction=0.30, coarsen_fraction=0.10,
        )
        tria.execute_coarsening_and_refinement()

# %% id="result"
fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
ax.imshow(solution.plot(show_edges=True, title="Transported DG field"))
ax.set_axis_off()
plt.show()
