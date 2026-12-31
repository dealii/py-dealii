# %% [markdown] id="intro"
# # Step-9 · Stabilized advection with weak inflow
#
# Transport a scalar field through $[-1,1]^2$ with velocity
# $\beta(x,y)=(2,\,1+0.8\sin(8\pi x))$. The source is nonzero only
# in a small disk near the inflow corner. The velocity points into the
# square on the left and bottom edges and out on the other two edges.

# %% id="setup"
from math import pi

import dealii as d
import ufl

tria = d.Triangulation()
d.GridGenerator.hyper_cube(tria, -1.0, 1.0)
tria.refine_global(3)
rule = d.QGauss(6)

# %% [markdown] id="stabilization-and-inflow"
# ## Test along the flow and impose the incoming trace
#
# For the volume term use the streamline test
# $w=v+0.1h\,\beta\cdot\nabla v$, where $h$ is the diameter of the
# current cell. Testing the source with the same $w$ is part of the
# stabilization. On the boundary use $v$ and the weight
# $c=\max(-\beta\cdot n,0)$, so only incoming flow contributes.
# The weak term $cvu$ balances the prescribed inflow $cvg$.

# %% id="forms"
def advection_forms(V):
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    mesh = V.triangulation
    x, y = ufl.SpatialCoordinate(mesh)
    beta = ufl.as_vector((2.0, 1.0 + 0.8 * ufl.sin(8.0 * pi * x)))
    distance_squared = (x + 0.75)**2 + (y + 0.75)**2
    source = ufl.conditional(ufl.lt(distance_squared, 0.1**2), 10.0, 0.0)
    radius_squared = x*x + y*y
    inflow = ufl.exp(5.0 * (1.0 - radius_squared)) * ufl.sin(16.0 * pi * radius_squared)

    h = ufl.CellDiameter(mesh)
    w = v + 0.1 * h * ufl.dot(beta, ufl.grad(v))
    bn = ufl.dot(beta, ufl.FacetNormal(mesh))
    c = ufl.conditional(ufl.lt(bn, 0.0), -bn, 0.0)
    a = w * ufl.dot(beta, ufl.grad(u)) * ufl.dx + c * v * u * ufl.ds
    L = w * source * ufl.dx + c * v * inflow * ufl.ds
    return a, L

# %% [markdown] id="adaptive-cycle"
# ## Solve and refine around transported features
#
# Use continuous Q5 elements and six Gauss points per direction. The
# nonsymmetric system is solved by GMRES with Jacobi preconditioning.
# The indicator weights the reconstructed cellwise gradient norm by
# $h^{1+\mathrm{dim}/2}=h^2$. Rebuild the space and forms after adaptation.
# This lesson shows three solves from the original ten-solve study.

# %% id="solve"
for cycle in range(3):
    V = d.FunctionSpace(tria, "Q", 5)
    a, L = advection_forms(V)
    solution = d.Function(V)
    d.solve(a == L, solution, quadrature=rule, backend="gmres", preconditioner="jacobi",
            omega=1.0, rtol=1e-10, atol=0.0, max_iterations=max(1000, V.n_dofs // 10))
    if cycle < 2:
        grad_norm = d.DerivativeApproximation.approximate_gradient(solution)
        eta = tria.cell_diameters()**2 * grad_norm
        d.GridRefinement.refine_and_coarsen_fixed_number(
            tria, eta, refine_fraction=0.30, coarsen_fraction=0.03,
        )
        tria.execute_coarsening_and_refinement()

# %% id="result"
solution.plot(show_edges=True, title="Transported field after adaptive refinement")
