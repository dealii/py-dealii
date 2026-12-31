# %% [markdown] id="intro"
# # Adaptive Poisson on a disk
#
# Solve $-\nabla\cdot(k\nabla u)=1$ on the unit disk with $u=0$ on its
# boundary. The coefficient $k$ is 20 inside radius $1/2$ and 1 outside.
# The jump calls for a finer mesh in parts of the disk.
#
# The problem comes from [deal.II Step-6](https://dealii.org/9.8.0/doxygen/deal.II/step_6.html).

# %% id="setup"
import dealii as d
import ufl

tria = d.Triangulation()
d.GridGenerator.hyper_ball(tria)
tria.refine_global(1)

# %% [markdown] id="adaptation"
# ## Solve, estimate, mark and refine
#
# Each mesh change requires a new function space. After the last solve,
# keep that mesh so the field and the plotted edges refer to the same grid.

# %% id="solve"
cycles = 8
for cycle in range(cycles):
    V = d.FunctionSpace(tria, "Q", 2)
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    x = ufl.SpatialCoordinate(tria)
    k = ufl.conditional(ufl.lt(ufl.dot(x, x), 0.25), 20.0, 1.0)
    a = k * ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
    u = d.Function(V)
    d.solve(a == v * ufl.dx, u, bcs=[d.DirichletBC(V, 0.0, 0)], quadrature=d.QGauss(3),
            backend="cg", preconditioner="ssor", omega=1.2, rtol=1e-6,
            atol=0.0, max_iterations=1000)
    if cycle == cycles - 1:
        break
    eta = d.KellyErrorEstimator.estimate(u, quadrature=d.QGauss(3))
    d.GridRefinement.refine_and_coarsen_fixed_number(
        tria, eta, refine_fraction=0.30, coarsen_fraction=0.03,
    )
    tria.execute_coarsening_and_refinement()

# %% id="result"
u.plot(show_edges=True)

# %% [markdown] id="further-reading"
# The [Python port of Step-6](https://dealii.github.io/py-dealii/tutorials/step-6/)
# shows how to assemble and scatter each local tensor explicitly.
