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

# %% [markdown] id="transfer-explanation"
# ### Transfer and warm-start on the refined mesh
#
# On the first transition, mark the mesh and prepare the transfer while
# the old field is readable. After refinement, redistribute the same
# element on its DoF handler. Recreate the boundary conditions for the
# new space and interpolate with those constraints. This places values
# on the new hanging nodes and restores the zero boundary values.
#
# The next CG solve uses the transferred function with
# `initial_guess="current"`. This argument chooses the starting vector
# while the new system's right-hand side still sets the relative tolerance.

# %% id="solve"
cycles = 8
transferred = None
for cycle in range(cycles):
    if transferred is None:
        V = d.FunctionSpace(tria, "Q", 2)
        u = d.Function(V)
        start = {}
    else:
        u = transferred
        V = u.function_space
        start = {"initial_guess": "current"}

    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    x = ufl.SpatialCoordinate(tria)
    k = ufl.conditional(ufl.lt(ufl.dot(x, x), 0.25), 20.0, 1.0)
    a = k * ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
    report = d.solve(a == v * ufl.dx, u, bcs=[d.DirichletBC(V, 0.0, 0)], quadrature=d.QGauss(3),
                     backend="cg", preconditioner="ssor", omega=1.2, rtol=1e-6,
                     atol=0.0, max_iterations=1000, **start)
    if transferred is not None:
        warm_iterations = report.iterations
        transferred = None
    if cycle == cycles - 1:
        break
    eta = d.KellyErrorEstimator.estimate(u, quadrature=d.QGauss(3))
    d.GridRefinement.refine_and_coarsen_fixed_number(
        tria, eta, refine_fraction=0.30, coarsen_fraction=0.03,
    )
    if cycle == 0:
        handler, element = V.dof_handler, V.finite_element
        transfer = d.SolutionTransfer(u)
        tria.prepare_coarsening_and_refinement()
        transfer.prepare()
        tria.execute_coarsening_and_refinement()
        handler.distribute_dofs(element)
        new_space = d.FunctionSpace(tria, element, handler)
        new_bcs = [d.DirichletBC(new_space, 0.0, 0)]
        transferred = transfer.interpolate(new_space, bcs=new_bcs)
    else:
        tria.execute_coarsening_and_refinement()

# %% id="warm-start-result"
print(f"CG iterations from the transferred field: {warm_iterations}.")

# %% id="result"
u.plot(show_edges=True)

# %% [markdown] id="further-reading"
# The [Python port of Step-6](https://dealii.github.io/py-dealii/tutorials/step-6/)
# shows how to assemble and scatter each local tensor explicitly.
