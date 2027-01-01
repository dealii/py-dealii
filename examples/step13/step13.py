# %% [markdown] id="intro"
# # Step-13 · Swap the refinement strategy
#
# What changes at a single observation point when we replace uniform
# refinement with Kelly refinement? We solve Poisson's equation on
# $[-1,1]^2$ with continuous Q1 elements. The exact field
# $u(x,y)=\exp(x+\sin(10y+5x^2))$ gives the boundary trace and the load
# $-\Delta u$. We observe the solution at $(0.5,0.5)$.

# %% id="poisson"
import matplotlib.pyplot as plt
import ufl

import dealii as d


def initial_mesh():
    tria = d.Triangulation()
    d.GridGenerator.hyper_cube(tria, -1.0, 1.0)
    tria.refine_global(2)
    return tria


def exact_field(tria):
    x, y = ufl.SpatialCoordinate(tria)
    return ufl.exp(x + ufl.sin(10 * y + 5 * x**2))


def solve_poisson(tria):
    V = d.FunctionSpace(tria, "Q", 1)
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    exact = exact_field(tria)
    a = ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
    L = -ufl.div(ufl.grad(exact)) * v * ufl.dx
    u = d.Function(V)
    bc = d.DirichletBC(V, d.SpatialFunction.from_ufl(exact), "on_boundary")
    d.solve(a == L, u, bcs=[bc], quadrature=d.QGauss(4), solver="cg",
            preconditioner="ssor", omega=1.2, rtol=0.0, atol=1e-11, max_iterations=1000)
    return u


# %% [markdown] id="strategies"
# ## Two ways to refine
#
# Uniform refinement splits every active cell. Kelly refinement estimates
# the gradient jumps with two Gauss points on each face. It marks 30% of
# cells for refinement and 3% for coarsening by fixed number.

# %% id="refine"
def uniform(tria, u):
    tria.refine_global(1)


def kelly(tria, u):
    eta = d.KellyErrorEstimator.estimate(u, quadrature=d.QGauss(2))
    d.GridRefinement.refine_and_coarsen_fixed_number(
        tria, eta, refine_fraction=0.30, coarsen_fraction=0.03,
    )
    tria.execute_coarsening_and_refinement()


# %% [markdown] id="simulation-loop"
# ## Observe before changing the mesh
#
# Each solve builds a field on the current grid. Observe it before the
# next refinement invalidates its layout. The observer retains just
# the DoF count and point error. Both runs use a short teaching budget:
# at most seven solves, stopping after the first solve with at least
# 1,000 DoFs.

# %% id="simulation"
def run(tria, solve, refine, observe, *, cycles, stop=None):
    if cycles < 1:
        raise ValueError("cycles must be positive")
    for cycle in range(cycles):
        u = solve(tria)
        observe(u)
        if cycle + 1 == cycles or (stop is not None and stop(u)):
            return u
        refine(tria, u)


uniform_mesh, kelly_mesh = initial_mesh(), initial_mesh()
x0 = (0.5, 0.5)
exact_at_point = d.SpatialFunction.from_ufl(exact_field(uniform_mesh)).value(x0)


def observe_in(history):
    def observe(u):
        history.append((u.function_space.n_dofs, abs(u.at(x0) - exact_at_point)))
    return observe


def reached_budget(u):
    return u.function_space.n_dofs >= 1000


uniform_history, kelly_history = [], []
uniform_u = run(uniform_mesh, solve_poisson, uniform, observe_in(uniform_history),
                cycles=7, stop=reached_budget)
kelly_u = run(kelly_mesh, solve_poisson, kelly, observe_in(kelly_history),
              cycles=7, stop=reached_budget)


# %% [markdown] id="comparison"
# ## Where did the extra cells go?
#
# The two meshes show where each strategy spends its degrees of freedom.
# The error at the marked point can rise after a refinement. Kelly marks
# cells by a global error indicator rather than by their effect on this
# particular point.

# %% id="result"
fig = plt.figure(figsize=(8, 6), layout="constrained")
grid = fig.add_gridspec(2, 2, height_ratios=(1.25, 1))
for column, (label, mesh, u) in enumerate((
    ("Uniform", uniform_mesh, uniform_u),
    ("Kelly", kelly_mesh, kelly_u),
)):
    ax = fig.add_subplot(grid[0, column])
    mesh.plot(ax=ax)
    ax.plot(*x0, marker="x", color="crimson", markersize=7, zorder=3)
    ax.set(title=f"{label} · {u.function_space.n_dofs:,} DoFs",
           xlim=(-1.05, 1.05), ylim=(-1.05, 1.05), aspect="equal")
    ax.set_xticks((-1, 0, 1))
    ax.set_yticks((-1, 0, 1))

ax = fig.add_subplot(grid[1, :])
ax.loglog(*zip(*uniform_history), "o-", label="Uniform")
ax.loglog(*zip(*kelly_history), "s--", label="Kelly")
ax.set(xlabel="Degrees of freedom", ylabel="Absolute error at (0.5, 0.5)")
ax.grid(alpha=0.25)
ax.legend()
plt.show()
