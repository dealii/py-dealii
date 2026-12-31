# %% [markdown] id="intro"
# # Step 6 extension · Transfer a solution and start CG from it
#
# Use the Step 6 disk problem to move a field through one adaptive mesh
# change, then start CG from the transferred field. Run this notebook or
# run `python solution_transfer.py` with the installed runtime and compiler.
#
# ## Solve on the starting mesh
#
# Use Q2 on the globally refined disk. The coefficient is $20$ inside
# $x^2+y^2<1/4$ and $1$ elsewhere, with forcing $1$ and zero boundary values.

# %% id="disk"
import ufl

import dealii as d


CG_OPTIONS = dict(backend="cg", preconditioner="ssor", omega=1.2,
                  rtol=1e-6, atol=0., max_iterations=1000)


def assemble_problem(space, bcs, *, cache_dir=None):
    p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    x = ufl.SpatialCoordinate(space.triangulation)
    k = ufl.conditional(ufl.lt(ufl.dot(x, x), 0.25), 20., 1.)
    a = k * ufl.inner(ufl.grad(v), ufl.grad(p)) * ufl.dx
    return d.assemble_system(a, v * ufl.dx, bcs, mapping=d.MappingQ1(),
                             quadrature=d.QGauss(3), cache_dir=cache_dir)


tria = d.Triangulation()
d.GridGenerator.hyper_ball(tria)
tria.refine_global(1)
space = d.FunctionSpace(tria, "Q", 2)
old_field = d.Function(space)
d.solve(assemble_problem(space, [d.DirichletBC(space, 0., 0)]), old_field, **CG_OPTIONS)
indicators = d.KellyErrorEstimator.estimate(
    old_field, mapping=d.MappingQ1(), quadrature=d.QGauss(3),
)
d.GridRefinement.refine_and_coarsen_fixed_number(
    tria, indicators, refine_fraction=0.30, coarsen_fraction=0.03,
)
old_cells, old_dofs = tria.n_active_cells(), space.n_dofs

# %% [markdown] id="disk-explanation"
# ## Transfer to the adapted mesh
#
# Prepare the transfer while the old field is readable. After the mesh
# change, redistribute the same element on the original DoFHandler. Build
# boundary data for the new space before interpolation, which restores the
# hanging-node and boundary constraints. Old fields and indicators belong
# to the previous mesh and become stale.
#
# See the [transfer API](https://dealii.github.io/py-dealii/reference/python/#solution-transfer).

# %% id="disk-transfer"
def transfer_to_adapted_space(field):
    space = field.function_space
    mesh, handler, element = space.triangulation, space.dof_handler, space.finite_element
    transfer = d.SolutionTransfer(field)
    mesh.prepare_coarsening_and_refinement()
    transfer.prepare()
    mesh.execute_coarsening_and_refinement()
    handler.distribute_dofs(element)
    return transfer, d.FunctionSpace(mesh, element, handler)


transfer, new_space = transfer_to_adapted_space(old_field)
bcs = [d.DirichletBC(new_space, 0., 0)]
transferred = transfer.interpolate(new_space, bcs=bcs)

# %% id="transfer-results"
print(f"One mesh change: {old_cells} → {tria.n_active_cells()} cells, "
      f"{old_dofs} → {new_space.n_dofs} DoFs.")

# %% id="transfer-plot"
transferred.plot(show_edges=True)

# %% [markdown] id="start-explanation"
# ## Start CG from the transferred field
#
# The starting field contains physical values, including interpolated
# hanging-node values. With `initial_guess="current"`, CG takes its free
# entries and initializes constrained entries from their diagonal equations.
# The tolerance is still based on the new system's right-hand side.
#
# See the [solver report API](https://dealii.github.io/py-dealii/reference/python/#solves-and-reports).

# %% id="warm-start"
system = assemble_problem(new_space, bcs)
solution = d.Function(new_space).assign(transferred.snapshot()[1])
report = d.solve(system, solution, initial_guess="current", **CG_OPTIONS)
print(f"CG iterations from the transferred field: {report.iterations}")
