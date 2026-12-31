# %% [markdown] id="intro"
# # Step-6 · Adaptive refinement and hanging nodes
#
# Solve diffusion on the disk. When a cell is refined beside a coarser
# neighbor, its new edge DoFs must agree with the coarse trace. A
# constraint-aware scatter incorporates these hanging-node relations as
# it adds each cell matrix and load.

# %% id="setup"
import dealii as d
import matplotlib.pyplot as plt
import ufl

mesh = d.Triangulation()
d.GridGenerator.hyper_ball(mesh)
mesh.refine_global(1)
mapping = d.MappingQ1()
rule = d.QGauss(3)

# %% [markdown] id="assembly-explanation"
# ## Assemble and adapt
#
# The coefficient drops from 20 to 1 at radius 0.5. We assemble the
# same weak form on every mesh. The local assembler computes the cell
# tensor and load, and the system assembler scatters them while applying
# hanging-node and homogeneous Dirichlet constraints. After solving,
# the Kelly indicator measures jumps of the normal derivative between
# cells and supplies the marks for the next mesh.

# %% id="adaptive-driver"
x = ufl.SpatialCoordinate(mesh)
k = ufl.conditional(ufl.lt(ufl.dot(x, x), 0.25), 20.0, 1.0)

for cycle in range(3):
    V = d.FunctionSpace(mesh, "Q", 2)
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = k * ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
    L = v * ufl.dx
    bc = d.DirichletBC(V, 0.0, 0)

    local = d.LocalAssembler(a, L, mapping=mapping, quadrature=rule)
    builder = d.SystemAssembler(V, [bc], mapping=mapping)
    for cell in V.active_cells():
        matrix, load = local.assemble(cell)
        builder.add(cell, matrix, load)

    solution = d.Function(V)
    d.solve(builder.finalize(), solution, backend="cg", preconditioner="ssor",
            omega=1.2, rtol=1e-6, atol=0.0, max_iterations=1000)
    if cycle < 2:
        indicator = d.KellyErrorEstimator.estimate(solution, mapping=mapping, quadrature=rule)
        d.GridRefinement.refine_and_coarsen_fixed_number(
            mesh, indicator, refine_fraction=0.30, coarsen_fraction=0.03,
        )
        mesh.execute_coarsening_and_refinement()

# %% [markdown] id="output-explanation"
# ## Solution on the adapted grid
#
# This short run shows the first two changes of mesh. Cells near the
# coefficient jump are refined where the indicator is largest.

# %% id="solution-and-indicator"
fig, ax = plt.subplots()
ax.imshow(solution.plot(title="Diffusion on the adapted disk"))
ax.set_axis_off()
plt.show()

# %% [markdown] id="further-reading"
# The [native adaptive Poisson tutorial](https://dealii.github.io/py-dealii/native-tutorials/adaptive-poisson/)
# solves the same problem with global UFL assembly. Its loop leaves the
# local integration and constrained scatter to the solver.
