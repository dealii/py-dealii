# %% [markdown] id="intro"
# # Assemble a boundary load with WorkStream
#
# Solve Laplace's equation on a locally refined unit square. Fix the value
# to zero at the left edge, apply an outward normal derivative of one on
# the right edge, and use zero flux on the top and bottom. The solution is
# $u(x,y)=x$.

# %% id="tagged-mesh"
import dealii
import ufl

d = dealii.Dimensions(2)
mesh = d.Triangulation()
d.GridGenerator.subdivided_hyper_rectangle(mesh, (2, 2), (0., 0.), (1., 1.), colorize=True)
next(iter(mesh.active_cells())).set_refine_flag()
mesh.execute_coarsening_and_refinement()
V = d.FunctionSpace(mesh, "Q", 1)

# %% [markdown] id="workstream-assembly"
# ## Assemble the tagged boundary load and solve
#
# The colored rectangle uses boundary IDs 0 and 1 for the left and right
# edges. The form has only a cell contribution on the left-hand side and
# a right-edge contribution on the right-hand side. WorkStream assembles
# both into one constrained system. Hanging nodes on the locally refined
# grid are included in the prepared constraints.

# %% id="assemble-and-solve"
p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
a = ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
L = v * ufl.ds(1)
bc = d.DirichletBC(V, 0., 0)
mapping = d.MappingQ1()
constraints = d.prepare_constraints(V, [bc], mapping=mapping)
assembler = d.LocalAssembler(a, L, mapping=mapping, quadrature=d.QGauss(2))
system = assembler.assemble_workstream(constraints)
solution = d.Function(V)
report = d.solve(system, solution, backend="cg")

# %% [markdown] id="boundary-result"
# The nodal values range from zero at the left edge to one at the right.

# %% id="show-range"
values = solution.snapshot()[1]
print(f"Active cells: {mesh.n_active_cells()}")
print(f"Nodal range: [{values.min():.6f}, {values.max():.6f}]")
