# %% [markdown] id="intro"
# # How do I assemble with native WorkStream?
#
# Use WorkStream when both forms compile to native UFL kernels and you want
# deal.II to traverse the mesh and scatter the system. Assemble the Poisson
# operator and source on a locally refined square in one call.

# %% id="setup"
import dealii
import ufl

d = dealii.Dimensions(2)
mesh = d.Triangulation()
d.GridGenerator.hyper_cube(mesh, 0., 1.)
mesh.refine_global(1)
next(iter(mesh.active_cells())).set_refine_flag()
mesh.execute_coarsening_and_refinement()

V = d.FunctionSpace(mesh, "Q", 1)
u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
L = v * ufl.dx
bcs = [d.DirichletBC(V, 0., "on_boundary")]

# %% [markdown] id="assemble"
# ## Prepare the target and assemble
#
# Prepare the constraints with the same mapping as the local assembler. This
# is where any Python callback supplying boundary values runs. The assembly
# call itself snapshots discrete coefficients once, visits every active cell,
# and includes each matching exterior face term. deal.II owns the worker
# scratch, traversal, and constrained scatter. Use the cell-by-cell interface
# for cases that need Python logic or additional tensors inside the loop.
#
# Set DEAL_II_NUM_THREADS before starting Python or launching the notebook
# kernel to set the thread limit. Counts and performance depend on the
# deal.II build and available CPUs.

# %% id="solve"
mapping = d.MappingQ1()
target = d.prepare_constraints(V, bcs, mapping=mapping)
assembler = d.LocalAssembler(a, L, mapping=mapping, quadrature=d.QGauss(2))
system = assembler.assemble_workstream(target)
solution = d.Function(V)
report = d.solve(system, solution, backend="cg")

print("Assembled system size:", system.matrix.shape[0])
print("Solved Poisson system:", report.converged)
