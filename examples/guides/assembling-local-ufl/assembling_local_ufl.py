# %% [markdown] id="intro"
# # How do I assemble with UFL cell tensors?
#
# Assemble Poisson diffusion with a unit source and prescribed values on the
# square boundary. Refine one cell to introduce hanging nodes along the
# coarse–fine interfaces.

# %% id="setup"
import dealii as d
import ufl

mesh = d.Triangulation()
d.GridGenerator.hyper_cube(mesh, 0.0, 1.0)
mesh.refine_global(1)
next(iter(mesh.active_cells())).set_refine_flag()
mesh.execute_coarsening_and_refinement()

V = d.FunctionSpace(mesh, "Q", 1)
u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
x, y = ufl.SpatialCoordinate(mesh)
a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
L = v * ufl.dx
bcs = [d.DirichletBC(V, 1 + x + 2 * y, "on_boundary")]

# %% [markdown] id="cell-tensors"
# ## Integrate locally and scatter with constraints
#
# The local assembler integrates both forms on the current cell. Inspect
# a tensor entry before adding the cell's contribution. Use the same
# geometry mapping for local integration and constrained scatter.
#
# The system assembler distributes a hanging DoF to its coarse neighbors
# and incorporates the prescribed values in the load during scatter.
# After the last cell, finalize the system once. It is ready to solve
# without applying the boundary values again.

# %% id="result"
mapping = d.MappingQ1()
rule = d.QGauss(2)
local = d.LocalAssembler(a, L, mapping=mapping, quadrature=rule)
builder = d.SystemAssembler(V, bcs=bcs, mapping=mapping)

for cell in V.active_cells():
    Ke, be = local.assemble(cell)
    builder.add(cell, Ke, be)

system = builder.finalize()
print("Last cell stiffness entry:", Ke[0, 0])
print("Assembled system size:", system.matrix.shape[0])
