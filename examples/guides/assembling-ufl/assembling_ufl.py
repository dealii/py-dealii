# %% [markdown] id="intro"
# # How do I assemble with UFL?
#
# Start with a mesh and a scalar Q1 space. The bilinear form `a` gives
# the stiffness matrix, and the linear form `L` gives the load for unit
# forcing. Both use `dx` to integrate over the domain.

# %% id="forms"
import dealii as d
import ufl

mesh = d.Triangulation()
d.GridGenerator.hyper_cube(mesh, 0.0, 1.0)
mesh.refine_global(1)
V = d.FunctionSpace(mesh, "Q", 1)
u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
L = v * ufl.dx

# %% [markdown] id="constraints"
# ## Assemble with a prescribed boundary value
#
# Set the boundary trace to 1. Assembling the constrained system lifts
# the prescribed values into the free right-hand side. It also retains
# the constraints so the solver can reconstruct the complete field.
# Use [raw assembly](https://dealii.github.io/py-dealii/reference/python/assemble/)
# when you need the matrix or load before applying boundary conditions.

# %% id="result"
bc = d.DirichletBC(V, 1.0, 0)
system = d.assemble_system(a, L, [bc], quadrature=d.QGauss(2))
print(f"Assembled {V.n_dofs} DoFs, including the prescribed boundary DoFs.")

# %% [markdown] id="further-reading"
# The [native adaptive Poisson tutorial](https://dealii.github.io/py-dealii/native-tutorials/adaptive-poisson/#notebook-solve)
# passes the equation `a == L` to `solve`, which assembles the system as
# part of the solve. The [Step-7 mixed boundary form](https://dealii.github.io/py-dealii/tutorials/step-7/#exact-data-and-weak-form)
# shows how an additional boundary integral enters the load.
