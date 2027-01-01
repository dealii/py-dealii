# %% [markdown] id="intro"
# # Step-11 · Fix the constant in a Neumann problem
#
# On the unit disk, solve $-\Delta u=-2$ with outward normal derivative
# $\partial_n u=1$. Adding a constant leaves every gradient unchanged,
# so the weak equation alone cannot choose the solution's constant.
# We use continuous Q1 elements on a uniformly refined disk and a
# quadratic mapping for the curved boundary.

# %% id="problem"
import matplotlib.pyplot as plt
import ufl

import dealii as d

tria = d.Triangulation()
d.GridGenerator.hyper_ball(tria)
tria.refine_global(3)
mapping = d.MappingQ(2)
V = d.FunctionSpace(tria, "Q", 1)

p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
a = ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
L = -2 * v * ufl.dx + v * ufl.ds

# %% [markdown] id="boundary-sum"
# ## Set the sum of boundary values to zero
#
# The first boundary value is the negative sum of all the others.
# It can be nonzero. This single algebraic relation gives a zero
# unweighted sum over the boundary DoFs and fixes the constant.
# The solve uses the closed constraint set and reconstructs the
# first boundary value from the solved values.

# %% id="solve"
dh = V.dof_handler
ids = d.DoFTools.extract_boundary_dofs(dh)
constraints = d.AffineConstraints(dh)
constraints.add_constraint(ids[0], ids[1:], weights=-1.0)
constraints.close()

u = d.Function(V)
d.solve(a == L, u, constraints=constraints, mapping=mapping,
        quadrature=d.QGauss(2), solver="cg", preconditioner="ssor",
        omega=1.2, rtol=0.0, atol=1e-12, max_iterations=1000)

# %% id="result"
fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
ax.imshow(u.plot(mapping=mapping, title="Neumann solution on the disk"))
ax.set_axis_off()
plt.show()
