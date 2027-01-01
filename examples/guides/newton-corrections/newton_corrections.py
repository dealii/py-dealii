# %% [markdown] id="intro"
# # How do I apply Newton corrections explicitly?
#
# Minimize the area of a graph over the unit square with prescribed heights
# along its boundary. A fixed mesh makes it possible to inspect each
# correction of the minimal-surface problem.

# %% [markdown] id="state-and-correction-data"
# ## Prescribe the state and the correction
#
# Start with zero interior values and lift the prescribed boundary heights
# into the state. Every correction must have zero trace on that same
# boundary. Adding a damped correction then leaves the prescribed heights
# fixed. Both constraint sets retain any homogeneous hanging-node relations
# supplied by the layout. The uniform mesh in this example has none.

# %% id="setup"
import dealii as d
import numpy as np
import ufl

from dealii import assembly

mesh = d.Triangulation()
d.GridGenerator.hyper_cube(mesh)
mesh.refine_global(2)
V = d.FunctionSpace(mesh, "Q", 1)


def height(point):
    return 0.2 * np.sin(2 * np.pi * (point[0] + point[1]))

state_bc = d.DirichletBC(V, height, "on_boundary")
zero_bc = d.DirichletBC(V, 0.0, "on_boundary")
state_constraints = assembly.prepare_constraints(V, [state_bc])
correction_constraints = assembly.prepare_constraints(V, [zero_bc])

u = d.Function(V)
u.assign(assembly.apply_constraints(state_constraints, np.zeros(V.n_dofs)))
correction = d.Function(V)

# %% [markdown] id="differentiate-the-area"
# ## Differentiate the area
#
# The area density is $\sqrt{1+|\nabla u|^2}$. Its first variation gives the
# residual $R$ and its second variation gives the tangent $J$. Both forms
# refer to the same `u` throughout the loop. Calling `u.assign` updates the
# values seen by UFL while retaining that coefficient's identity.

# %% id="forms"
gradient = ufl.grad(u)
area = ufl.sqrt(1 + ufl.inner(gradient, gradient)) * ufl.dx
R = ufl.derivative(area, u, ufl.TestFunction(V))
J = ufl.derivative(R, u, ufl.TrialFunction(V))
rule = d.QGauss(4)

# %% [markdown] id="solve-and-update"
# ## Solve and update
#
# The [constrained assembly API](https://github.com/dealii/py-dealii/blob/main/docs/reference/python.md#quadrature-constraints-and-assembly)
# gives the free residual with zeros in constrained rows. Its vector norm
# is the norm of the free residual. Use the same homogeneous constraints
# for the tangent. Put the minus sign on the right-hand side once in the
# [assembled system](https://dealii.github.io/py-dealii/reference/python/assembledsystem/)
# for $J\,\delta u=-R$. The [linear solve](https://dealii.github.io/py-dealii/reference/python/solve/)
# uses conjugate gradients with SSOR and reconstructs the constrained
# increment. Add half of that increment to the current state.

# %% id="corrections"
damping = 0.5
max_updates = 6
tolerance = 1e-8
residual_history = []

for updates in range(max_updates + 1):
    residual = assembly.assemble_residual(R, correction_constraints, quadrature=rule)
    residual_norm = np.linalg.norm(residual)
    residual_history.append(residual_norm)
    print(f"{updates} updates: free residual {residual_norm:.6e}")
    if residual_norm <= tolerance or updates == max_updates:
        break

    tangent = assembly.assemble_tangent(J, correction_constraints, quadrature=rule)
    system = d.AssembledSystem(tangent, -residual, correction_constraints)
    d.solve(system, correction, solver="cg", preconditioner="ssor", omega=1.0, rtol=1e-12)
    u.assign(u.snapshot()[1] + damping * correction.snapshot()[1])

if residual_norm <= tolerance:
    print("The free residual reached the target.")
else:
    print("The demonstration reached its update limit before convergence.")

# %% [markdown] id="choose-the-driver"
# The bound on updates keeps the demonstration short. For a convergence
# run, use `d.solve(R == 0, u, [state_bc], J=J, quadrature=rule)` to let
# the high-level Newton driver choose a step by backtracking. Backtracking
# is useful when the starting state is far from equilibrium or a proposed
# update fails to reduce the residual.
