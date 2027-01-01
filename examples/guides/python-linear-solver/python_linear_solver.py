# %% [markdown] id="intro"
# # How do I write a Python linear solver?
#
# A custom solver receives the assembled matrix and right-hand side. It
# writes its result into a private algebraic vector. Here a small dense solve
# illustrates the interface. Use a sparse or iterative algorithm for larger
# problems.
#
# ## Implement the algebraic method
#
# Implement `solve(matrix, candidate, rhs, preconditioner)` and return a
# `LinearSolverResult`. The float64 candidate starts at zero and the RHS is
# read-only. This direct solve uses identity preconditioning.

# %% id="define-solver"
import dealii as d
import numpy as np
import ufl


class DenseSolver:
    def solve(self, matrix, candidate, rhs, preconditioner):
        basis = np.eye(matrix.shape[1])
        dense = np.column_stack([matrix @ column for column in basis])
        candidate[:] = np.linalg.solve(dense, rhs)
        return d.LinearSolverResult(converged=True, iterations=1)


# %% [markdown] id="assemble-and-solve"
# ## Solve a constrained equation
#
# Use the solver through `solver=` or `linear_solver=`. The assembly layer
# lifts the prescribed boundary value into the algebraic RHS. After your
# method returns, py-dealii checks the residual and reconstructs the
# prescribed values in the solution field.

# %% id="solve"
mesh = d.Triangulation()
d.GridGenerator.hyper_cube(mesh)
mesh.refine_global(2)
V = d.FunctionSpace(mesh, "Q", 1)
u = d.Function(V)
trial, test = ufl.TrialFunction(V), ufl.TestFunction(V)
a = ufl.inner(ufl.grad(trial), ufl.grad(test)) * ufl.dx
L = test * ufl.dx
bcs = [d.DirichletBC(V, 1.0, "on_boundary")]

report = d.solve(a == L, u, bcs=bcs, solver=DenseSolver())
print(f"Converged in {report.iterations} solve. Residual {report.algebraic_residual_norm:.2e}.")
