# %% [markdown] id="intro"
# # Step 3 · Solving the Poisson equation
#
# Solve $-\Delta u=1$ on $[-1,1]^2$ with $u=0$ on the boundary.
# Multiplying by $v$ and integrating by parts gives
# $\int_\Omega \nabla v\cdot\nabla u=\int_\Omega v$ for test functions
# that vanish on the boundary.
#
# Use bilinear Q1 elements. Each mesh vertex has one degree of freedom.

# %% id="setup"
import dealii as d
import numpy as np

mesh = d.Triangulation()
d.GridGenerator.hyper_cube(mesh, -1.0, 1.0)
mesh.refine_global(5)
V = d.FunctionSpace(mesh, "Q", 1)
dofs = V.dof_handler

# %% [markdown] id="explicit-notes"
# ## Assemble the system
#
# On each cell, evaluate the basis functions and gradients at two Gauss
# points per direction. The weight `JxW` includes the Jacobian determinant.
# Row $i$ is the test function and column $j$ is the trial function.
# Use the cell's global DoF indices to scatter its matrix and right-hand
# side. Contributions from neighboring cells add to the same entries.

# %% id="explicit-assembly"
def cell_contributions(fe, cell):
    fe.reinit(cell)
    n = len(cell.dof_indices)
    matrix, load = np.zeros((n, n)), np.zeros(n)
    for q, weight in enumerate(fe.JxW):
        gradients = [fe.shape_grad(i, q) for i in range(n)]
        for i in range(n):
            load[i] += fe.shape_value(i, q) * weight
            for j in range(n):
                matrix[i, j] += np.dot(gradients[i], gradients[j]) * weight
    return matrix, load


fe = d.FEValues(V, d.QGauss(2))
matrix = d.SparseMatrix(d.DoFTools.make_sparsity_pattern(dofs))
load = np.zeros(V.n_dofs)
for cell in V.active_cells():
    local_matrix, local_load = cell_contributions(fe, cell)
    for i, row in enumerate(cell.dof_indices):
        load[row] += local_load[i]
        for j, column in enumerate(cell.dof_indices):
            matrix.add(row, column, local_matrix[i, j])

# %% [markdown] id="elimination-notes"
# ## Impose the boundary values and solve
#
# Boundary ID 0 marks the outside of the square. Interpolate the prescribed
# value there and eliminate the corresponding rows and columns. Use
# conjugate gradients on the resulting system.

# %% id="elimination"
u = d.Function(V)
boundary = d.VectorTools.interpolate_boundary_values(dofs, 0, 0.0)
d.MatrixTools.apply_boundary_values(boundary, matrix, u, load)
report = d.solve(matrix, u, load, backend="cg", preconditioner="identity", rtol=1e-6)
print(f"{mesh.n_active_cells()} cells, {V.n_dofs} DoFs, {report.iterations} CG iterations")

# %% [markdown] id="output-notes"
# ## Export and view the solution
#
# The solution vanishes at the edges and reaches its maximum near
# the center. The VTU file contains the same field for inspection
# in a VTK-compatible viewer.

# %% id="vtu"
d.write_vtu("solution.vtu", solution=u)

# %% id="field"
u.plot(title="Poisson solution")
