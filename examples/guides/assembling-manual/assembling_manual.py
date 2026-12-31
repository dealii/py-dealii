# %% [markdown] id="intro"
# # How do I assemble with manual cell loops?
#
# Assemble the scalar Poisson stiffness matrix and a unit source on a
# small square. You need a Q1 space, its DoF sparsity, and a quadrature
# rule. The result is the system before treating boundary values.

# %% id="setup"
import dealii as d
import numpy as np

mesh = d.Triangulation()
d.GridGenerator.hyper_cube(mesh, 0.0, 1.0)
mesh.refine_global(1)
V = d.FunctionSpace(mesh, "Q", 1)
fe = d.FEValues(V, d.QGauss(2))
matrix = d.SparseMatrix(d.DoFTools.make_sparsity_pattern(V.dof_handler))
load = np.zeros(V.n_dofs)

# %% [markdown] id="quadrature"
# ## Integrate and scatter
#
# At quadrature point $q$, entry $(i,j)$ receives the dot product of
# the two shape gradients times `JxW[q]`. The unit load entry receives
# the value of shape function $i$ times the same weight. Row $i$ is
# the test index. The DoF map converts each local index to a global
# index so contributions from neighboring cells add at shared DoFs.

# %% id="result"
for cell in V.active_cells():
    fe.reinit(cell)
    indices = cell.dof_indices
    size = len(indices)
    local_matrix = np.zeros((size, size))
    local_load = np.zeros(size)
    for q, weight in enumerate(fe.JxW):
        gradients = [fe.shape_grad(i, q) for i in range(size)]
        for i in range(size):
            local_load[i] += fe.shape_value(i, q) * weight
            for j in range(size):
                local_matrix[i, j] += np.dot(gradients[i], gradients[j]) * weight

    for i, row in enumerate(indices):
        load[row] += local_load[i]
        for j, column in enumerate(indices):
            matrix.add(row, column, local_matrix[i, j])

print("Stiffness matrix of the last cell:")
print(local_matrix)

# %% [markdown] id="further-reading"
# See this loop in the [Step-3 Poisson tutorial](https://dealii.github.io/py-dealii/tutorials/step-3/#assemble-the-system),
# where the assembled system is then constrained and solved.
