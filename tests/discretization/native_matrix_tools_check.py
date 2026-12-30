"""Compare the binding with a direct deal.II MatrixTools program."""

import subprocess
import sys

import numpy as np

import _native as native


reference = subprocess.check_output([sys.argv[1]], text=True).splitlines()
before_matrix, before_solution, before_rhs, after_matrix, after_solution, after_rhs = (
    np.fromstring(line, sep=" ") for line in reference
)

tria = native.Triangulation()
tria.subdivided_hyper_rectangle([2, 2], (0., 0.), (1., 1.), colorize=True)
layout = native.DoFHandler(tria)
layout.distribute_dofs(native.FE_Q(1))
n = layout.n_dofs()
pattern = native._make_sparsity_pattern(layout, None)
matrix = native.SparseMatrix(pattern)
for i in range(n):
    for j in range(n):
        if pattern.exists(i, j):
            entry = (0. if i == 0 else i + 2.) if i == j else -(min(i, j) + 1.) / 16.
            matrix.add(i, j, entry)
solution = -2. * np.arange(n) - 1.
rhs = 5. + np.arange(n)
prescribed = native._interpolate_constant_boundary_values(
    layout, 0, 1.25, tria.get_default_mapping()
)


def entries():
    return [matrix.el(i, j) for i in range(n) for j in range(n)]


np.testing.assert_array_equal(entries(), before_matrix)
np.testing.assert_array_equal(solution, before_solution)
np.testing.assert_array_equal(rhs, before_rhs)
assert native._apply_boundary_values(prescribed, matrix, layout, solution, rhs)
np.testing.assert_array_equal(entries(), after_matrix)
np.testing.assert_array_equal(solution, after_solution)
np.testing.assert_allclose(rhs, after_rhs, rtol=0, atol=1e-14)
