"""Compare bound simplex DG numbering and quadrature to a direct C++ fixture."""

import math
import subprocess
import sys

import _native as native

mesh = native.Triangulation()
mesh.subdivided_hyper_rectangle_with_simplices([1, 1], (0., 0.), (1., 1.))
rows = subprocess.check_output([sys.argv[1]], text=True).splitlines()
assert len(rows) == 9
fixture, n, *pairs = rows.pop(2).split()
assert fixture == "flux"
size = int(n)
expected_flux = set(zip(map(int, pairs[::2]), map(int, pairs[1::2]), strict=True))
assert size == 6 and len(pairs) == 72
# Two triangles with one shared face couple every pair of DG1 cell DoFs.
assert expected_flux == {(i, j) for i in range(size) for j in range(size)}
make_flux = getattr(native, "_make_flux_sparsity_pattern", None)

for degree in range(4):
    element = native.FE_SimplexDGP(degree)
    layout = native.DoFHandler(mesh)
    layout.distribute_dofs(element)
    if degree == 1 and make_flux is not None:
        pattern = make_flux(layout, None)
        assert pattern.shape == (size, size)
        bound_flux = {
            (i, j) for i in range(size) for j in range(size) if pattern.exists(i, j)
        }
        assert bound_flux == expected_flux
    cells = list(layout.active_cells())
    for cell, row in zip(cells, rows[2 * degree:2 * degree + 2], strict=True):
        expected_degree, expected_cell, integral, *indices = row.split()
        assert degree == int(expected_degree)
        assert cell.active_cell_index == int(expected_cell)
        assert list(cell.dof_indices) == list(map(int, indices))
        # The integrand is affine, so the exact midpoint rule on the
        # physical triangle gives the same value independently of the basis.
        x, y = cell.center
        assert math.isclose(.5 * (1. + x + 2. * y), float(integral), rel_tol=0., abs_tol=1e-13)
