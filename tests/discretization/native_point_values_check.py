"""Compare the native batch binding with independent deal.II point_value calls."""

from itertools import groupby
import subprocess
import sys

import numpy as np
import _native as native


lines = subprocess.check_output([sys.argv[1]], text=True).splitlines()
assert len(lines) == 18

for (components, adaptive, n_dofs), group in groupby(
    (line.split() for line in lines), lambda row: tuple(map(int, row[:3]))
):
    table = np.array([list(map(float, row[3:])) for row in group])
    points, reference = table[:, :2].copy(), table[:, 2:]
    tria = native.Triangulation()
    tria.hyper_cube(-1., 1., colorize=False)
    tria.refine_global(2)
    if adaptive:
        next(iter(tria.active_cells())).set_refine_flag()
        tria.prepare_coarsening_and_refinement()
        tria.execute_coarsening_and_refinement()

    layout = native.DoFHandler(tria)
    element = native.FE_Q(1)
    if components == 2:
        element = native.FESystem(element, components)
    layout.distribute_dofs(element)
    assert layout.n_dofs() == n_dofs
    mapping = native.MappingQ1()
    x, y = native._map_dofs_to_support_points(layout, tria, mapping).T
    coefficients = 1. + 2. * x - 3. * y + x * y
    if components == 2:
        for cell in layout.active_cells():
            # Repeated FE_Q interleaves its components in cell-local order.
            indices = cell.dof_indices[1::2]
            coefficients[indices] = y[indices] - 2. * x[indices]
    if adaptive:
        constraints = native.AffineConstraints()
        constraints._populate_hanging(layout)
        constraints.close()
        for i in range(n_dofs):
            if constraints.is_constrained(i):
                coefficients[i] = 123.
        coefficients = np.asarray(native.apply_constraints(constraints, coefficients.tolist()))

    actual, _ = native._point_values(
        layout, mapping, points, coefficients, tria.generation, layout.layout_generation,
        None, "",
    )
    np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-12)

    plan = native._locate_point_plan(layout, mapping, points)
    selected = [chosen for chosen, _ in plan]
    assert all(trace is not None for trace in selected)
    cached = native._point_plan_values(
        layout, mapping, selected, coefficients, tria.generation,
        layout.layout_generation, 0,
    )
    np.testing.assert_allclose(cached, reference, rtol=0, atol=1e-12)
