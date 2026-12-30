"""Compare the bound serial transfer with an independent C++ transfer."""

import subprocess
import sys

import numpy as np

import _native as native


cases = subprocess.check_output([sys.argv[1]], text=True).splitlines()
assert len(cases) == 6
for case in cases:
    degree, change, count, *expected = case.split()
    degree = int(degree)
    mesh = native.Triangulation()
    mesh.subdivided_hyper_rectangle([2, 1], (0., 0.), (1., 1.), colorize=True)
    if change != "refine":
        mesh.refine_global(1)
    element = native.FE_Q(degree)
    layout = native.DoFHandler(mesh)
    layout.distribute_dofs(element)
    mapping = mesh.get_default_mapping()
    x, y = native._map_dofs_to_support_points(layout, mesh, mapping).T
    values = 1 + 2*x - 3*y
    if degree == 2:
        values += x*x + x*y + 2*y*y
    for cell in mesh.active_cells():
        x, y = cell.center
        if change == "coarsen" or (change == "mixed" and x < .5):
            cell.set_coarsen_flag()
        elif change == "refine" or (x > .75 and y < .5):
            cell.set_refine_flag()

    transfer = native._SolutionTransfer(layout)
    mesh.prepare_coarsening_and_refinement()
    transfer.prepare(values.tolist())
    mesh.execute_coarsening_and_refinement()
    assert mesh.n_active_cells() == int(count)
    layout.distribute_dofs(element)
    conditions = [(2, 7.)] if change == "mixed" else []
    constraints = native.prepare_constraints(layout, mapping, conditions)
    result = native.apply_constraints(constraints, transfer.interpolate(layout))
    np.testing.assert_allclose(result, np.array(expected, dtype=float), atol=1e-13, rtol=0)
