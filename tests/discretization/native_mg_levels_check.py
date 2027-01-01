"""Compare native level numbering and local stiffness with direct deal.II."""

import subprocess
import sys

import numpy as np

import _native


def check(refinement):
    mesh = _native.Triangulation()
    mesh.hyper_ball((0., 0.), 1.)
    mesh.refine_global(1 if refinement == "local" else 2)
    if refinement == "local":
        next(iter(mesh.active_cells())).set_refine_flag()
        mesh.execute_coarsening_and_refinement()
    element = _native.FE_Q(1)
    handler = _native.DoFHandler(mesh)
    handler.distribute_dofs(element)
    handler.distribute_mg_dofs()
    rule = _native._QuadratureRule.named(_native._QuadratureKind.QGauss, 2)
    flags = _native.update_gradients | _native.update_JxW_values
    evaluation = _native._FEValues(mesh.get_default_mapping(), element, rule, flags, handler, None)
    expected = subprocess.check_output([sys.argv[1], refinement], text=True).splitlines()
    cells = ((level, cell) for level in range(mesh.n_levels()) for cell in handler.cells(level))
    for (level, cell), line in zip(cells, expected, strict=True):
        expected_level, count, cell_id, *data = line.split()
        assert level == int(expected_level)
        assert handler.n_dofs(level) == int(count)
        assert cell.id == cell_id
        np.testing.assert_array_equal(cell.get_mg_dof_indices(), np.array(data[:4], dtype=int))
        evaluation.reinit(cell)
        gradient = evaluation.shape_gradients
        stiffness = np.einsum("q,qia,qja->ij", evaluation.JxW, gradient, gradient)
        np.testing.assert_allclose(stiffness, np.array(data[4:], dtype=float).reshape(4, 4),
                                   atol=1e-12, rtol=0.)


for mode in ("global", "local"):
    check(mode)
