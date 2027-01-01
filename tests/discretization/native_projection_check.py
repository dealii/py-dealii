"""Compare sampled projection with deal.II's independent Function overload."""

import subprocess
import sys

import numpy as np
import _native as native


reference = np.fromstring(subprocess.check_output([sys.argv[1]], text=True), sep=" ")
mesh = native.Triangulation()
mesh.hyper_ball((0., 0.), 1.)
mesh.refine_global(5)
handler = native.DoFHandler(mesh)
element = native.FE_Q(1)
handler.distribute_dofs(element)
mapping = native.MappingQ1()
constraints = native.AffineConstraints()
constraints._populate_hanging(handler)
constraints.close()
evaluator = native._FEValues(
    mapping, element, native._QuadratureRule.named(native._QuadratureKind.QGauss, 2),
    native.update_quadrature_points, handler, False,
)
disks = np.array([
    (0., 0., .025), (-.135, 0., .05), (.17, 0., .03),
    (-.25, 0., .02), (-.05, -.15, .015),
])
data = np.empty((mesh.n_active_cells(), 4))
counts = np.zeros(len(disks), dtype=int)
for cell in handler.active_cells():
    evaluator.reinit(cell)
    delta = evaluator.quadrature_points[:, None, :] - disks[None, :, :2]
    inside = np.sum(delta**2, axis=-1) < disks[:, 2]**2
    counts += inside.sum(axis=0)
    data[cell.active_cell_index] = inside.any(axis=1)
assert np.all(counts > 0)
values = native._project_q1_samples(handler, mapping, constraints, 2, data)
assert len(values) == len(reference) == handler.n_dofs()
assert np.linalg.norm(reference) > .5
np.testing.assert_allclose(values, reference, rtol=0., atol=2e-10)
