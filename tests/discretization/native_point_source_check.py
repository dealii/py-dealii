"""Compare the extension with direct deal.II point-source vectors."""

import subprocess
import sys

import numpy as np
import _native as native


cases = subprocess.check_output([sys.argv[1]], text=True).splitlines()
assert len(cases) == 6
for case in cases:
    degree, x, y, *expected = case.split()
    tria = native.Triangulation()
    tria.hyper_cube(-1., 1., colorize=False)
    tria.refine_global(2)
    layout = native.DoFHandler(tria)
    layout.distribute_dofs(native.FE_Q(int(degree)))
    load = native._create_point_source_vector(
        layout, native.MappingQ1(), np.array([x, y], dtype=float),
        tria.generation, layout.layout_generation,
    )
    np.testing.assert_allclose(load, np.asarray(expected, dtype=float), atol=1e-14, rtol=0)
