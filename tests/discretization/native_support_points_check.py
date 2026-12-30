"""Compare the native snapshot with independently mapped C++ coordinates."""

import subprocess
import sys

import numpy as np

import _native as native


cases = subprocess.check_output([sys.argv[1]], text=True).splitlines()
assert len(cases) == 6
for case in cases:
    family, degree, components, *coordinates = case.split()
    expected = np.array(coordinates, dtype=np.float64).reshape(-1, 2)
    tria = native.Triangulation()
    if family == "Q":
        tria.subdivided_hyper_rectangle([2, 3], (1, -3), (5, 3))
        element = native.FE_Q(int(degree))
        mapping = native.MappingQ1()
    else:
        tria.subdivided_hyper_rectangle_with_simplices([2, 3], (1, -3), (5, 3))
        element = native.FE_SimplexP(int(degree))
        mapping = tria.get_default_mapping()
    if components == "2":
        element = native.FESystem(element, 2)
    layout = native.DoFHandler(tria)
    layout.distribute_dofs(element)
    actual = native._map_dofs_to_support_points(layout, tria, mapping)
    assert actual.shape == (layout.n_dofs(), tria.spacedim)
    assert actual.dtype == np.float64 and not actual.flags.writeable
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-13)
