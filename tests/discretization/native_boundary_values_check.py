"""Compare native interpolation with the same cases set up directly in deal.II."""

import subprocess
import sys

import _native as native


cases = subprocess.check_output([sys.argv[1]], text=True).splitlines()
assert len(cases) == 10
for case in cases:
    degree, refinements, colorize, boundary, value, n_dofs, *values = case.split()
    expected = {int(index): float(prescribed)
                for index, prescribed in zip(values[::2], values[1::2], strict=True)}

    tria = native.Triangulation()
    tria.hyper_cube(-1., 1., colorize=bool(int(colorize)))
    tria.refine_global(int(refinements))
    layout = native.DoFHandler(tria)
    layout.distribute_dofs(native.FE_Q(int(degree)))
    assert layout.n_dofs() == int(n_dofs)
    assert native._interpolate_constant_boundary_values(
        layout, int(boundary), float(value), tria.get_default_mapping(),
    ) == expected
    if refinements == "5":
        assert layout.n_dofs() == 1089
        assert len(expected) == 128
