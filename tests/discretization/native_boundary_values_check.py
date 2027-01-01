"""Compare native interpolation with the same cases set up directly in deal.II."""

from math import isclose
import subprocess
import sys

import _native as native


cases = subprocess.check_output([sys.argv[1]], text=True).splitlines()
assert len(cases) == 26
for case in cases[:10]:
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


def coordinate_value(point):
    x, y = point
    return 2 * x**2 + y**2 - y


for case in cases[10:]:
    family, degree, boundary, n_dofs, *values = case.split()
    degree, boundary, n_dofs = int(degree), int(boundary), int(n_dofs)
    expected = {int(index): float(prescribed)
                for index, prescribed in zip(values[::2], values[1::2], strict=True)}
    tria = native.Triangulation()
    if family == "P":
        tria.subdivided_hyper_rectangle_with_simplices(
            [2, 3], (-1., -2.), (2., 1.), colorize=True,
        )
        element = native.FE_SimplexP(degree)
        mapping = tria.get_default_mapping()
    else:
        tria.subdivided_hyper_rectangle([2, 3], (-1., -2.), (2., 1.), colorize=True)
        element = native.FE_Q(degree)
        mapping = native.MappingQ1()
    layout = native.DoFHandler(tria)
    layout.distribute_dofs(element)
    assert layout.n_dofs() == n_dofs
    actual = native._interpolate_coordinate_boundary_values(
        layout, boundary, coordinate_value, mapping,
    )
    points = native._scalar_boundary_dof_points(layout, boundary, mapping)
    constraints = native.prepare_constraints(layout, mapping, [(boundary, coordinate_value)])
    assert list(actual) == list(points) == list(expected)
    assert {i for i in range(n_dofs) if constraints.is_constrained(i)} == expected.keys()
    for i, value in expected.items():
        assert isclose(actual[i], value, rel_tol=0, abs_tol=1e-13)
        assert isclose(coordinate_value(points[i]), value, rel_tol=0, abs_tol=1e-13)
        assert isclose(constraints.inhomogeneity(i), value, rel_tol=0, abs_tol=1e-13)


index_cases = subprocess.check_output([sys.argv[1], "--index-sets"], text=True).splitlines()
assert len(index_cases) == 16
for case in index_cases:
    disk, degree, selection, n_dofs, *expected = map(int, case.split())
    tria = native.Triangulation()
    if disk:
        tria.hyper_ball((0.0, 0.0), 1.0)
    else:
        tria.hyper_cube(-1.0, 1.0, colorize=True)
    tria.refine_global(1)
    layout = native.DoFHandler(tria)
    layout.distribute_dofs(native.FE_Q(degree))
    layout._cuthill_mckee()
    selected = (None, [0], [0, 2], [42])[selection]
    indices = native._extract_boundary_dofs(layout, selected)
    assert indices.size == n_dofs
    assert indices.cardinality == len(expected)
    assert indices.to_numpy().tolist() == expected


vector_cases = subprocess.check_output([sys.argv[1], "--vector-sign"], text=True).splitlines()
expected_vector = {int(index): float(value) for index, value in map(str.split, vector_cases)}
vector_mesh = native.Triangulation()
vector_mesh.subdivided_hyper_rectangle([2, 1], (-1., 0.), (1., 1.), colorize=True)
vector_layout = native.DoFHandler(vector_mesh)
vector_layout.distribute_dofs(native.FESystem(native.FE_Q(2), 2))
trace = native._vector_boundary_dof_points(vector_layout, 3, native.MappingQ1())
actual_vector = {index: (1. if point[0] > 0 else -1. if point[0] < 0 else 0.)
                 if component == 0 else 0. for index, component, point in trace}
assert actual_vector == expected_vector
