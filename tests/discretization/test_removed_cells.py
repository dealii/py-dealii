"""Checked subtractive geometry for the Step-27 mesh."""

from itertools import product

import numpy as np
import pytest

import dealii as d

pytest.importorskip("dealii._native")


def square(*, colorize=False, api=d):
    mesh = api.Triangulation()
    api.GridGenerator.subdivided_hyper_rectangle(
        mesh, (4, 4), (-1., -1.), (1., 1.), colorize=colorize,
    )
    return mesh


def selected_cells(mesh):
    return (cell for cell in mesh.active_cells()
            if any(sum(x * x for x in vertex) < .1 for vertex in cell.vertices))


def test_step27_ring_geometry_and_whole_boundary_conditions():
    api = d.Dimensions(2)
    source = square(colorize=True, api=api)
    destination = api.Triangulation()
    source_generation = source.generation
    removed = tuple(selected_cells(source))
    assert len(removed) == 4

    api.GridGenerator.create_triangulation_with_removed_cells(source, iter(removed), destination)
    assert source.generation == source_generation
    assert source.n_active_cells() == 16
    assert source.boundary_ids() == [0, 1, 2, 3]
    assert all(cell.measure > 0. for cell in removed)

    remaining = list(destination.active_cells())
    assert len(remaining) == 12
    assert destination.generation == 1
    assert destination.n_levels() == 1
    expected = {(x, y) for x, y in product((-.75, -.25, .25, .75), repeat=2)
                if abs(x) > .25 or abs(y) > .25}
    assert {tuple(cell.center) for cell in remaining} == expected
    assert sum(cell.measure for cell in remaining) == pytest.approx(3.)
    boundary = [face for cell in remaining for face in cell.faces() if face.at_boundary]
    assert .5 * len(boundary) == 12.
    assert destination.boundary_ids() == [0]
    assert all(face.boundary_id == 0 for face in boundary)
    assert source.ufl_domain() is not destination.ufl_domain()

    destination.refine_global(3)
    assert destination.n_active_cells() == 768
    assert destination.boundary_ids() == [0]
    V = api.FunctionSpace(destination, "Q", 1)
    constraints = api.prepare_constraints(V, [api.DirichletBC(V, 0., 0)])
    points = api.DoFTools.map_dofs_to_support_points(V.dof_handler)
    max_norm = np.max(np.abs(points), axis=1)
    for i, radius in enumerate(max_norm):
        expected_boundary = radius in (.5, 1.)
        assert constraints.is_constrained(i) == expected_boundary
        if expected_boundary:
            assert constraints.inhomogeneity(i) == 0.


def test_uniform_refinement_and_empty_removal_are_supported():
    source = d.Triangulation()
    d.GridGenerator.hyper_cube(source, -1., 1.)
    source.refine_global(1)
    destination = d.Triangulation()
    copy = d.Triangulation()
    remove, = [cell for cell in source.active_cells() if all(x > 0. for x in cell.center)]

    d.GridGenerator.create_triangulation_with_removed_cells(source, [remove], destination)
    assert destination.n_levels() == 1
    assert destination.n_active_cells() == 3
    assert all(cell.level == 0 for cell in destination.active_cells())
    d.GridGenerator.create_triangulation_with_removed_cells(source, (), copy)
    assert copy.n_active_cells() == 4
    assert copy.n_levels() == 1
    assert source.n_levels() == 2


def test_invalid_selections_leave_destination_untouched():
    source = square()
    target = d.Triangulation()
    other = square()
    remove = next(iter(source.active_cells()))
    foreign = next(iter(other.active_cells()))
    create = d.GridGenerator.create_triangulation_with_removed_cells

    with pytest.raises(TypeError, match="triangulation cell"):
        create(source, [object()], target)
    with pytest.raises(ValueError, match="different triangulation"):
        create(source, [foreign], target)
    with pytest.raises(ValueError, match="duplicate"):
        create(source, [remove, remove], target)
    with pytest.raises(ValueError, match="remove every"):
        create(source, source.active_cells(), target)
    with pytest.raises(ValueError, match="must be distinct"):
        create(source, [remove], source)
    with pytest.raises(ValueError, match="destination triangulation must be empty"):
        create(source, [remove], other)
    with pytest.raises(ValueError, match="source triangulation must contain cells"):
        create(d.Triangulation(), (), target)

    remove.set_refine_flag()
    source.execute_coarsening_and_refinement()
    with pytest.raises(ValueError, match="stale"):
        create(source, [remove], target)
    inactive = next(cell for cell in source.cells() if cell.has_children)
    with pytest.raises(ValueError, match="contain active cells"):
        create(source, [inactive], target)
    with pytest.raises(ValueError, match="one level"):
        create(source, (), target)
    assert target.generation == 0
    assert target.n_active_cells() == 0


def test_unsupported_reference_cell():
    source = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(
        source, (2, 2), (-1., -1.), (1., 1.),
    )
    destination = d.Triangulation()
    with pytest.raises(ValueError, match="quadrilateral source"):
        d.GridGenerator.create_triangulation_with_removed_cells(source, (), destination)
    assert destination.n_active_cells() == 0
