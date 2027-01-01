"""Evaluate UFL data at native interpolation nodes before committing a field."""

import numpy as np
import pytest
import ufl

import dealii as d

pytest.importorskip("dealii._native")


@pytest.fixture(autouse=True)
def isolated_kernel_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))


def rectangle():
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [2, 1], (0., 0.), (2., 1.))
    return tria


def set_cell_values(field, cell_values):
    with field.edit() as data:
        for cell, value in zip(field.function_space.active_cells(), cell_values, strict=True):
            data[cell.dof_indices] = value


def test_dg0_nonlinear_mobility_separate_pressure_space_and_aliasing():
    mesh = rectangle()
    pressure_space = d.FunctionSpace(mesh, "Q", 1)
    saturation_space = d.FunctionSpace(mesh, "DG", 0)
    mobility_space = d.FunctionSpace(mesh, "DG", 0)
    pressure = d.Function(pressure_space)
    saturation = d.Function(saturation_space)
    mobility = d.Function(mobility_space)
    p_x, p_y = d.DoFTools.map_dofs_to_support_points(pressure_space.dof_handler).T
    pressure.assign(p_x + 2. * p_y)
    set_cell_values(saturation, [0.2, 0.6])
    pressure_before = pressure.snapshot()
    saturation_before = saturation.snapshot()
    inverse_mobility = 1. / (1. + saturation**2) + 0.1 * pressure + 0.05 * pressure.dx(1)

    assert mobility.interpolate(inverse_mobility) is mobility
    new_field = d.interpolate(inverse_mobility, mobility_space)
    assert new_field.function_space is mobility_space
    assert pressure_space.dof_handler is not saturation_space.dof_handler
    assert mobility_space.dof_handler is not saturation_space.dof_handler
    immediate = mobility.snapshot()[1]
    np.testing.assert_array_equal(immediate, new_field.snapshot()[1])
    for cell, value in zip(mobility_space.active_cells(), (0.2, 0.6), strict=True):
        x, y = cell.center
        expected = 1. / (1. + value**2) + 0.1 * (x + 2. * y) + 0.1
        np.testing.assert_allclose(immediate[cell.dof_indices], [expected], atol=2e-14, rtol=0.)

    set_cell_values(saturation, [0.4, 0.9])
    np.testing.assert_array_equal(mobility.snapshot()[1], immediate)
    mobility.interpolate(inverse_mobility)
    assert not np.allclose(mobility.snapshot()[1], immediate)
    old_saturation = saturation.snapshot()[1]
    saturation.interpolate(saturation**2 + 0.1)
    np.testing.assert_allclose(saturation.snapshot()[1], old_saturation**2 + 0.1, atol=2e-14, rtol=0.)
    assert pressure.snapshot()[0] == pressure_before[0]
    np.testing.assert_array_equal(pressure.snapshot()[1], pressure_before[1])
    np.testing.assert_allclose(np.sort(saturation_before[1]), [0.2, 0.6], atol=1e-14)


def test_interface_traces_are_cell_local_and_shared_nodes_cannot_choose_a_side():
    mesh = rectangle()
    source_space = d.FunctionSpace(mesh, "DG", 1)
    source = d.Function(source_space)
    set_cell_values(source, [1., 3.])
    target_space = d.FunctionSpace(mesh, "DG", 1)
    local = d.Function(target_space)
    local.interpolate(source + 2.)
    samples = local.snapshot()[1]
    for cell, expected in zip(target_space.active_cells(), (3., 5.), strict=True):
        np.testing.assert_allclose(samples[cell.dof_indices], expected, atol=2e-14, rtol=0.)

    continuous = d.Function(d.FunctionSpace(mesh, "Q", 1))
    continuous.assign(np.full(continuous.function_space.n_dofs, 7.))
    generation, before = continuous.snapshot()
    with pytest.raises(ValueError, match="Ambiguous traces at shared destination DoF"):
        continuous.interpolate(source + 2.)
    assert continuous.snapshot()[0] == generation
    np.testing.assert_array_equal(continuous.snapshot()[1], before)

    set_cell_values(source, [1., 1.])
    continuous.interpolate(source + 2.)
    np.testing.assert_allclose(continuous.snapshot()[1], 3., atol=2e-14, rtol=0.)


def test_curved_midpoints_and_nonconstant_interpolation_error():
    mesh = d.Triangulation()
    d.GridGenerator.hyper_ball(mesh)
    q0 = d.FunctionSpace(mesh, "DG", 0)
    mapping = d.MappingQ(2)
    x, y = ufl.SpatialCoordinate(mesh)
    field = d.interpolate(x**2 + 2. * y**2, q0, mapping=mapping)
    evaluation = d.FEValues(q0, d.QMidpoint(), mapping=mapping)
    values = field.snapshot()[1]
    for cell in q0.active_cells():
        evaluation.reinit(cell)
        px, py = evaluation.quadrature_points[0]
        np.testing.assert_allclose(values[cell.dof_indices], [px**2 + 2. * py**2], atol=2e-14, rtol=0.)

    mesh = rectangle()
    x, _ = ufl.SpatialCoordinate(mesh)
    q1 = d.FunctionSpace(mesh, "Q", 1)
    linear = d.interpolate(x**2, q1)
    points = d.DoFTools.map_dofs_to_support_points(q1.dof_handler)
    np.testing.assert_allclose(linear.snapshot()[1], points[:, 0]**2, atol=2e-14, rtol=0.)
    middle = d.FEValues(q1, d.QMidpoint())
    middle.reinit(next(iter(q1.active_cells())))
    reference = middle.quadrature_points[0, 0]**2
    np.testing.assert_allclose(middle.get_function_values(linear)[0] - reference, 0.25, atol=2e-14)


def test_simplex_nodes_and_adaptive_hanging_constraints():
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(mesh, [2, 1], (0., 0.), (2., 1.))
    space = d.FunctionSpace(mesh, "P", 2)
    x, y = ufl.SpatialCoordinate(mesh)
    scalar = d.interpolate(x**2 + y, space)
    px, py = d.DoFTools.map_dofs_to_support_points(space.dof_handler).T
    np.testing.assert_allclose(scalar.snapshot()[1], px**2 + py, atol=2e-14, rtol=0.)

    mesh = rectangle()
    next(iter(mesh.active_cells())).set_refine_flag()
    mesh.execute_coarsening_and_refinement()
    space = d.FunctionSpace(mesh, "Q", 1)
    x, y = ufl.SpatialCoordinate(mesh)
    target = d.interpolate(x**2 + y**2, space)
    px, py = d.DoFTools.map_dofs_to_support_points(space.dof_handler).T
    nodal = px**2 + py**2
    expected = d.Dimensions(2).prepare_constraints(space).distribute(nodal)
    assert np.max(np.abs(np.asarray(expected) - nodal)) > 1e-2
    np.testing.assert_allclose(target.snapshot()[1], expected, atol=2e-14, rtol=0.)


def test_failures_preserve_target_values_and_reject_vector_and_foreign_spaces():
    mesh = rectangle()
    target = d.Function(d.FunctionSpace(mesh, "Q", 1))
    target.interpolate(ufl.as_ufl(3.))
    state = target.snapshot()
    x, y = ufl.SpatialCoordinate(mesh)
    with pytest.raises(ValueError, match="Invalid interpolation sample"):
        target.interpolate(ufl.sqrt(-x - 1.))
    with pytest.raises(ValueError, match="scalar"):
        target.interpolate(ufl.as_vector((x, y)))
    foreign, _ = ufl.SpatialCoordinate(rectangle())
    with pytest.raises(ValueError, match="foreign|domain"):
        target.interpolate(foreign)
    assert target.snapshot()[0] == state[0]
    np.testing.assert_array_equal(target.snapshot()[1], state[1])

    vector = d.Function(d.VectorFunctionSpace(mesh, "Q", 1))
    with pytest.raises(ValueError, match="scalar nodal"):
        vector.interpolate(x)
    mesh.refine_global(1)
    with pytest.raises(ValueError, match="stale"):
        target.interpolate(x)
