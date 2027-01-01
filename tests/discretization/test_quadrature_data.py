"""Check ordered, topology-bound quadrature history in the installed runtime."""

import numpy as np
import pytest

import dealii as d

pytest.importorskip("dealii._native")


def square():
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [2, 1], (0., 0.), (2., 1.))
    return mesh


def test_ordered_history_and_controlled_writes():
    mesh = square()
    points = [[.2, .7], [.8, .1], [.25, .6]]
    quadrature = d.Quadrature(points, [.2, .3, .5])
    history = d.QuadratureData(mesh, quadrature, shape=(2, 2))
    assert history.triangulation is mesh
    assert history.quadrature is quadrature
    np.testing.assert_array_equal(history.reference_points, points)
    assert [cell.active_cell_index for cell in history.cells] == [0, 1]
    values = history.values
    assert values.shape == (2, 3, 2, 2)
    assert values.dtype == np.float64 and values.flags.c_contiguous
    with pytest.raises(ValueError):
        values.setflags(write=True)

    for cell in history.cells:
        index = cell.active_cell_index
        samples = 100. * index + np.arange(12.).reshape(3, 2, 2)
        history[cell] = samples
        np.testing.assert_array_equal(values[index], samples)
    with pytest.raises(ValueError, match="shape"):
        history[history.cells[0]] = np.ones(3)

    saved = values.copy()
    with history.edit() as edit:
        edit[:] += 2.
        with pytest.raises(RuntimeError, match="being edited"):
            history[history.cells[0]] = saved[0]
        np.testing.assert_array_equal(values, saved)
    np.testing.assert_array_equal(values, saved + 2.)
    edit[:] = -30.
    np.testing.assert_array_equal(values, saved + 2.)
    del edit
    with history.edit() as second:
        second *= 2.
    trial = history.copy()
    with pytest.raises(RuntimeError, match="reject trial"):
        with trial.edit() as trial_values:
            trial_values.fill(0.)
            raise RuntimeError("reject trial")
    np.testing.assert_array_equal(trial.values, history.values)
    trial[trial.cells[0]] = np.full((3, 2, 2), 1.)
    assert not np.shares_memory(trial.values, history.values)
    np.testing.assert_array_equal(history.values, 2. * (saved + 2.))


def test_matching_dof_cells_and_topology_invalidation():
    mesh = square()
    view = d.QuadratureData(mesh, d.QGauss(2))
    space = d.FunctionSpace(mesh, "Q", 1)
    cell = next(iter(space.active_cells()))
    view[cell] = [1., 2., 3., 4.]
    index = cell.active_cell_index
    d.DoFRenumbering.Cuthill_McKee(space.dof_handler)
    with pytest.raises(ValueError, match="stale|changed"):
        _ = view[cell]
    next_space = d.FunctionSpace(mesh, "Q", 1)
    new_cell = next(c for c in next_space.active_cells() if c.active_cell_index == index)
    np.testing.assert_array_equal(view[new_cell], [1., 2., 3., 4.])

    foreign = next(iter(square().active_cells()))
    with pytest.raises(ValueError, match="different triangulation"):
        _ = view[foreign]
    retained = view.values
    mesh.refine_global(1)
    with pytest.raises(ValueError, match="stale"):
        _ = view.values
    np.testing.assert_array_equal(retained[index], [1., 2., 3., 4.])
    fresh = d.QuadratureData(mesh, d.QGauss(2))
    parent = next(cell for cell in mesh.cells() if cell.level == 0)
    with pytest.raises(ValueError, match="active"):
        _ = fresh[parent]


def test_empty_and_simplex_shapes_and_geometry_metadata_changes():
    empty = d.QuadratureData(d.Triangulation(), d.QGauss(2), shape=(2,))
    assert len(empty) == 0 and empty.values.shape == (0, 4, 2)
    with empty.edit() as values:
        assert values.flags.c_contiguous
    assert not empty.values.flags.writeable

    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(
        mesh, [1, 1], (0., 0.), (1., 1.),
    )
    rule = d.Quadrature([[.1, .2], [.5, .15]], [.2, .3])
    samples = d.QuadratureData(mesh, rule)
    assert samples.values.shape == (2, 2)
    np.testing.assert_array_equal(samples.reference_points, rule.points)
    with pytest.raises(ValueError, match="shape"):
        d.QuadratureData(mesh, rule, shape=(0,))
    with pytest.raises(ValueError, match="integration dimension"):
        d.QuadratureData(mesh, d.Quadrature([[.8]], [.5]))
    simplex_gauss = d.QuadratureData(mesh, d.QGauss(2))
    evaluator = d.FEValues(d.FunctionSpace(mesh, "P", 1), d.QGauss(2))
    evaluator.reinit(simplex_gauss.cells[0])
    assert len(simplex_gauss.reference_points) == len(evaluator.JxW)

    other = square()
    values = d.QuadratureData(other, d.QGauss(2))
    values[values.cells[0]] = np.arange(4.)
    other.set_manifold(0, d.SphericalManifold())
    np.testing.assert_array_equal(values[values.cells[0]], np.arange(4.))


def test_vector_q1_gradients_have_component_then_physical_axis():
    space_api = d.Dimensions(3)
    mesh = space_api.Triangulation()
    space_api.GridGenerator.hyper_cube(mesh)
    mesh.refine_global(1)
    space = space_api.VectorFunctionSpace(mesh, "Q", 1)
    rule = d.QGauss(2)
    history = space_api.QuadratureData(mesh, rule, shape=(3, 3))
    assert history.values.shape == (8, 8, 3, 3)
    matrix = np.array([[1., 2., 3.], [-1., 4., 5.], [6., -.3, 7.]])
    positions = space_api.DoFTools.map_dofs_to_support_points(space.dof_handler)
    u = space_api.Function(space)
    with u.edit() as coefficients:
        for cell in space.active_cells():
            for component in range(3):
                indices = cell.dof_indices[component::3]
                coefficients[indices] = positions[indices] @ matrix[component]
    fe = space_api.FEValues(space, rule, flags=space_api.update_gradients)
    for cell in space.active_cells():
        fe.reinit(cell)
        gradients = fe.get_function_gradients(u)
        np.testing.assert_allclose(gradients, np.broadcast_to(matrix, (8, 3, 3)), atol=1e-14)
        history[cell] = gradients
    np.testing.assert_allclose(history.values, np.broadcast_to(matrix, (8, 8, 3, 3)),
                               rtol=0., atol=1e-14)


def test_vertex_motion_keeps_history_and_updates_physical_quadrature_points():
    mesh = square()
    rule = d.QGauss(2)
    history = d.QuadratureData(mesh, rule)
    space = d.FunctionSpace(mesh, "Q", 1)
    cell = next(iter(space.active_cells()))
    evaluation = d.FEValues(space, rule)
    evaluation.reinit(cell)
    original_points = evaluation.quadrature_points
    history[cell] = np.arange(4.)
    old_history = history.values

    with mesh.edit_vertices() as coordinates:
        coordinates += [.2, -.4]
    with pytest.raises(ValueError, match="geometry"):
        _ = evaluation.quadrature_points
    evaluation.reinit(cell)
    np.testing.assert_allclose(evaluation.quadrature_points, original_points + [.2, -.4], atol=1e-14)
    np.testing.assert_array_equal(history[cell], np.arange(4.))
    assert np.shares_memory(history.values, old_history)
