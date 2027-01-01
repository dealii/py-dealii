"""Compare reference-point sampling to geometry and native FEValues oracles."""

import numpy as np
import pytest

import dealii as d


def distorted(components=None):
    mesh = d.Triangulation()
    d.GridGenerator.hyper_ball(mesh)
    if components is None:
        return d.FunctionSpace(mesh, "Q", 2)
    return d.VectorFunctionSpace(mesh, "Q", 2, components=components)


def physical_points(cell, refs):
    x, y = refs.T
    weights = np.array([(1 - x) * (1 - y), x * (1 - y), (1 - x) * y, x * y]).T
    return weights @ np.asarray(cell.vertices)


@pytest.mark.parametrize("components", [None, 1, 2])
def test_distorted_q2_points_vector_axes_and_snapshot(components):
    space = distorted(components)
    field = d.Function(space)
    nodes = d.DoFTools.map_dofs_to_support_points(space.dof_handler)
    gradients = np.array([[2., -3.], [-5., 7.]])[:components or 1]
    offsets = np.array([4., -9.])[:components or 1]
    cells = list(space.active_cells())
    with field.edit() as coefficients:
        for cell in cells:
            indices = cell.dof_indices
            local_component = np.arange(len(indices)) % len(gradients)
            coefficients[indices] = (
                offsets[local_component] + (nodes[indices] * gradients[local_component]).sum(axis=1)
            )

    api = d.Dimensions(2)
    point_evaluator = api.FEPointEvaluation(space, mapping=api.MappingQ1())
    refs = np.array([[1., 0.], [.7, .3], [0., 0.], [.2, 1.], [1., 0.]])
    cell = cells[-1]
    point_evaluator.reinit(cell, refs)
    point_evaluator.evaluate(field)
    old_values = point_evaluator.values
    old_gradients = point_evaluator.gradients
    analytical = physical_points(cell, refs) @ gradients.T + offsets
    expected_gradients = np.broadcast_to(gradients, (len(refs), *gradients.shape))
    if components is None:
        analytical = analytical[:, 0]
        expected_gradients = expected_gradients[:, 0, :]
    np.testing.assert_allclose(old_values, analytical, rtol=0., atol=3e-13)
    np.testing.assert_allclose(old_gradients, expected_gradients, rtol=0., atol=3e-13)
    assert not old_values.flags.writeable and not old_gradients.flags.writeable

    local = field.snapshot()[1][cell.dof_indices]
    point_evaluator.evaluate_local(2 * local)
    np.testing.assert_allclose(point_evaluator.values, 2 * old_values, rtol=0., atol=3e-13)
    np.testing.assert_allclose(point_evaluator.gradients, 2 * old_gradients, rtol=0., atol=3e-13)
    point_evaluator.reinit(cells[0], [])
    point_evaluator.evaluate(field)
    assert point_evaluator.values.shape == (0,) + old_values.shape[1:]
    assert point_evaluator.gradients.shape == (0,) + old_gradients.shape[1:]
    np.testing.assert_allclose(old_values, analytical, rtol=0., atol=3e-13)


def test_batch_and_native_fevalues_agree_with_changed_coefficients():
    space = distorted()
    field = d.Function(space)
    cells = list(space.active_cells())
    field.assign(np.sin(np.arange(space.n_dofs)))
    mapping = d.MappingQ1()
    point_evaluator = d.FEPointEvaluation(space, mapping=mapping)
    rule = d.QGauss(2)
    reference = d.FEValues(space, rule, mapping=mapping)
    gauss = .5 + np.array([-1., 1.]) / (2 * np.sqrt(3.))
    refs = np.array([(x, y) for y in gauss for x in gauss])
    selected = (cells[-1], cells[0], cells[2])

    previous = point_evaluator._evaluate_batch(field, [(cell, refs) for cell in selected])
    field.assign(3 * field.snapshot()[1])
    sampled = point_evaluator._evaluate_batch(field, [(cell, refs) for cell in selected])
    for cell, old, (values, gradients) in zip(selected, previous, sampled, strict=True):
        reference.reinit(cell)
        np.testing.assert_allclose(values, reference.get_function_values(field), atol=3e-13, rtol=0.)
        np.testing.assert_allclose(gradients, reference.get_function_gradients(field), atol=3e-13, rtol=0.)
        np.testing.assert_allclose(values, 3 * old[0], atol=3e-13, rtol=0.)


def test_points_flags_layout_and_error_recovery():
    space = distorted()
    field = d.Function(space).assign(np.ones(space.n_dofs))
    cell = next(iter(space.active_cells()))
    point_evaluator = d.FEPointEvaluation(space, d.update_values)
    with pytest.raises(ValueError, match="reinit"):
        point_evaluator.evaluate(field)
    point_evaluator.reinit(cell, [[.5, .5]])
    point_evaluator.evaluate(field)
    with pytest.raises(ValueError, match="did not request"):
        _ = point_evaluator.gradients
    for invalid in ([[1.1, 0.]], [[np.nan, 0.]]):
        with pytest.raises(ValueError, match="reference points"):
            point_evaluator.reinit(cell, invalid)
    with pytest.raises(ValueError, match="shape"):
        point_evaluator.reinit(cell, [[0.]])
    with pytest.raises(TypeError, match="DoF cell"):
        point_evaluator.reinit(cell.triangulation_cell(), [[0., 0.]])
    other = distorted()
    with pytest.raises(ValueError, match="different DoF layout"):
        point_evaluator.reinit(next(iter(other.active_cells())), [[0., 0.]])
    with pytest.raises(ValueError, match="same DoF layout"):
        point_evaluator.evaluate(d.Function(other))
    with pytest.raises(ValueError, match="local DoF"):
        point_evaluator.evaluate_local([1.])
    point_evaluator.evaluate(field)
    np.testing.assert_allclose(point_evaluator.values, [1.])
    with pytest.raises(ValueError, match="flags"):
        d.FEPointEvaluation(space, d.update_JxW_values)

    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(mesh, [1, 1], [0., 0.], [1., 1.])
    with pytest.raises(ValueError, match="FE_Q"):
        d.FEPointEvaluation(d.FunctionSpace(mesh, "P", 1))
    space.triangulation.refine_global(1)
    with pytest.raises(ValueError, match="stale|changed"):
        _ = point_evaluator.values
