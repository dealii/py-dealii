"""Compare sampled extrema with native FEValues and direct NumPy reductions."""

import numpy as np
import pytest
import ufl

import dealii as d

pytest.importorskip("dealii._native")


@pytest.fixture(autouse=True)
def isolated_kernel_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))


def box():
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [1, 1], (0., 0.), (1., 1.))
    return mesh


def manual_samples(space, rule, mapping, sample):
    extrema = np.empty((2, space.triangulation.n_active_cells()))
    evaluator = d.FEValues(space, rule, mapping=mapping)
    for cell in space.active_cells():
        evaluator.reinit(cell)
        column = cell.active_cell_index
        values = sample(evaluator)
        extrema[0, column], extrema[1, column] = np.min(values), np.max(values)
    return extrema


def test_negative_maximum_positive_minimum_and_sampling_order():
    mesh = box()
    x, y = ufl.SpatialCoordinate(mesh)
    negative = -1. - (x - 0.31)**2 - (y - 0.42)**2
    api = d.Dimensions(2)
    exact_maximum = -1.
    reduction_results = []
    for rule in (d.QMidpoint(), d.QGauss(2), d.QGauss(4)):
        evaluator = d.FEValues(mesh.get_default_mapping(), rule)
        evaluator.reinit(next(iter(mesh.active_cells())))
        px, py = evaluator.quadrature_points.T
        expected = np.max(-1. - (px - 0.31)**2 - (py - 0.42)**2)
        measured = api.quadrature_max(negative, quadrature=rule)
        assert measured == pytest.approx(expected, abs=1e-14, rel=0.)
        assert measured < exact_maximum
        assert api.quadrature_min(-negative, quadrature=rule) == pytest.approx(-expected)
        assert np.asarray(api.cell_max(negative, quadrature=rule))[0] == pytest.approx(expected)
        assert np.asarray(api.cell_min(-negative, quadrature=rule))[0] == pytest.approx(-expected)
        reduction_results.append(measured)
    assert len(set(reduction_results)) == 3

    points = [[0.2, 0.4], [0.8, 0.6]]
    for weights in ([0., 0.], [1., -45.]):
        rule = d.Quadrature(points, weights)
        assert d.quadrature_max(x, quadrature=rule) == pytest.approx(0.8)
        assert d.quadrature_min(x, quadrature=rule) == pytest.approx(0.2)


def test_vector_speed_gradients_and_current_cells_on_distorted_adaptive_disk():
    mesh = d.Triangulation()
    d.GridGenerator.hyper_ball(mesh)
    mesh.refine_global(1)
    next(cell for cell in mesh.active_cells()
         if any(face.at_boundary for face in cell.faces())).set_refine_flag()
    mesh.execute_coarsening_and_refinement()
    assert len({cell.level for cell in mesh.active_cells()}) > 1
    space = d.VectorFunctionSpace(mesh, "Q", 1)
    velocity = d.Function(space)
    weight = d.Constant(mesh, 1.3)
    raw = np.sin(np.arange(space.n_dofs) / 5.)
    velocity.assign(raw)
    rule, mapping = d.QGauss(3), d.MappingQ(2)
    speed = ufl.sqrt(ufl.inner(velocity, velocity))
    x, _ = ufl.SpatialCoordinate(mesh)
    expression = weight * speed + 0.2 * x

    def velocity_samples(evaluation):
        return weight.value * np.linalg.norm(evaluation.get_function_values(velocity), axis=1) + (
            0.2 * evaluation.quadrature_points[:, 0]
        )

    expected_min, expected_max = manual_samples(space, rule, mapping, velocity_samples)
    cellwise = d.cell_max(expression, quadrature=rule, mapping=mapping)
    np.testing.assert_allclose(np.asarray(cellwise), expected_max, atol=2e-13, rtol=0.)
    np.testing.assert_allclose(np.asarray(d.cell_min(expression, quadrature=rule, mapping=mapping)),
                               expected_min, atol=2e-13, rtol=0.)
    assert d.quadrature_max(expression, quadrature=rule, mapping=mapping) == pytest.approx(
        max(expected_max), abs=2e-13, rel=0.,
    )
    assert d.quadrature_min(expression, quadrature=rule, mapping=mapping) == pytest.approx(
        min(expected_min), abs=2e-13, rel=0.,
    )

    div = ufl.div(velocity)
    _, expected_div = manual_samples(
        space, rule, mapping, lambda evaluation: np.trace(evaluation.get_function_gradients(velocity),
                                                          axis1=1, axis2=2),
    )
    np.testing.assert_allclose(np.asarray(d.cell_max(div, quadrature=rule, mapping=mapping)),
                               expected_div, atol=5e-13, rtol=0.)

    velocity.assign(-2. * raw)
    weight.assign(0.7)
    _, changed = manual_samples(space, rule, mapping, velocity_samples)
    assert np.max(np.abs(changed - expected_max)) > 1e-2
    np.testing.assert_allclose(np.asarray(d.cell_max(expression, quadrature=rule, mapping=mapping)),
                               changed, atol=2e-13, rtol=0.)
    for cell in mesh.active_cells():
        assert cellwise[cell] == pytest.approx(expected_max[cell.active_cell_index])
    mesh.refine_global(1)
    with pytest.raises(ValueError, match="stale|changed"):
        np.asarray(cellwise)
    with pytest.raises(ValueError, match="stale|changed"):
        d.quadrature_max(expression, quadrature=rule, mapping=mapping)


def test_triangle_coordinates_and_constants_share_cell_order():
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(mesh, [2, 1], (0., 0.), (1., 1.))
    rule = d.QGauss(2)
    x, y = ufl.SpatialCoordinate(mesh)
    constant = d.Constant(mesh, 2.)
    expression = constant + y - x
    actual = d.cell_max(expression, quadrature=rule)
    evaluation = d.FEValues(mesh.get_default_mapping(), d.FE_SimplexP(1), rule)
    for cell in mesh.active_cells():
        evaluation.reinit(cell)
        px, py = evaluation.quadrature_points.T
        expected = max(2. + py - px)
        assert actual[cell] == pytest.approx(expected, abs=1e-14, rel=0.)
    assert d.quadrature_min(constant, quadrature=rule) == pytest.approx(2.)


def test_rejects_nonfinite_samples_wrong_layout_shape_and_missing_domain():
    mesh = box()
    x, y = ufl.SpatialCoordinate(mesh)
    rule = d.QGauss(2)
    with pytest.raises(ValueError, match="scalar"):
        d.quadrature_max(ufl.as_vector((x, y)), quadrature=rule)
    with pytest.raises(ValueError, match="domain"):
        d.quadrature_min(ufl.as_ufl(3.), quadrature=rule)
    with pytest.raises(ValueError, match="dimension"):
        d.cell_min(x, quadrature=d.Quadrature([[0.5]], [1.]))
    with pytest.raises(ValueError, match="sqrt|finite"):
        d.cell_min(ufl.sqrt(-x), quadrature=rule)

    first, second = (d.Function(d.FunctionSpace(mesh, "Q", 1)) for _ in range(2))
    with pytest.raises(ValueError, match="share one DoF handler"):
        d.cell_max(first + second, quadrature=rule)
    first.assign(np.full(first.function_space.n_dofs, np.nan))
    with pytest.raises(ValueError, match="finite"):
        d.quadrature_max(first, quadrature=rule)

    foreign, _ = ufl.SpatialCoordinate(box())
    with pytest.raises(ValueError, match="domain"):
        d.quadrature_min(x + foreign, quadrature=rule)
