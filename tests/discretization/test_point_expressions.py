"""Compare mapped point derivatives and UFL traces with independent values."""

import numpy as np
import pytest
import ufl

import dealii as d

pytest.importorskip("dealii._native")


@pytest.fixture
def square():
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)
    mesh.refine_global(1)
    return mesh


def test_scalar_quadratic_derivatives_and_sampling_shapes(square, monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    space = d.FunctionSpace(square, "Q", 2)
    u = d.Function(space)
    x, y = d.DoFTools.map_dofs_to_support_points(space.dof_handler).T
    coefficients = 3. * x**2 + 2. * x*y + 4. * y**2 - x
    u.assign(coefficients)
    points = np.array([[.2, .4], [.7, .31], [.81, .95]])
    x, y = points.T
    expected = np.column_stack((6. * x + 2. * y - 1., 2. * x + 8. * y))
    hessian = np.array([[6., 2.], [2., 8.]])
    gradient = ufl.grad(u)
    energy = ufl.inner(gradient, gradient)

    np.testing.assert_allclose(u.gradient_at(points), expected, atol=2e-13, rtol=0.)
    np.testing.assert_allclose(d.evaluate(gradient, points), expected, atol=2e-13, rtol=0.)
    np.testing.assert_allclose(u.hessian_at(points), np.broadcast_to(hessian, (3, 2, 2)),
                               atol=2e-13, rtol=0.)
    np.testing.assert_allclose(u.hessian_at(points[0]), hessian, atol=2e-13, rtol=0.)
    np.testing.assert_allclose(d.evaluate(energy, points), np.sum(expected**2, axis=1),
                               atol=2e-12, rtol=0.)
    assert isinstance(d.evaluate(energy, points[0]), float)
    assert d.evaluate(gradient, points[0]).shape == (2,)
    assert d.evaluate(gradient, np.empty((0, 2))).shape == (0, 2)
    assert u.hessian_at(np.empty((0, 2))).shape == (0, 2, 2)
    u.assign(2. * coefficients)
    np.testing.assert_allclose(d.evaluate(gradient, points), 2. * expected, atol=2e-13, rtol=0.)

    snapshot = u.snapshot
    calls = 0

    def capture():
        nonlocal calls
        calls += 1
        return snapshot()

    monkeypatch.setattr(u, "snapshot", capture)
    values_and_gradients = d.evaluate(u + gradient[0], points)
    assert calls == 1
    np.testing.assert_allclose(values_and_gradients, 2. * (3.*x**2 + 2.*x*y + 4.*y**2 - x)
                               + 2. * expected[:, 0], atol=2e-13, rtol=0.)


def test_native_mapped_quadrature_and_point_paths_agree(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    mesh = d.Triangulation()
    d.GridGenerator.hyper_ball(mesh)
    mesh.refine_global(1)
    space = d.FunctionSpace(mesh, "Q", 2)
    cell = next(iter(space.active_cells()))
    mapping = d.MappingQ(2)
    rule = d.QGauss(2)
    flags = d.update_values | d.update_gradients | d.update_hessians | d.update_quadrature_points
    evaluation = d.FEValues(space, rule, mapping=mapping, flags=flags)
    evaluation.reinit(cell)
    u = d.Function(space)
    u.assign(np.linspace(.1, 1.4, space.n_dofs))
    points = evaluation.quadrature_points
    shape_hessians = evaluation.shape_hessians
    local = u.snapshot()[1][cell.dof_indices]
    expected_hessians = np.einsum("i,qijk->qjk", local, shape_hessians)
    gradients = evaluation.get_function_gradients(u)
    np.testing.assert_allclose(u.gradient_at(points, mapping=mapping, cell=cell),
                               gradients, atol=2e-10, rtol=0.)
    np.testing.assert_allclose(u.hessian_at(points, mapping=mapping, cell=cell),
                               expected_hessians, atol=2e-9, rtol=0.)
    np.testing.assert_allclose(d.evaluate(ufl.grad(u), points, mapping=mapping, cell=cell),
                               gradients, atol=2e-10, rtol=0.)


def test_vector_gradient_and_tensor_expression(square, monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    space = d.VectorFunctionSpace(square, "Q", 1)
    vector = d.Function(space)
    nodes = d.DoFTools.map_dofs_to_support_points(space.dof_handler)
    x, y = nodes.T
    values = x*y + 2.*x
    for cell in space.active_cells():
        indices = cell.dof_indices[1::2]
        values[indices] = 3.*y[indices] - x[indices]
    vector.assign(values)
    point = (.21, .37)
    jacobian = np.array([[point[1] + 2., point[0]], [-1., 3.]])
    np.testing.assert_allclose(vector.gradient_at(point), jacobian, atol=2e-14, rtol=0.)
    np.testing.assert_allclose(d.evaluate(ufl.grad(vector), point), jacobian, atol=2e-14, rtol=0.)
    assert vector.hessian_at(point).shape == (2, 2, 2)
    tensor = ufl.outer(vector, vector)
    exact_value = vector.at(point)
    np.testing.assert_allclose(d.evaluate(tensor, [point])[0], np.outer(exact_value, exact_value),
                               atol=2e-14, rtol=0.)


def test_piecewise_linear_derivative_and_nonlinear_traces(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [2, 1], (0., 0.), (2., 1.))
    space = d.FunctionSpace(mesh, "Q", 1)
    u = d.Function(space)
    nodes = d.DoFTools.map_dofs_to_support_points(space.dof_handler)
    u.assign(np.where(nodes[:, 0] <= 1., nodes[:, 0], 3. * nodes[:, 0] - 2.))
    left, right = sorted(space.active_cells(), key=lambda cell: cell.center[0])
    face = (1., .4)
    gradient = ufl.grad(u)
    energy = ufl.inner(gradient, gradient)

    assert u.at(face) == pytest.approx(1.)
    with pytest.raises(ValueError, match="ambiguous traces"):
        u.gradient_at(face)
    with pytest.raises(ValueError, match="ambiguous traces"):
        d.evaluate(energy, face)
    np.testing.assert_allclose(u.gradient_at(face, cell=left), [1., 0.], atol=1e-14, rtol=0.)
    assert d.evaluate(energy, face, cell=right) == pytest.approx(9.)
    expected = np.array([1., 9.] if left.active_cell_index < right.active_cell_index else [9., 1.])
    np.testing.assert_allclose(d.evaluate(energy, face, traces="all"), expected)
    assert d.evaluate(energy, face, traces="average") == pytest.approx(5.)
    averaged_gradient = d.evaluate(gradient, face, traces="average")
    np.testing.assert_allclose(averaged_gradient, [2., 0.])
    assert np.dot(averaged_gradient, averaged_gradient) == pytest.approx(4.)
    rows = d.evaluate(energy, [face, (.2, .4)], traces="all")
    assert [row.shape for row in rows] == [(2,), (1,)]
    np.testing.assert_allclose(rows[1], [1.])


def test_geometry_and_independent_fields(square, monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    x, y = ufl.SpatialCoordinate(square)
    constant = d.Constant(square, 2.)
    point = (.2, .3)
    assert d.evaluate(x + constant * y, point) == pytest.approx(.8)
    np.testing.assert_allclose(d.evaluate(x + y, (.5, .3), traces="all"), [.8, .8])
    with pytest.raises(ValueError, match="outside"):
        d.evaluate(x, (4., .3))
    with pytest.raises(FloatingPointError, match="batch lane 0|invalid domain"):
        d.evaluate(ufl.ln(x - y), point)

    dg = d.FunctionSpace(square, "DG", 0)
    q = d.Function(dg)
    q.assign(np.full(dg.n_dofs, 2.))
    continuous = d.FunctionSpace(square, "Q", 1)
    u = d.Function(continuous)
    u.assign(d.DoFTools.map_dofs_to_support_points(continuous.dof_handler)[:, 0])
    assert d.evaluate(q * u, point) == pytest.approx(.4)
    np.testing.assert_allclose(d.evaluate(q * u, (.5, .3), traces="all"), [1., 1.])


def test_point_expression_invalid_and_stale_inputs(square, monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    space = d.FunctionSpace(square, "Q", 1)
    field = d.Function(space)
    point = (.21, .32)
    with pytest.raises(ValueError, match="argument"):
        d.evaluate(ufl.TestFunction(space), point)
    with pytest.raises(ValueError, match="domain"):
        d.evaluate(ufl.as_ufl(2.), point)
    with pytest.raises(ValueError, match="FacetNormal|normal"):
        d.evaluate(ufl.FacetNormal(square.ufl_domain()), point)
    with pytest.raises(ValueError, match="coordinates"):
        field.hessian_at([(0.21, 0.32, 0.)])
    with pytest.raises(ValueError, match="mutually exclusive"):
        field.gradient_at(point, cell=next(iter(space.active_cells())), traces="all")
    with pytest.raises(ValueError, match="nonfinite"):
        field.gradient_at((np.nan, .2))
    with pytest.raises(ValueError, match="Hessians|derivative"):
        d.evaluate(ufl.grad(ufl.grad(field)), point)

    d.DoFRenumbering.Cuthill_McKee(space.dof_handler)
    with pytest.raises(ValueError, match="stale"):
        d.evaluate(ufl.grad(field), point)
    with pytest.raises(ValueError, match="stale"):
        field.gradient_at(point)


def test_point_derivatives_in_an_embedded_context(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    context = d.Dimensions(1, 3)
    mesh = context.Triangulation()
    context.GridGenerator.line_segment(mesh, [0., 0., 0.], [1., 0., 0.])
    space = context.FunctionSpace(mesh, "Q", 1)
    field = context.Function(space)
    nodes = context.DoFTools.map_dofs_to_support_points(space.dof_handler)
    field.assign(2. * nodes[:, 0])
    point = (.3, 0., 0.)
    np.testing.assert_allclose(field.gradient_at(point), [2., 0., 0.], atol=1e-14, rtol=0.)
    np.testing.assert_allclose(context.evaluate(ufl.grad(field), point), [2., 0., 0.], atol=1e-14, rtol=0.)
