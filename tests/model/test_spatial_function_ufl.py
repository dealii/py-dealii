"""Check compiled physical derivatives and their existing runtime consumers."""

import json
import weakref

import numpy as np
import pytest
import ufl

import dealii as d
from dealii.binding import spatial_functions
from dealii.model.objects import _LagrangeElement
from dealii.spatial_function import _evaluate_scalar_callback, _is_spatial_callback


WIDTH = 1 / 8
CENTERS = np.array([[-0.5, 0.5], [-0.5, -0.5], [0.5, -0.5]])
POINTS = np.vstack((CENTERS, [[-0.44, 0.53], [0.53, -0.41], [0.11, 0.24]]))


def symbolic_domain(cell="quadrilateral", spacedim=2):
    return ufl.Mesh(_LagrangeElement(1, ufl.Cell(cell), (spacedim,)))


def gaussians(domain, centers):
    x = ufl.SpatialCoordinate(domain)
    offsets = (x - ufl.as_vector(center.tolist()) for center in centers)
    return sum(ufl.exp(-ufl.dot(y, y) / WIDTH**2) for y in offsets)


def gaussian_data(points, centers):
    offsets = points[:, None, :] - centers
    distances = np.sum(offsets**2, axis=-1)
    factors = np.exp(-distances / WIDTH**2)
    gradient = (-2 / WIDTH**2) * offsets * factors[..., None]
    hessian = (
        (4 / WIDTH**4) * offsets[..., :, None] * offsets[..., None, :]
        - (2 / WIDTH**2) * np.eye(points.shape[1])
    ) * factors[..., None, None]
    forcing = (1 + 2 * points.shape[1] / WIDTH**2 - 4 * distances / WIDTH**4) * factors
    return tuple(np.sum(data, axis=1) for data in (factors, gradient, hessian, forcing))


@pytest.mark.parametrize("count", [1, 3])
def test_compiled_gaussians_and_strong_forcing(tmp_path, count):
    s = d.Dimensions(2)
    expression = gaussians(symbolic_domain(), CENTERS[:count])
    exact = s.SpatialFunction.from_ufl(expression, cache_dir=tmp_path)
    forcing = s.SpatialFunction.from_ufl(-ufl.div(ufl.grad(expression)) + expression, cache_dir=tmp_path)
    values, gradients, hessians, rhs = gaussian_data(POINTS, CENTERS[:count])
    assert isinstance(exact, s.SpatialFunction)
    assert _is_spatial_callback(exact)
    for operation, expected in zip(("value", "gradient", "hessian"), (values, gradients, hessians)):
        single = getattr(exact, operation)
        batch = getattr(exact, f"{operation}_list")
        np.testing.assert_allclose(batch(POINTS), expected, atol=2e-13, rtol=2e-13)
        np.testing.assert_allclose([single(point) for point in POINTS], expected, atol=2e-13, rtol=2e-13)
        callback = _evaluate_scalar_callback(exact, POINTS, context=s, operation=operation)
        assert callback.flags.owndata and callback.flags.c_contiguous
        np.testing.assert_allclose(callback, expected, atol=2e-13, rtol=2e-13)
    actual_rhs = forcing.value_list(POINTS)
    np.testing.assert_allclose(actual_rhs, rhs, atol=2e-13, rtol=2e-13)
    np.testing.assert_allclose(
        actual_rhs, exact.value_list(POINTS) - np.trace(exact.hessian_list(POINTS), axis1=1, axis2=2),
        atol=2e-13, rtol=2e-13,
    )


def test_breather_math_and_derivatives_at_intrinsic_interval_points(tmp_path):
    domain = symbolic_domain("interval", 1)
    x = ufl.SpatialCoordinate(domain)[0]
    points = np.array([[-.75], [-.25], [0.], [.625]])
    scale = 1.5
    phase = scale * x
    expression = (
        ufl.sin(phase) + ufl.cos(phase) + ufl.atan(phase)
        + ufl.sqrt(phase + 2.) + ufl.cosh(phase)
    )
    spatial = d.Dimensions(1).SpatialFunction.from_ufl(expression, cache_dir=tmp_path)
    p = scale * points[:, 0]
    values = np.sin(p) + np.cos(p) + np.arctan(p) + np.sqrt(p + 2.) + np.cosh(p)
    derivatives = scale * (
        np.cos(p) - np.sin(p) + 1. / (1. + p**2) + .5 / np.sqrt(p + 2.) + np.sinh(p)
    )
    second_derivatives = scale**2 * (
        -np.sin(p) - np.cos(p) - 2. * p / (1. + p**2)**2
        - .25 / (p + 2.)**1.5 + np.cosh(p)
    )
    np.testing.assert_allclose(spatial.value_list(points), values, atol=2e-13, rtol=2e-13)
    np.testing.assert_allclose(spatial.gradient_list(points)[:, 0], derivatives, atol=2e-13, rtol=2e-13)
    np.testing.assert_allclose(
        spatial.hessian_list(points)[:, 0, 0], second_derivatives, atol=2e-13, rtol=2e-13,
    )


def test_polynomial_physical_axes_and_kernel_reuse(tmp_path, monkeypatch):
    compiled = []
    batches = []
    compile_kernel = spatial_functions.compile_kernel

    def track_kernel(layout, **options):
        kernel = compile_kernel(layout, **options)
        evaluate_batch = kernel.evaluate_batch

        def track_batch(points):
            batches.append(len(points))
            return evaluate_batch(points)

        kernel.evaluate_batch = track_batch
        compiled.append((layout.output_shape, kernel))
        return kernel

    monkeypatch.setattr(spatial_functions, "compile_kernel", track_kernel)
    x, y = ufl.SpatialCoordinate(symbolic_domain())
    expression = 2*x*x + 3*x*y*y - 5*y**3 + 7*x - 11*y + 13
    exact = d.SpatialFunction.from_ufl(expression, cache_dir=tmp_path)
    assert exact.hessian_list(np.empty((0, 2))).shape == (0, 2, 2)
    assert exact.gradient_list(np.empty((0, 2))).shape == (0, 2)
    assert exact.value_list(np.empty((0, 2))).shape == (0,)
    assert compiled == []

    points = np.array([[0.2, -0.7], [-0.8, 0.9], [0.6, 0.5]])
    X, Y = points.T
    expected_gradient = np.column_stack((4*X + 3*Y**2 + 7, 6*X*Y - 15*Y**2 - 11))
    expected_hessian = np.column_stack((np.full(len(X), 4.), 6*Y, 6*Y, 6*X - 30*Y)).reshape(-1, 2, 2)
    np.testing.assert_allclose(exact.gradient_list(points), expected_gradient, atol=1e-14)
    np.testing.assert_allclose(exact.gradient(points[1]), expected_gradient[1], atol=1e-14)
    np.testing.assert_allclose(exact.hessian_list(points), expected_hessian, atol=1e-14)
    np.testing.assert_allclose(exact.hessian(points[0]), expected_hessian[0], atol=1e-14)
    assert [shape for shape, _ in compiled] == [(2,), (2, 2)]
    assert batches == [3, 1, 3, 1]

    forcing = d.SpatialFunction.from_ufl(expression - ufl.div(ufl.grad(expression)), cache_dir=tmp_path)
    for _ in range(2):
        actual = forcing.value_list(points)
        expected = 2*X**2 + 3*X*Y**2 - 5*Y**3 + 7*X - 11*Y + 13 - (4 + 6*X - 30*Y)
        np.testing.assert_allclose(actual, expected, atol=1e-14)
    assert [shape for shape, _ in compiled] == [(2,), (2, 2), ()]

    same = d.SpatialFunction.from_ufl(expression, cache_dir=tmp_path)
    np.testing.assert_allclose(same.hessian_list(points), expected_hessian, atol=1e-14)
    assert compiled[-1][1].path == compiled[1][1].path
    manifest = json.loads(compiled[-1][1].manifest_path.read_text())
    assert manifest["output_shape"] == [2, 2]
    assert manifest["version"] == 4


def test_embedded_dimensions_literals_and_bad_samples(tmp_path):
    s = d.Dimensions(1, 3)
    domain = symbolic_domain("interval", 3)
    x, y, z = ufl.SpatialCoordinate(domain)
    points = [[-1., 2., 3.], [2., 3., 4.]]
    exact = s.SpatialFunction.from_ufl(x*z + 2*y*y, cache_dir=tmp_path)
    np.testing.assert_allclose(exact.value_list(points), [5., 26.])
    np.testing.assert_allclose(exact.gradient(points[0]), [3., 8., -1.])
    np.testing.assert_array_equal(exact.hessian(points[0]), [[0, 0, 1], [0, 4, 0], [1, 0, 0]])
    literal = s.SpatialFunction.from_ufl(ufl.as_ufl(2.5), cache_dir=tmp_path)
    np.testing.assert_array_equal(literal.value_list(points), [2.5, 2.5])
    np.testing.assert_array_equal(literal.gradient_list(points), np.zeros((2, 3)))
    np.testing.assert_array_equal(literal.hessian_list(points), np.zeros((2, 3, 3)))

    quotient = s.SpatialFunction.from_ufl(1/x, cache_dir=tmp_path)
    with pytest.raises(FloatingPointError, match="batch lane 1"):
        quotient.value_list([points[0], [0, 0, 0], points[1]])
    assert quotient.value(points[1]) == 0.5
    with pytest.raises(ValueError, match="shape"):
        exact.value([[1., 2., 3.]])
    with pytest.raises(ValueError, match="finite"):
        exact.gradient([0, np.inf, 1])
    with pytest.raises(TypeError, match="real integer or floating"):
        exact.hessian_list([[True, True, False]])
    with pytest.raises(TypeError, match="component"):
        exact.value(points[0], component=False)
    with pytest.raises(ValueError, match="component must be 0"):
        exact.gradient(points[0], component=1)


def test_reject_dependencies_without_a_cell_or_binding():
    pytest.importorskip("dealii._native")
    tria = d.Triangulation()
    d.GridGenerator.hyper_cube(tria)
    V = d.FunctionSpace(tria, "Q", 1)
    x = ufl.SpatialCoordinate(tria)
    other = ufl.SpatialCoordinate(symbolic_domain())
    cases = (
        (x[0] * ufl.dx, "without measures"),
        (ufl.dx, "without measures"),
        (x, "expects a scalar"),
        (x[ufl.Index()], "free indices"),
        (ufl.TestFunction(V), "form argument"),
        (d.Function(V), "discrete field requires a cell"),
        (ufl.FacetNormal(tria)[0], "FacetNormal requires a cell or face"),
        (ufl.CellDiameter(tria), "CellDiameter requires a cell or face"),
        (ufl.Constant(tria.ufl_domain()), "bound dealii.Constant"),
        (x[0] + other[1], "single UFL mesh domain"),
        (ufl.as_ufl(1j), "expects a real expression"),
    )
    for expression, error in cases:
        with pytest.raises(ValueError, match=error):
            d.SpatialFunction.from_ufl(expression)
    with pytest.raises(ValueError, match=r"expects dimensions \(2, 3\), got \(2, 2\)"):
        d.Dimensions(2, 3).SpatialFunction.from_ufl(x[0])


def test_bound_constants_are_sampled_again_and_retain_the_domain(tmp_path):
    pytest.importorskip("dealii._native")
    tria = d.Triangulation()
    d.GridGenerator.hyper_cube(tria)
    x = ufl.SpatialCoordinate(tria)
    amplitude = d.Constant(tria, 2.)
    slope = d.Constant(tria, [3., 4.])
    exact = d.SpatialFunction.from_ufl(amplitude * x[0]**2 + ufl.dot(slope, x), cache_dir=tmp_path)
    tria_ref = weakref.ref(tria)
    del x, tria
    assert tria_ref() is not None
    tria_ref().refine_global(1)
    assert exact.value([0.5, 0.25]) == 3.
    np.testing.assert_array_equal(exact.gradient([0.5, 0.25]), [5., 4.])
    np.testing.assert_array_equal(exact.hessian([0.5, 0.25]), [[4., 0.], [0., 0.]])
    artifact_count = len(list(tmp_path.glob("*/manifest.json")))
    amplitude.assign(6.)
    slope.assign([-1., 2.])
    assert exact.value([0.5, 0.25]) == 1.5
    np.testing.assert_array_equal(exact.gradient([0.5, 0.25]), [5., 2.])
    np.testing.assert_array_equal(exact.hessian([0.5, 0.25]), [[12., 0.], [0., 0.]])
    assert len(list(tmp_path.glob("*/manifest.json"))) == artifact_count == 3


def test_same_gaussian_expression_in_coordinate_dirichlet_path(tmp_path):
    pytest.importorskip("dealii._native")
    s = d.Dimensions(2)
    tria = s.Triangulation()
    s.GridGenerator.subdivided_hyper_rectangle(tria, [2, 2], [-0.5, -0.5], [0.5, 0.5])
    V = s.FunctionSpace(tria, "Q", 1)
    expression = gaussians(tria, CENTERS)
    exact = s.SpatialFunction.from_ufl(expression, cache_dir=tmp_path)
    nodes = s.DoFTools.map_dofs_to_support_points(V.dof_handler)
    constraints = s.prepare_constraints(V, [s.DirichletBC(V, expression, "on_boundary")])
    dofs = [index for index in range(V.n_dofs) if constraints.is_constrained(index)]
    assert len(dofs) == 8
    values = [constraints.inhomogeneity(index) for index in dofs]
    expected = gaussian_data(nodes[dofs], CENTERS)[0]
    np.testing.assert_allclose(values, expected, atol=2e-13, rtol=2e-13)
    np.testing.assert_allclose(exact.value_list(nodes[dofs]), expected, atol=2e-13, rtol=2e-13)
