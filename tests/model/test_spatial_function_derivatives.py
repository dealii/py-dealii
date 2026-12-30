"""Physical scalar derivatives through direct methods and the callback adapter."""

import numpy as np
import pytest

import dealii as d
from dealii import dimensions
from dealii.spatial_function import _evaluate_scalar_callback


@pytest.mark.parametrize("operation", ["gradient", "hessian"])
def test_anisotropic_polynomial_in_independent_contexts(operation, monkeypatch):
    def unexpected_native_lookup(*args):
        pytest.fail("SpatialFunction requested a native backend")

    monkeypatch.setattr(dimensions, "_native_backend", unexpected_native_lookup)
    surface, volume = d.Dimensions(2, 3), d.Dimensions(3)

    class Plane(d.SpatialFunction):
        def gradient(self, x, component=0):
            return [4 * x[0] + 3 * x[1], 3 * x[0] + 18 * x[1]]

        def hessian(self, x, component=0):
            return [[4, 3], [3, 18]]

    def gradient_3d(self, x, component=0):
        return [
            4 * x[0] + 3 * x[1],
            3 * x[0] + 18 * x[1] - 5 * x[2],
            -5 * x[1] + x[2],
        ]

    def hessian_3d(self, x, component=0):
        return [[4, 3, 0], [3, 18, -5], [0, -5, 1]]

    class Volume(volume.SpatialFunction):
        gradient = gradient_3d
        hessian = hessian_3d

    class Surface(surface.SpatialFunction):
        gradient = gradient_3d
        hessian = hessian_3d

    points = np.array([[2, -1, 4], [-3, 8, 1], [1, 4, -2]])
    for callback, context in ((Plane(), d.Dimensions(2)), (Volume(), volume), (Surface(), surface)):
        X = points[:, :context.spacedim]
        # Coefficients of 2x² + 3xy + 9y², plus z²/2 − 5yz in physical 3D.
        matrix = np.array([[4, 3, 0], [3, 18, -5], [0, -5, 1]])
        matrix = matrix[:context.spacedim, :context.spacedim]
        expected = X @ matrix if operation == "gradient" else np.broadcast_to(
            matrix, (len(X), *matrix.shape)
        )
        point_method = getattr(callback, operation)
        batch_method = getattr(callback, f"{operation}_list")
        for point, reference in zip(X, expected):
            np.testing.assert_array_equal(point_method(x=point, component=np.int64(0)), reference)
        for n in (0, 1, len(X)):
            np.testing.assert_array_equal(batch_method(X=X[:n]), expected[:n])
            actual = _evaluate_scalar_callback(callback, X[:n], context=context, operation=operation)
            assert actual.dtype == np.float64 and actual.flags.owndata
            np.testing.assert_array_equal(actual, expected[:n])

    with pytest.raises(ValueError, match=r"expects dimensions \(3, 3\), got \(2, 3\)"):
        _evaluate_scalar_callback(Surface(), points, context=volume, operation=operation)


@pytest.mark.parametrize("n", [0, 1, 4])
@pytest.mark.parametrize("operation", ["gradient", "hessian"])
def test_explicit_gaussian_batches_and_callback_ownership(n, operation):
    centers = np.array([[-0.5, 0.5], [-0.5, -0.5], [0.5, -0.5]])
    width = 0.125
    points = np.frombuffer(bytearray(n * 2 * 8), dtype=np.float64).reshape(n, 2)
    points[:] = np.array([[-0.5, 0.5], [-0.48, 0.41], [0.37, -0.59], [-0.41, -0.63]])[:n]
    saved = []

    def evaluate(X, derivative):
        offsets = (X[:, None, :] - centers) / width
        peaks = np.exp(-np.sum(offsets**2, axis=2))
        if derivative == "gradient":
            result = -2 * np.einsum("nk,nki->ni", peaks, offsets) / width
        else:
            result = (4 * np.einsum("nk,nki,nkj->nij", peaks, offsets, offsets)
                      - 2 * peaks.sum(axis=1)[:, None, None] * np.eye(2)) / width**2
        saved.append((X, result))
        return result

    class Gaussians(d.SpatialFunction):
        def gradient(self, x, component=0):
            pytest.fail("the batch override called gradient")

        def hessian(self, x, component=0):
            pytest.fail("the batch override called hessian")

        def gradient_list(self, X, component=0):
            assert component == 0
            return evaluate(X, "gradient")

        def hessian_list(self, X, component=0):
            assert component == 0
            return evaluate(X, "hessian")

    # Independent reference by adding the pointwise contribution of each peak.
    expected = []
    for point in points:
        terms = []
        for center in centers:
            y = point - center
            peak = np.exp(-(y @ y) / width**2)
            if operation == "gradient":
                terms.append((-2 * peak / width**2) * y)
            else:
                terms.append(peak * (4 * np.outer(y, y) / width**4 - 2 * np.eye(2) / width**2))
        expected.append(sum(terms))
    shape = (n, 2) if operation == "gradient" else (n, 2, 2)
    expected = np.array(expected).reshape(shape)

    gaussians = Gaussians()
    direct = getattr(gaussians, f"{operation}_list")(X=points)
    assert len(saved) == 1
    result = _evaluate_scalar_callback(gaussians, points, context=d.Dimensions(2), operation=operation)
    assert len(saved) == 2
    for X, output in saved:
        assert not X.flags.writeable and not np.shares_memory(X, points)
        np.testing.assert_array_equal(X, points)
        output.fill(np.nan)
    points.fill(np.nan)
    for X, _ in saved:
        assert np.isfinite(X).all()
    for actual in (direct, result):
        assert actual.dtype == np.float64 and actual.flags.owndata and actual.flags.c_contiguous
        np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-13)


@pytest.mark.parametrize("operation", ["gradient", "hessian"])
@pytest.mark.parametrize("batched", [False, True])
def test_derivative_validation_and_original_exception(operation, batched):
    name = f"{operation}_list" if batched else operation
    shape = (2,) if operation == "gradient" else (2, 2)
    if batched:
        shape = (1, *shape)
    results = iter([np.zeros((1,)), np.zeros(shape, dtype=complex), np.full(shape, np.nan)])
    calls = []
    failure = TypeError("raised by user derivative")

    def callback(self, points, component=0):
        assert component == 0
        assert points.dtype == np.float64 and not points.flags.writeable
        calls.append(points)
        if len(calls) == 4:
            raise failure
        return next(results)

    field = type("Field", (d.SpatialFunction,), {name: callback})()
    derivative = getattr(field, name)
    point = [1, 2]
    valid = [point] if batched else point
    for invalid, error, match in (
        ([1], ValueError, "shape"),
        ([1, np.nan], ValueError, "finite"),
        ([1, 2j], TypeError, "dtype"),
    ):
        with pytest.raises(error, match=match):
            derivative([invalid] if batched else invalid)
    for component in (-1, 1, 0.0, False, np.bool_(False)):
        error = ValueError if type(component) is int else TypeError
        with pytest.raises(error, match="component"):
            derivative(valid, component=component)
    assert not calls

    def evaluate():
        # Check validation and exception propagation through the consumer path as well.
        return _evaluate_scalar_callback(field, [point], context=d.Dimensions(2), operation=operation)

    for i, (error, match) in enumerate(
        ((ValueError, "shape"), (TypeError, "dtype"), (ValueError, "finite")), start=1
    ):
        with pytest.raises(error, match=match):
            evaluate()
        assert len(calls) == i
    with pytest.raises(TypeError) as raised:
        evaluate()
    assert raised.value is failure
    assert len(calls) == 4


def test_only_the_requested_operation_is_required():
    class ValueOnly(d.SpatialFunction):
        def value(self, x, component=0):
            return x[0] + 2 * x[1]

    class GradientOnly(d.SpatialFunction):
        def gradient_list(self, X, component=0):
            return np.broadcast_to([1, 2], X.shape)

    s = d.Dimensions(2)
    points = [[1, 2]]
    np.testing.assert_array_equal(_evaluate_scalar_callback(ValueOnly(), points, context=s), [5])
    np.testing.assert_array_equal(
        _evaluate_scalar_callback(GradientOnly(), points, context=s, operation="gradient"), [[1, 2]]
    )
    with pytest.raises(NotImplementedError, match="gradient"):
        GradientOnly().gradient(points[0])
    with pytest.raises(NotImplementedError, match="hessian"):
        GradientOnly().hessian(points[0])
    with pytest.raises(NotImplementedError, match="hessian"):
        _evaluate_scalar_callback(GradientOnly(), points, context=s, operation="hessian")
    for callback in (ValueOnly(), lambda x: 0, s.vectorized(lambda X: np.zeros(len(X)))):
        with pytest.raises(NotImplementedError, match="gradient"):
            _evaluate_scalar_callback(callback, np.empty((0, 2)), context=s, operation="gradient")
