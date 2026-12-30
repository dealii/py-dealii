"""Scalar callbacks on NumPy points, with an optional native FEValues check."""

import numpy as np
import pytest

import dealii as d
from dealii import dimensions
from dealii.spatial_function import _evaluate_scalar_callback, _is_spatial_callback


@pytest.mark.parametrize("n", [0, 1, 3])
def test_point_and_batch_callbacks_across_contexts(n, monkeypatch):
    def unexpected_native_lookup(*args):
        pytest.fail("SpatialFunction requested a native backend")

    monkeypatch.setattr(dimensions, "_native_backend", unexpected_native_lookup)
    contexts = (d.Dimensions(2), d.Dimensions(3), d.Dimensions(2, 3))
    assert contexts[0].SpatialFunction is d.SpatialFunction
    assert len({s.SpatialFunction for s in contexts}) == len(contexts)
    for s in contexts:
        assert isinstance(s.SpatialFunction, type)
        assert s.SpatialFunction is d.Dimensions(s.dim, s.spacedim).SpatialFunction
        # A noncontiguous input with distinct rows makes order errors visible.
        points = np.array([[2, -1, 3], [0, 1, -2], [4, -3, 0]])[:n, :s.spacedim][:, ::-1]
        seen_points = []
        seen_batches = []

        def g(x):
            assert isinstance(x, np.ndarray)
            assert x.shape == (s.spacedim,) and x.dtype == np.float64
            seen_points.append(x)
            return x @ x

        class Callable:
            def __call__(self, x):
                return g(x)

        class PointFunction(s.SpatialFunction):
            def value(self, x, component=0):
                assert component == 0
                return g(x)

        @s.vectorized
        def g_batch(X):
            assert isinstance(X, np.ndarray)
            assert X.shape == (n, s.spacedim) and X.dtype == np.float64
            seen_batches.append(X)
            return np.sum(X**2, axis=1)

        class BatchFunction(s.SpatialFunction):
            def value(self, x, component=0):
                pytest.fail("overridden value_list fell back to value")

            def value_list(self, X, component=0):
                assert component == 0
                seen_batches.append(X)
                return np.sum(X**2, axis=1)

        expected = np.sum(points**2, axis=1)
        for callback in (g, Callable(), PointFunction(), g_batch, BatchFunction()):
            assert _is_spatial_callback(callback)
            result = _evaluate_scalar_callback(callback, points, context=s)
            assert result.shape == (n,) and result.dtype == np.float64 and result.flags.owndata
            np.testing.assert_array_equal(result, expected)

        assert len(seen_points) == 3 * n
        np.testing.assert_array_equal(
            np.asarray(seen_points).reshape(3 * n, s.spacedim), np.tile(points, (3, 1))
        )
        assert len(seen_batches) == 2
        for batch in seen_batches:
            np.testing.assert_array_equal(batch, points)


def test_default_value_list_and_module_shortcuts_are_callable_directly():
    class ComponentValues(d.SpatialFunction):
        def value(self, x, component=0):
            return x[component]

    points = np.array([[1.5, 2.5], [3.5, 4.5]])
    values = ComponentValues()
    assert (values.dim, values.spacedim) == (2, 2)
    np.testing.assert_array_equal(values.value_list(points), points[:, 0])
    np.testing.assert_array_equal(values.value_list(points, component=1), points[:, 1])

    def rhs_batch(X):
        return 4 * np.sum(X**4, axis=1)

    for adapt in (d.vectorized, d.Dimensions(2).vectorized):
        adapted = adapt(rhs_batch)
        assert adapted.__name__ == rhs_batch.__name__
        np.testing.assert_array_equal(adapted(points), rhs_batch(points))


@pytest.mark.parametrize("kind", ["class", "decorator"])
def test_context_mismatch_is_checked_before_calling_even_at_equal_spacedim(kind):
    surface, volume = d.Dimensions(2, 3), d.Dimensions(3)

    def fail(*args):
        pytest.fail("a foreign callback was invoked")

    class SurfaceFunction(surface.SpatialFunction):
        def value_list(self, X, component=0):
            fail()

    callback = SurfaceFunction() if kind == "class" else surface.vectorized(fail)
    with pytest.raises(ValueError, match=r"expects dimensions \(3, 3\), got \(2, 3\)"):
        _evaluate_scalar_callback(callback, np.ones((1, 3)), context=volume)


@pytest.mark.parametrize(
    "points,error,match",
    [
        ([1, 2], ValueError, "shape"),
        ([[[1, 2]]], ValueError, "shape"),
        ([[1, 2, 3]], ValueError, "shape"),
        ([[1, np.inf]], ValueError, "finite"),
        ([[1 + 0j, 2]], TypeError, "dtype"),
        ([["1", "2"]], TypeError, "dtype"),
    ],
)
def test_invalid_points_are_rejected_before_user_code(points, error, match):
    def fail(x):
        pytest.fail("callback received invalid points")

    with pytest.raises(error, match=match):
        _evaluate_scalar_callback(fail, points, context=d.Dimensions(2))


@pytest.mark.parametrize(
    "kind,result,error,match",
    [
        ("point", [1], ValueError, "result must have shape"),
        ("point", np.nan, ValueError, "finite"),
        ("point", 1 + 0j, TypeError, "dtype"),
        ("point", True, TypeError, "dtype"),
        ("batch", 1, ValueError, "result must have shape"),
        ("batch", [[1]], ValueError, "result must have shape"),
        ("batch", [1, 2], ValueError, "result must have shape"),
        ("batch", [np.inf], ValueError, "finite"),
        ("batch", np.array([1], dtype=object), TypeError, "dtype"),
    ],
)
def test_invalid_results_are_rejected_without_retry(kind, result, error, match):
    calls = []

    def invalid(x):
        calls.append(x)
        return result

    s = d.Dimensions(2)
    callback = invalid if kind == "point" else s.vectorized(invalid)
    with pytest.raises(error, match=match):
        _evaluate_scalar_callback(callback, [[1, 2]], context=s)
    assert len(calls) == 1


@pytest.mark.parametrize("kind", ["point", "batch", "value", "value_list"])
def test_callback_exception_is_propagated_without_retry(kind):
    s = d.Dimensions(2)
    failure = TypeError("raised by user callback")
    calls = []

    def explode(X):
        calls.append(X)
        raise failure

    class PointFunction(s.SpatialFunction):
        def value(self, x, component=0):
            explode(x)

    class BatchFunction(s.SpatialFunction):
        def value_list(self, X, component=0):
            explode(X)

    callbacks = {
        "point": explode,
        "batch": s.vectorized(explode),
        "value": PointFunction(),
        "value_list": BatchFunction(),
    }
    with pytest.raises(TypeError) as raised:
        _evaluate_scalar_callback(callbacks[kind], [[1, 2], [2, 3]], context=s)
    assert raised.value is failure
    assert len(calls) == 1


def test_points_and_results_can_outlive_their_source_buffers():
    s = d.Dimensions(2)
    source = np.frombuffer(bytearray(4 * 8), dtype=np.float64).reshape(2, 2)
    source[:] = [[1, 2], [3, 4]]
    expected = source.copy()
    retained = []
    callback_result = np.array([5, 25])

    def remember(point):
        retained.append(point)
        return point @ point

    @s.vectorized
    def remember_batch(X):
        retained.append(X)
        return callback_result

    point_result = _evaluate_scalar_callback(remember, source, context=s)
    batch_result = _evaluate_scalar_callback(remember_batch, source, context=s)
    assert all(not np.shares_memory(array, source) for array in retained)
    assert all(not array.flags.writeable for array in retained)
    source.fill(0)
    callback_result.fill(0)
    del source, callback_result
    np.testing.assert_array_equal(retained[:2], expected)
    np.testing.assert_array_equal(retained[2], expected)
    np.testing.assert_array_equal(point_result, [5, 25])
    np.testing.assert_array_equal(batch_result, [5, 25])


def test_noncallable_inputs_are_rejected():
    assert not _is_spatial_callback(2)
    with pytest.raises(TypeError, match="expects a callable"):
        d.vectorized(2)
    with pytest.raises(TypeError, match="expects a Python callback"):
        _evaluate_scalar_callback(2, [[1, 2]], context=d.Dimensions(2))


def test_step_four_scalar_functions_on_physical_fe_values_points():
    pytest.importorskip("dealii._native")
    s = d.Dimensions(2)
    tria = s.Triangulation()
    s.GridGenerator.subdivided_hyper_rectangle(tria, [2, 1], (1, -3), (5, 3))
    space = s.FunctionSpace(tria, "Q", 1)
    fe = s.FEValues(space, s.QGauss(2), flags=s.update_quadrature_points)
    cells = iter(space.active_cells())
    fe.reinit(next(cells))
    X = fe.quadrature_points

    def rhs(x):
        return 4 * np.sum(x**4)

    @s.vectorized
    def rhs_batch(X):
        return 4 * np.sum(X**4, axis=1)

    def g(x):
        return x @ x

    @s.vectorized
    def g_batch(X):
        return np.sum(X**2, axis=1)

    for point, batch in ((rhs, rhs_batch), (g, g_batch)):
        expected = [point(x) for x in X]
        np.testing.assert_allclose(batch(X), expected, atol=1e-13, rtol=1e-14)
        np.testing.assert_allclose(
            _evaluate_scalar_callback(point, X, context=s), batch(X), atol=1e-13, rtol=1e-14
        )
    saved = []

    @s.vectorized
    def retain(X):
        saved.append(X)
        return np.sum(X**2, axis=1)

    expected = X.copy()
    retain(X)
    fe.reinit(next(cells))
    assert not np.array_equal(fe.quadrature_points, expected)
    del X, fe
    np.testing.assert_array_equal(saved[0], expected)
