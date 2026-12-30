"""Check the prescription API and the native reference-entity handoff."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

import dealii as d
from dealii.assembly import QGauss
from dealii.quadrature import _native_quadrature


def resolve(rule, entity, *, face=None):
    from dealii._native import _quadrature_data

    return tuple(map(np.asarray, _quadrature_data(_native_quadrature(rule), entity, face)))


def test_dimension_contexts_share_prescriptions():
    for name in (
        "QGauss", "QGaussLobatto", "QMidpoint", "QTrapezoid",
        "QSimpson", "QIterated", "Quadrature",
    ):
        for context in (d.Dimensions(1), d.Dimensions(2), d.Dimensions(3), d.Dimensions(1, 3)):
            assert getattr(context, name) is getattr(d, name)
    assert QGauss is d.QGauss
    rule = d.QGauss(np.int64(3))
    assert rule.n == 3 and type(rule.n) is int
    with pytest.raises(FrozenInstanceError):
        rule.n = 4


def test_custom_snapshot_order_and_signed_weights():
    # Exercise Fortran order, strided weights and non-native byte order.
    points = np.asfortranarray([[0.7, 0.1], [0.2, 0.6], [0.0, 0.0]], dtype=np.float32)
    weights = np.array([3, 0, -2, 0, 1, 0], dtype=">i4")[::2]
    expected_points = points.astype(np.float64)
    expected_weights = weights.astype(np.float64)
    rule = d.Dimensions(2).Quadrature(points, weights)
    same = d.Quadrature(expected_points, expected_weights)
    changed_point = d.Quadrature(expected_points[::-1], expected_weights)
    changed_weight = d.Quadrature(expected_points, expected_weights[::-1])
    points[:] = 0
    weights[:] = 0

    assert rule == same
    assert len({rule, same, changed_point, changed_weight}) == 3
    for actual, expected in zip(resolve(rule, "Tri"), (expected_points, expected_weights)):
        np.testing.assert_array_equal(actual, expected)
    for value in (rule.points, rule.weights):
        assert value.dtype == np.float64 and value.flags.c_contiguous
        with pytest.raises(ValueError, match="WRITEABLE"):
            value.setflags(write=True)


def test_one_point_triangle_and_line_face_requests():
    triangle = d.Quadrature([[1 / 3, 1 / 3]], [0.5])
    points, weights = resolve(triangle, "Tri")
    np.testing.assert_array_equal(points, [[1 / 3, 1 / 3]])
    np.testing.assert_array_equal(weights, [0.5])
    np.testing.assert_allclose(weights @ points, [1 / 6, 1 / 6], rtol=0, atol=2e-14)
    with pytest.raises(ValueError, match="integration dimension 1, got 2"):
        resolve(triangle, "Tri", face=0)

    line = d.Dimensions(2).Quadrature([[0.6], [0.2]], [0.25, 0.75])
    for result in (resolve(line, "Line"), resolve(line, "Tri", face=0)):
        np.testing.assert_array_equal(result[0], [[0.6], [0.2]])
        np.testing.assert_array_equal(result[1], [0.25, 0.75])
    with pytest.raises(ValueError, match="integration dimension 0, got 1"):
        resolve(line, "Line", face=0)
    with pytest.raises(ValueError, match="face index"):
        resolve(line, "Tri", face=3)
    vertex = d.Quadrature(np.empty((1, 0)), [2.0])
    points, weights = resolve(vertex, "Line", face=1)
    assert points.shape == (1, 0)
    np.testing.assert_array_equal(weights, [2.0])


@pytest.mark.parametrize("degree", [1, 2])
def test_iterated_trapezoid_grid(degree):
    repeats = 2 * degree + 1
    rule = d.QIterated(d.QTrapezoid(), repeats)
    points, weights = resolve(rule, "Quad")
    nodes = np.linspace(0.0, 1.0, repeats + 1)
    axis_weights = np.ones(repeats + 1) / repeats
    axis_weights[[0, -1]] /= 2
    expected_points = [(x, y) for y in nodes for x in nodes]
    expected_weights = np.outer(axis_weights, axis_weights).ravel()
    np.testing.assert_allclose(points, expected_points, rtol=0, atol=2e-14)
    np.testing.assert_allclose(weights, expected_weights, rtol=0, atol=2e-14)
    assert len(np.unique(points, axis=0)) == (repeats + 1) ** 2


def test_iterated_explicit_base_and_shared_endpoint_weights():
    base = d.Quadrature([[1.0], [0.4], [0.0]], [1.25, -0.5, 0.25])
    rule = d.QIterated(base, 2)
    points, weights = resolve(rule, "Line")
    np.testing.assert_allclose(points.ravel(), [0.5, 0.2, 0.0, 1.0, 0.7], rtol=0, atol=2e-14)
    np.testing.assert_array_equal(weights, [0.75, -0.25, 0.125, 0.625, -0.25])
    nested = d.QIterated(rule, 2)
    assert nested.base == rule
    assert len(resolve(nested, "Line")[1]) == 9


@pytest.mark.parametrize("points,weights,error,match", [
    ([], [], ValueError, "rank"),
    (np.empty((0, 2)), [], ValueError, "nonempty"),
    ([[0.2, 0.3]], [0.5, 0.5], ValueError, "matching"),
    ([[0.2, 0.3]], [[1.0]], ValueError, "rank"),
    ([[0.2, np.nan]], [1.0], ValueError, "finite"),
    ([[0.2, 0.3]], [np.inf], ValueError, "finite"),
    ([[0.2 + 0j, 0.3]], [1.0], TypeError, "real"),
    ([[0.2, 0.3]], ["1.0"], TypeError, "real"),
    ([[0.2, 0.3]], [True], TypeError, "real"),
    (np.zeros((1, 4)), [1.0], ValueError, "dimension"),
])
def test_invalid_explicit_data(points, weights, error, match):
    with pytest.raises(error, match=match):
        d.Quadrature(points, weights)


@pytest.mark.parametrize("bad_count", [0, -1, True, np.bool_(True), 2.5])
def test_invalid_orders_and_repeat_counts(bad_count):
    for make in (d.QGauss, d.QGaussLobatto, lambda n: d.QIterated(d.QMidpoint(), n)):
        with pytest.raises(ValueError, match="integer"):
            make(bad_count)
    with pytest.raises(ValueError, match="at least 2"):
        d.QGaussLobatto(1)


def test_incompatible_rules_and_overflow():
    for rule in (d.QGaussLobatto(4), d.QMidpoint(), d.QTrapezoid(), d.QSimpson(),
                 d.QIterated(d.QGauss(2), 3)):
        with pytest.raises(ValueError, match="(incompatible with|requires).*Tri"):
            resolve(rule, "Tri")
        assert resolve(rule, "Tri", face=0)[0].shape[1] == 1
    max_count = int(np.iinfo(np.uintc).max)
    with pytest.raises(OverflowError, match="native unsigned"):
        d.QGauss(max_count + 1)
    with pytest.raises(OverflowError, match="Jacobi"):
        resolve(d.QGauss(max_count), "Line")
    with pytest.raises(OverflowError, match="weight calculation"):
        resolve(d.QGaussLobatto(10_000), "Line")
    with pytest.raises(OverflowError, match="point count"):
        resolve(d.QGauss(100_000), "Quad")
    with pytest.raises(OverflowError, match="point count"):
        resolve(d.QIterated(d.QTrapezoid(), max_count), "Line")
    with pytest.raises(OverflowError, match="point count"):
        resolve(d.QIterated(d.QGauss(2), 40_000), "Quad")
    with pytest.raises(OverflowError, match="point count"):
        resolve(d.QIterated(d.QGauss(1_000_000_000), 50), "Line")

    with pytest.raises(ValueError, match="one-dimensional"):
        d.QIterated(d.Quadrature([[0.5, 0.5]], [1.0]), 3)
    with pytest.raises(TypeError, match="prescription"):
        d.QIterated(3, 1)
    for points, weights, message in (
        ([[-0.1]], [1.0], r"\[0, 1\]"),
        ([[0.5]], [2.0], "sum to one"),
        ([[0.0], [0.0], [1.0]], [0.25, 0.25, 0.5], "unique endpoints"),
    ):
        with pytest.raises(ValueError, match=message):
            resolve(d.QIterated(d.Quadrature(points, weights), 2), "Line")
