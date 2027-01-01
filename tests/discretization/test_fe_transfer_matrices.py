"""Verify local native transfer matrices, orientation and dual action."""

import numpy as np
import pytest

import dealii as d

pytest.importorskip("dealii._native")


def _polynomial(points):
    axes = np.arange(1., points.shape[1] + 1.)
    return 2. + points @ axes + .25 * np.sum(points**2, axis=1)


def _child_points(points, child, cut_axes):
    result = points.copy()
    for bit, axis in enumerate(cut_axes):
        result[:, axis] = (points[:, axis] + ((child >> bit) & 1)) / 2.
    return result


@pytest.mark.parametrize("pair", ((1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3)))
def test_native_prolongation_and_restriction_of_a_quadratic_polynomial(pair):
    dim, spacedim = pair
    api = d.Dimensions(dim, spacedim)
    element = api.FE_Q(2)
    points = np.asarray(element._unit_support_points())
    parent = _polynomial(points)
    matrices = []
    for child in range(2**dim):
        prolongation = element.get_prolongation_matrix(child)
        restriction = element.get_restriction_matrix(child)
        assert prolongation.shape == restriction.shape == (len(parent), len(parent))
        child_values = _polynomial(_child_points(points, child, range(dim)))
        np.testing.assert_allclose(prolongation @ parent, child_values, rtol=0., atol=1e-13)
        matrices.append(restriction @ child_values)

    contributions = np.asarray(matrices)
    for index, value in enumerate(parent):
        column = contributions[:, index]
        if element.restriction_is_additive(index):
            assert column.sum() == pytest.approx(value, abs=1e-13)
        else:
            active = column[np.abs(column) > 1e-12]
            assert len(active) > 0
            np.testing.assert_allclose(active, value, rtol=0., atol=1e-13)
    np.testing.assert_allclose(
        api.FETools.apply_prolongation(element, (0,), parent),
        _polynomial(_child_points(points, 0, range(dim))), rtol=0., atol=1e-13,
    )


def test_anisotropic_child_and_independent_interpolation_matrix():
    element, destination = d.FE_Q(2), d.FE_Q(3)
    source_points = np.asarray(element._unit_support_points())
    target_points = np.asarray(destination._unit_support_points())
    source = _polynomial(source_points)
    child = element.get_prolongation_matrix(np.int64(1), refinement_case=1)
    np.testing.assert_allclose(child @ source, _polynomial(_child_points(source_points, 1, (0,))),
                               rtol=0., atol=1e-13)
    matrix = destination.get_interpolation_matrix(element)
    assert matrix.shape == (16, 9)
    np.testing.assert_allclose(matrix @ source, _polynomial(target_points), rtol=0., atol=1e-13)
    independent = destination.get_interpolation_matrix(element)
    matrix[:] = 0.
    del destination, element
    np.testing.assert_allclose(independent @ source, _polynomial(target_points), rtol=0., atol=1e-13)


def test_multilevel_prolongation_and_dual_pairing():
    element = d.FE_Q(2)
    path = (0, 3, 1)
    points = np.asarray(element._unit_support_points())
    source = _polynomial(points)
    for child in reversed(path):
        points = _child_points(points, child, (0, 1))
    dual = np.linspace(-2., 1., source.size)
    apply = d.FETools.apply_prolongation
    prolong = apply(element, iter(path), source)
    scatter = apply(element, path, dual, transpose=True)
    np.testing.assert_allclose(prolong, _polynomial(points), rtol=0., atol=1e-13)
    native_product = (
        element.get_prolongation_matrix(1)
        @ element.get_prolongation_matrix(3)
        @ element.get_prolongation_matrix(0)
    )
    np.testing.assert_allclose(prolong, native_product @ source, rtol=0., atol=1e-13)
    np.testing.assert_allclose(scatter, native_product.T @ dual, rtol=0., atol=1e-13)
    assert prolong @ dual == pytest.approx(source @ scatter, abs=1e-13)
    assert not np.allclose(element.get_restriction_matrix(0), element.get_prolongation_matrix(0).T)

    unchanged = apply(element, (), source)
    np.testing.assert_array_equal(unchanged, source)
    assert not np.shares_memory(unchanged, source)


def test_local_transfer_validates_element_refinement_and_storage():
    element = d.FE_Q(2)
    for matrix in (element.get_prolongation_matrix, element.get_restriction_matrix):
        for invalid in (-1, 4):
            with pytest.raises(ValueError, match="child"):
                matrix(invalid)
        with pytest.raises(TypeError, match="child"):
            matrix(True)
        with pytest.raises(ValueError, match="child"):
            matrix(2, refinement_case=1)
        with pytest.raises(ValueError, match="refinement_case"):
            matrix(0, refinement_case=0)
        with pytest.raises(ValueError, match="refinement_case"):
            matrix(0, refinement_case=4)
    with pytest.raises(ValueError, match="scalar FE_Q"):
        element.get_interpolation_matrix(d.FE_DGQ(0))
    with pytest.raises(ValueError, match="scalar FE_Q"):
        d.FE_Nothing().get_prolongation_matrix(0)
    with pytest.raises(ValueError, match="index"):
        element.restriction_is_additive(9)
    with pytest.raises(ValueError, match="local DoF"):
        d.FETools.apply_prolongation(element, (0,), [1.])
    with pytest.raises(ValueError, match="finite"):
        d.FETools.apply_prolongation(element, (0,), np.full(9, np.nan))
