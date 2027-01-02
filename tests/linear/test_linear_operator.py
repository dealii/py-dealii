"""Check lazy native linear actions against independent dense products."""

import gc

import numpy as np
import pytest

import dealii as d


def sparse(values):
    pattern = d.DynamicSparsityPattern(*values.shape)
    for row, column in np.ndindex(values.shape):
        pattern.add(row, column)
    compressed = d.SparsityPattern()
    compressed.copy_from(pattern)
    matrix = d.SparseMatrix(compressed, backend="dealii")
    for row, column in np.ndindex(values.shape):
        matrix.add(row, column, values[row, column])
    return matrix


def test_rectangular_native_actions_and_arithmetic():
    entries = np.array([[1., 2.], [3., 1.], [-1., 0.]])
    matrix = sparse(entries)
    a = matrix.as_operator()
    assert a.shape == (3, 2)
    assert a.T.shape == (2, 3)
    assert d.linear_operator(a) is a
    np.testing.assert_array_equal(a.reinit_domain_vector(), np.zeros(2))
    np.testing.assert_array_equal(a.reinit_range_vector(), np.zeros(3))
    x = np.array([3, -1], dtype=np.int16)
    y = np.array([1., 2., 4.])[::-1]
    np.testing.assert_allclose(a @ x, entries @ x)
    np.testing.assert_allclose(a * x, entries @ x)
    np.testing.assert_allclose(a.Tvmult(y), entries.T @ y)
    np.testing.assert_allclose(d.transpose_operator(matrix) @ y, entries.T @ y)
    nested = 2.5 * (a.T * a) - (a.T @ a) + (a.T @ a) * .5
    np.testing.assert_allclose(nested.vmult(x), 2 * entries.T @ entries @ x)
    np.testing.assert_allclose(nested.Tvmult(x), 2 * entries.T @ entries @ x)
    for bad in (lambda: a @ a, lambda: a + a.T, lambda: a @ [1.], lambda: a @ [[1., 2.]]):
        with pytest.raises(ValueError):
            bad()
    with pytest.raises(TypeError, match="real numeric"):
        a @ np.array([1j, 2j])


def test_live_sparse_and_jacobi_owners_survive_temporary_expressions():
    entries = np.array([[1., 2.], [3., 1.], [4., -1.]])
    matrix = sparse(entries)
    jacobi_matrix = sparse(np.diag([2., 4., 8.]))
    jacobi = d.PreconditionJacobi()
    jacobi.initialize(jacobi_matrix, .5)
    op = matrix.as_operator().T @ d.linear_operator(jacobi) @ matrix.as_operator()
    del jacobi
    gc.collect()
    x = np.array([-.5, 1.])
    weights = np.diag([.25, .125, .0625])
    np.testing.assert_allclose(op @ x, entries.T @ weights @ entries @ x)

    matrix.add(0, 0, 3.)
    entries[0, 0] += 3.
    jacobi_matrix.add(0, 1, 25.)
    del matrix
    gc.collect()
    np.testing.assert_allclose(op @ x, entries.T @ weights @ entries @ x)
    jacobi_matrix.add(1, 1, 2.)
    with pytest.raises(ValueError, match="Jacobi diagonal changed"):
        op @ x


def test_stale_dof_layout_invalidates_entire_expression():
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)
    dh = d.DoFHandler(mesh)
    dh.distribute_dofs(d.FE_Q(1))
    matrix = d.SparseMatrix(d.DoFTools.make_sparsity_pattern(dh))
    op = matrix.as_operator()
    expression = op.T @ op
    dh.distribute_dofs(d.FE_Q(2))
    with pytest.raises(ValueError, match="stale DoF layout"):
        expression @ np.ones(4)


def test_empty_maps():
    op = sparse(np.zeros((0, 0))).as_operator()
    assert op.shape == (0, 0)
    np.testing.assert_array_equal(op @ [], [])
    np.testing.assert_array_equal(op.T @ [], [])

    pattern = d.SparsityPattern()
    pattern.copy_from(d.DynamicSparsityPattern(3, 2))
    empty = d.SparseMatrix(pattern).as_operator()
    np.testing.assert_array_equal(empty @ [1., 2.], np.zeros(3))
    np.testing.assert_array_equal(empty.T @ [1., 2., 3.], np.zeros(2))


def test_independent_pattern_rejects_out_of_range_entries():
    pattern = d.DynamicSparsityPattern(2, 3)
    with pytest.raises(IndexError, match="out of range"):
        pattern.add(1, 3)
    assert pattern.n_nonzero_elements() == 0
