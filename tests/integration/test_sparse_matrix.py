"""Verify raw sparse matrix assembly, structure ownership and DoF provenance."""

import numpy as np
import pytest
import ufl

import dealii as d
from dealii.assembly import prepare_constraints

pytest.importorskip("dealii._native")


def new_space(degree=2):
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [2, 1], (0., 0.), (2., 1.))
    return d.FunctionSpace(tria, "Q", degree)


def dense(matrix):
    rows, columns = matrix.shape
    return np.array([[matrix.el(i, j) for j in range(columns)] for i in range(rows)])


def test_add_rectangular_strided_and_repeated_blocks():
    space = new_space()
    pattern = d.DoFTools.make_sparsity_pattern(space.dof_handler)
    block = d.Dimensions(2).SparseMatrix(pattern)
    scalar = d.SparseMatrix(pattern)
    expected = np.zeros(block.shape)
    assert block.shape == (space.n_dofs, space.n_dofs)
    np.testing.assert_array_equal(dense(block), expected)

    def compare(rows, columns, values):
        block.add(rows, columns, values)
        for i, row in enumerate(rows):
            for j, column in enumerate(columns):
                scalar.add(row, column, values[i, j])
                expected[row, column] += float(values[i, j])
        np.testing.assert_array_equal(dense(block), expected)
        np.testing.assert_array_equal(dense(scalar), expected)

    left, right = tuple(space.active_cells())
    ids = left.dof_indices
    rows = ids[[2, 0, 4, 1, 5, 6]][::2]
    columns = ids.astype(np.int32)[7::-2]
    values = np.arange(48, dtype=np.float32).reshape(6, 8)[::2, ::-2] - 25
    compare(rows, columns, values[:, ::-1])

    ids = right.dof_indices
    compare(ids, ids, np.arange(ids.size**2).reshape(ids.size, ids.size))
    compare(ids[[1, 1]], ids[[2, 2, 2]], np.array([[1e16, 1, -1e16], [1, 2, 3.]]))
    compare(np.empty(0, dtype=np.int64), ids, np.empty((0, ids.size)))

    samples = np.linspace(-1, 1, space.n_dofs)
    np.testing.assert_allclose(block.vmult(samples), expected @ samples, rtol=1e-14)


def test_invalid_blocks_leave_existing_entries_unchanged():
    space = new_space()
    pattern = d.DoFTools.make_sparsity_pattern(space.dof_handler)
    matrix = d.SparseMatrix(pattern)
    n = space.n_dofs
    row, column = next((i, j) for i in range(n) for j in range(n)
                       if not pattern.exists(i, j))
    matrix.add(column, column, 7.)
    before = dense(matrix)

    invalid = (
        (ValueError, [column, row], [column], [[4.], [0.]]),
        (IndexError, [column, -1], [column], [[4.], [5.]]),
        (IndexError, [column], [column, n], [[4., 5.]]),
        (IndexError, [column], np.array([column, 2**64 - 1], dtype=np.uint64), [[4., 5.]]),
        (ValueError, [column, column], [column], [[4.], [np.nan]]),
        (ValueError, [column], [column], [[4., 5.]]),
        (TypeError, [float(column)], [column], [[4.]]),
        (TypeError, [column], [True], [[4.]]),
        (TypeError, [column], [column], [[4. + 2j]]),
        (OverflowError, [column, column], [column], [[1e308], [1e308]]),
    )
    for error, rows, columns, values in invalid:
        with pytest.raises(error):
            matrix.add(np.asarray(rows), np.asarray(columns), np.asarray(values))
        np.testing.assert_array_equal(dense(matrix), before)
    with pytest.raises(ValueError, match="sparsity pattern"):
        matrix.add(row, column, 0.)
    with pytest.raises(IndexError, match="out of range"):
        matrix.add(-1, column, 4.)
    with pytest.raises(ValueError, match="finite"):
        matrix.add(column, column, np.inf)
    np.testing.assert_array_equal(dense(matrix), before)


def test_matrix_keeps_original_structure_after_pattern_replacement():
    space = new_space(1)
    pattern = d.DoFTools.make_sparsity_pattern(space.dof_handler)
    matrix = d.SparseMatrix(pattern)
    row, column = next((i, j) for i in range(space.n_dofs) for j in range(space.n_dofs)
                       if i != j and pattern.exists(i, j))
    pattern.copy_from(d.DynamicSparsityPattern(*pattern.shape))
    assert not pattern.exists(row, column)
    del pattern, space
    matrix.add(row, column, 3.)
    assert matrix.el(row, column) == 3.


def test_matrix_type_and_provenance_in_public_solve(tmp_path):
    space = new_space(1)
    dh = space.dof_handler
    v, p = ufl.TestFunction(space), ufl.TrialFunction(space)
    assembled = d.assemble(p * v * ufl.dx, cache_dir=tmp_path)
    assert type(assembled) is d.SparseMatrix
    builder = d.SystemAssembler(space)
    cell = next(iter(space.active_cells()))
    builder.add(cell, np.eye(cell.dof_indices.size), np.ones(cell.dof_indices.size))
    assert type(builder.finalize().matrix) is d.SparseMatrix

    dynamic = d.DynamicSparsityPattern(dh.n_dofs(), dh.n_dofs())
    d.DoFTools.make_sparsity_pattern(dh, dynamic)
    pattern = d.SparsityPattern()
    pattern.copy_from(dynamic)
    matrix = d.SparseMatrix(pattern)
    for index in range(dh.n_dofs()):
        matrix.add(index, index, 2.)
    rhs = np.arange(1., dh.n_dofs() + 1.)
    constraints = prepare_constraints(space)
    system = d.AssembledSystem(matrix, rhs, constraints)
    target = d.Function(space)
    assert d.solve(system, target, backend="cg", preconditioner="identity").converged
    np.testing.assert_allclose(target.snapshot()[1], rhs / 2)

    foreign = d.Function(new_space(1))
    with pytest.raises(ValueError, match="same DoF handler"):
        d.solve(system, foreign)
    different_constraints = prepare_constraints(foreign.function_space)
    with pytest.raises(ValueError, match="same DoF handler"):
        d.solve(d.AssembledSystem(matrix, rhs, different_constraints), target)

    d.DoFRenumbering.Cuthill_McKee(dh)
    current = d.Function(d.FunctionSpace(space.triangulation, dh.finite_element, dh))
    with pytest.raises(ValueError, match="matrix.*stale"):
        d.solve(system, current)
    assert pattern.shape == (dh.n_dofs(), dh.n_dofs())
