"""Compare managed and explicit geometric multigrid assembly."""

import numpy as np
import pytest

import dealii as d

pytest.importorskip("dealii._native")


def _space(adaptive):
    mesh = d.Triangulation()
    d.GridGenerator.hyper_ball(mesh)
    mesh.refine_global(1 if adaptive else 2)
    if adaptive:
        next(iter(mesh.active_cells())).set_refine_flag()
        mesh.execute_coarsening_and_refinement()
    return d.FunctionSpace(mesh, "Q", 1)


def _local_matrix(fe, cell):
    fe.reinit(cell)
    values, gradients, weights = fe.shape_values, fe.shape_gradients, fe.JxW
    transport = 1.7 * gradients[:, :, 0] - 0.3 * gradients[:, :, 1]
    result = np.einsum("q,qid,qjd->ij", weights, gradients, gradients)
    return result + np.einsum("q,qi,qj->ij", weights, values, transport + 0.2 * values)


def _explicit_matrix(dh, level, constraints=None):
    size = dh.n_dofs(level)
    dynamic = d.DynamicSparsityPattern(size, size)
    if constraints is None:
        d.MGTools.make_sparsity_pattern(dh, dynamic, level)
    else:
        d.MGTools.make_interface_sparsity_pattern(dh, constraints, dynamic, level)
    pattern = d.SparsityPattern()
    pattern.copy_from(dynamic)
    return d.SparseMatrix(pattern, backend="dealii")


def _dense(matrix):
    rows, cols = matrix.shape
    return np.array([[matrix.el(i, j) for j in range(cols)] for i in range(rows)])


@pytest.mark.parametrize("adaptive", [False, True])
def test_multigrid_level_and_interface_assembly(adaptive):
    space = _space(adaptive)
    dh = space.dof_handler
    dh.distribute_mg_dofs()
    mg = d.MGConstrainedDoFs()
    mg.initialize(dh)
    mg.make_zero_boundary_constraints(dh, [0])
    automatic = d.Dimensions(2).MGMatrixBuilder(space, bcs=[d.DirichletBC(space, 0., "on_boundary")])
    supplied = d.MGMatrixBuilder(space, constraints=mg)
    fe = d.FEValues(space, d.QGauss(2))
    manually_assembled = []
    saw_inactive, saw_directed_interface = False, False
    for level in space.levels():
        matrix = _explicit_matrix(dh, level.level)
        interface = _explicit_matrix(dh, level.level, mg)
        constraint = mg.level_constraints(level.level)
        for cell in level.cells():
            saw_inactive |= cell.has_children
            local = _local_matrix(fe, cell)
            automatic.add(cell, local)
            supplied.add(cell, local)
            constraint.distribute_local_to_global(local, cell, matrix)
            for i, row in enumerate(cell.dof_indices):
                for j, column in enumerate(cell.dof_indices):
                    if mg.is_interface_matrix_entry(level.level, row, column):
                        interface.add(int(row), int(column), local[i, j])
        manually_assembled.append((matrix, interface))

    # Modifying the caller-owned boundary selector after assembly cannot
    # change the hierarchy's snapshots or its assembled matrices.
    mg.clear()
    lhs, rhs = automatic.finalize(), supplied.finalize()
    assert lhs.levels == rhs.levels == range(space.triangulation.n_levels())
    assert len(lhs.matrices) == len(lhs.patterns) == len(lhs.interface_patterns) == len(lhs.levels)
    for level in lhs.levels:
        assert set(lhs.constraints.get_boundary_indices(level)) == set(
            rhs.constraints.get_boundary_indices(level)
        )
        expected_matrices = manually_assembled[level]
        for kind, expected in enumerate(expected_matrices):
            actual = (lhs.matrices, lhs.interface_matrices)[kind][level]
            explicit = (rhs.matrices, rhs.interface_matrices)[kind][level]
            assert isinstance(actual, d.SparseMatrix)
            values = _dense(expected)
            np.testing.assert_allclose(_dense(actual), values, atol=2e-13, rtol=0.)
            np.testing.assert_allclose(_dense(explicit), values, atol=2e-13, rtol=0.)
            vector = np.linspace(-0.2, 0.7, values.shape[0])
            np.testing.assert_allclose(actual @ vector, values @ vector, atol=3e-13, rtol=0.)
            if kind == 1 and np.any(values):
                saw_directed_interface = True
                assert np.max(np.abs(values - values.T)) > 1e-4
    assert saw_inactive and saw_directed_interface == adaptive
    with pytest.raises(IndexError, match="out of range"):
        lhs.matrices[-1]
    with pytest.raises(TypeError, match="integer"):
        lhs.matrices[True]
    with pytest.raises(ValueError, match="finalized"):
        automatic.finalize()


def test_multigrid_builder_guards_and_invalidation():
    space = _space(True)
    with pytest.raises(ValueError, match="distribute_mg_dofs"):
        d.MGMatrixBuilder(space)
    dh = space.dof_handler
    dh.distribute_mg_dofs()
    other = d.FunctionSpace(space.triangulation, "Q", 1)
    other.dof_handler.distribute_mg_dofs()
    wrong = d.MGConstrainedDoFs()
    wrong.initialize(other.dof_handler)
    with pytest.raises(ValueError, match="another DoF handler"):
        d.MGMatrixBuilder(space, constraints=wrong)
    with pytest.raises(ValueError, match="DoF handler"):
        d.MGMatrixBuilder(space, bcs=[d.DirichletBC(other, 0., 0)])
    with pytest.raises(ValueError, match="homogeneous scalar"):
        d.MGMatrixBuilder(space, bcs=[d.DirichletBC(space, 1., 0)])
    with pytest.raises(ValueError, match="Choose bcs"):
        d.MGMatrixBuilder(space, constraints=wrong, bcs=[d.DirichletBC(space, 0., 0)])

    builder = d.MGMatrixBuilder(space)
    cell = next(iter(dh.cells(0)))
    unrelated_cell = next(iter(other.dof_handler.cells(0)))
    block = np.eye(4)
    with pytest.raises(TypeError, match="DoFLevelCell"):
        builder.add(next(iter(space.active_cells())), block)
    with pytest.raises(ValueError, match="different multigrid level"):
        builder.add(unrelated_cell, block)
    with pytest.raises(ValueError, match="shape"):
        builder.add(cell, np.eye(3))
    with pytest.raises(ValueError, match="finite"):
        builder.add(cell, np.full((4, 4), np.inf))
    with pytest.raises(TypeError, match="real numbers"):
        builder.add(cell, block.astype(complex))

    result = builder.finalize()
    assert not np.any(_dense(result.matrices[0]))
    with pytest.raises(ValueError, match="finalized"):
        builder.add(cell, block)
    matrix = result.matrices[0]
    another_builder = d.MGMatrixBuilder(space)
    space.triangulation.refine_global(1)
    for operation in (lambda: result.matrices[0], lambda: matrix.shape,
                      lambda: another_builder.finalize()):
        with pytest.raises(ValueError, match="stale|mesh changed"):
            operation()


def test_interface_overflow_does_not_commit_level_contribution():
    space = _space(True)
    dh = space.dof_handler
    dh.distribute_mg_dofs()
    mg = d.MGConstrainedDoFs()
    mg.initialize(dh)
    mg.make_zero_boundary_constraints(dh, [0])
    level = space.triangulation.n_levels() - 1
    cell, i, j = next(
        (cell, i, j)
        for cell in dh.cells(level)
        for i, row in enumerate(cell.dof_indices)
        for j, column in enumerate(cell.dof_indices)
        if mg.is_interface_matrix_entry(level, row, column)
    )
    block = np.zeros((4, 4))
    block[i, j] = 1e308
    block[j, j] = 1.
    builder = d.MGMatrixBuilder(space, constraints=mg)
    builder.add(cell, block)
    with pytest.raises(OverflowError, match="non-finite matrix entry"):
        builder.add(cell, block)
    result = builder.finalize()
    row, column = (int(cell.dof_indices[k]) for k in (i, j))
    assert result.matrices[level].el(column, column) == 1.
    assert result.interface_matrices[level].el(row, column) == 1e308
