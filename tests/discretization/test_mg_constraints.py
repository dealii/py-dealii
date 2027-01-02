"""Exercise public level-numbered constraints and patterns."""

import numpy as np
import pytest

import dealii as d

pytest.importorskip("dealii._native")


@pytest.fixture
def disk():
    mesh = d.Triangulation()
    d.GridGenerator.hyper_ball(mesh)
    mesh.refine_global(1)
    next(iter(mesh.active_cells())).set_refine_flag()
    mesh.execute_coarsening_and_refinement()
    return mesh, d.FunctionSpace(mesh, "Q", 1)


def test_level_constraints_and_sparse_pattern(disk):
    mesh, space = disk
    dh = space.dof_handler
    mg = d.Dimensions(2).MGConstrainedDoFs()
    with pytest.raises(ValueError, match="distribute_mg_dofs"):
        mg.initialize(dh)
    dh.distribute_mg_dofs()
    mg.initialize(dh)
    level = mesh.n_levels() - 1
    assert not mg.get_boundary_indices(level)
    mg.make_zero_boundary_constraints(dh, {0})
    edge = mg.get_refinement_edge_indices(level)
    boundary = mg.get_boundary_indices(level)
    edge.validate_for(dh, level=level)
    with pytest.raises(ValueError, match="index space"):
        boundary.validate_for(dh)
    assert set(edge) & set(boundary)
    closed = mg.level_constraints(level)
    expected = set(edge) | set(boundary)
    assert {i for i in range(edge.size) if closed.is_constrained(i)} == expected
    np.testing.assert_array_equal(
        closed.distribute([1.] * edge.size),
        [0. if i in expected else 1. for i in range(edge.size)],
    )
    with pytest.raises(ValueError, match="active DoF numbering"):
        closed.distribute(d.Function(space))
    ordinary = d.DynamicSparsityPattern(edge.size, edge.size)
    interface = d.DynamicSparsityPattern(edge.size, edge.size)
    d.Dimensions(2).MGTools.make_sparsity_pattern(dh, ordinary, level)
    d.MGTools.make_interface_sparsity_pattern(dh, mg, interface, level)
    assert ordinary.n_nonzero_elements() > interface.n_nonzero_elements() > 0
    compressed = d.SparsityPattern()
    compressed.copy_from(ordinary)
    matrix = d.SparseMatrix(compressed, backend="dealii")
    assert matrix.backend == "dealii"
    assert matrix.shape == (edge.size, edge.size)
    dh.distribute_mg_dofs()
    for operation in (lambda: mg.get_boundary_indices(level),
                      lambda: edge.validate_for(dh, level=level),
                      lambda: closed.is_constrained(0), lambda: matrix.shape):
        with pytest.raises(ValueError, match="stale"):
            operation()
    assert set(edge) <= expected
    mg.initialize(dh)
    assert not mg.get_boundary_indices(level)
    mg.clear()
    with pytest.raises(ValueError, match="initialize"):
        mg.level_constraints(level)


def test_invalid_level_layouts_leave_pattern_unchanged(disk):
    mesh, space = disk
    dh = space.dof_handler
    dh.distribute_mg_dofs()
    other = d.FunctionSpace(mesh, "Q", 1).dof_handler
    other.distribute_mg_dofs()
    mg = d.MGConstrainedDoFs()
    mg.initialize(dh)
    mg.make_zero_boundary_constraints(dh, [0, 0])
    level = mesh.n_levels() - 1
    size = dh.n_dofs(level)
    with pytest.raises(ValueError, match="another DoF handler"):
        mg.make_zero_boundary_constraints(other, {0})
    with pytest.raises(ValueError, match="boundary ID"):
        mg.make_zero_boundary_constraints(dh, {-1})
    with pytest.raises(TypeError, match="integers"):
        mg.make_zero_boundary_constraints(dh, {True})
    with pytest.raises(IndexError, match="out of range"):
        mg.get_boundary_indices(2**64)
    with pytest.raises(IndexError, match="out of range"):
        mg.is_interface_matrix_entry(level, -1, size)
    with pytest.raises(TypeError, match="integer"):
        mg.is_interface_matrix_entry(level, True, 0)
    pattern = d.DynamicSparsityPattern(size, size)
    d.MGTools.make_sparsity_pattern(dh, pattern, level)
    count = pattern.n_nonzero_elements()
    with pytest.raises(ValueError, match="different index space"):
        d.MGTools.make_sparsity_pattern(other, pattern, level)
    assert pattern.n_nonzero_elements() == count
    with pytest.raises(ValueError, match="shape"):
        d.MGTools.make_sparsity_pattern(dh, d.DynamicSparsityPattern(1, 1), level)
    with pytest.raises(ValueError, match="another DoF handler"):
        d.MGTools.make_interface_sparsity_pattern(
            other, mg, d.DynamicSparsityPattern(size, size), level
        )
    mesh.refine_global(1)
    with pytest.raises(ValueError, match="mesh changed"):
        mg.get_boundary_indices(level)
