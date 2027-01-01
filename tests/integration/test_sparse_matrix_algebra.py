"""Verify eager native matrix algebra, field operands and mutation revisions."""

import numpy as np
import pytest
import ufl

import dealii as d


def _space():
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)
    return d.FunctionSpace(mesh, "Q", 1)


def _matrix(space, entries):
    matrix = d.SparseMatrix(d.DoFTools.make_sparsity_pattern(space.dof_handler))
    indices = np.arange(space.n_dofs)
    matrix.add(indices, indices, entries)
    return matrix


def _raw_matrix(shape):
    pattern = d.SparsityPattern()
    pattern.copy_from(d.DynamicSparsityPattern(*shape))
    return d.SparseMatrix(pattern)


def test_eager_results_own_values_and_accept_separate_equivalent_patterns():
    space = _space()
    a = np.arange(16., dtype=np.float64).reshape(4, 4)
    b = np.diag([8., 7., 6., 5.])
    left, right = _matrix(space, a), _matrix(space, b)
    x = np.arange(1., 5.)
    revisions = left.value_revision, right.value_revision
    result = left + 2. * right
    np.testing.assert_allclose(result @ x, (a + 2. * b) @ x, rtol=0., atol=1e-14)
    np.testing.assert_allclose((left - right) @ x, (a - b) @ x, rtol=0., atol=1e-14)
    np.testing.assert_allclose((left * 3.) @ x, 3. * a @ x, rtol=0., atol=1e-14)
    assert (left.value_revision, right.value_revision) == revisions

    left.add(0, 0, 6.)
    right.add(np.array([1]), np.array([1]), np.array([[3.]]))
    assert (left.value_revision, right.value_revision) == (revisions[0] + 1, revisions[1] + 1)
    np.testing.assert_allclose(result @ x, (a + 2. * b) @ x, rtol=0., atol=1e-14)
    result.add(1, 0, 5.)
    assert left.el(1, 0) == a[1, 0]
    np.testing.assert_allclose((_matrix(space, a) + _matrix(space, b)) @ x,
                               (a + b) @ x, rtol=0., atol=1e-14)

    target = left.copy()
    original_revision = target.value_revision
    target.copy_from(right)
    assert target.value_revision == original_revision + 1
    np.testing.assert_array_equal(target @ x, right @ x)
    target.add(2., target)
    assert target.value_revision == original_revision + 2
    np.testing.assert_allclose(target @ x, 3. * (right @ x), rtol=0., atol=1e-14)
    right.add(0, 0, 10.)
    assert target.el(0, 0) == 3. * b[0, 0]


def test_bad_sparse_combinations_leave_values_and_revision_unchanged():
    space = _space()
    matrix = _matrix(space, np.diag([2., 0., 0., 0.]))
    constraints = d.AffineConstraints(space.dof_handler)
    constraints.add_constraint(0, [])
    constraints.close()
    different = d.SparseMatrix(d.DoFTools.make_sparsity_pattern(
        space.dof_handler, constraints=constraints, keep_constrained_dofs=False,
    ))
    x = np.ones(4)
    before, revision = matrix @ x, matrix.value_revision
    for action in (lambda: matrix.copy_from(different), lambda: matrix + different,
                   lambda: matrix.add(1., different)):
        with pytest.raises(ValueError, match="sparsity patterns must match"):
            action()
    with pytest.raises(ValueError, match="shapes must match"):
        matrix.copy_from(_raw_matrix((5, 5)))
    with pytest.raises(ValueError, match="scale must be finite"):
        matrix.add(np.inf, matrix)
    with pytest.raises(ValueError, match="scale must be finite"):
        matrix * np.nan
    with pytest.raises(ValueError, match="outside the matrix sparsity pattern"):
        different.add(0, 1, 0.)
    np.testing.assert_array_equal(matrix @ x, before)
    assert matrix.value_revision == revision

    matrix.add(0, 0, 1.e308)
    revision = matrix.value_revision
    with pytest.raises(OverflowError, match="non-finite"):
        matrix.add(2., matrix)
    assert matrix.el(0, 0) == 1.e308
    assert matrix.value_revision == revision


def test_field_actions_and_scalar_finite_element_energy(tmp_path):
    space = _space()
    trial, test = ufl.TrialFunction(space), ufl.TestFunction(space)
    mass = d.assemble(trial * test * ufl.dx, cache_dir=tmp_path)
    stiffness = d.assemble(ufl.inner(ufl.grad(trial), ufl.grad(test)) * ufl.dx,
                           cache_dir=tmp_path)
    u, velocity = d.Function(space), d.Function(space)
    u.assign(np.array([1., -2., 3., 0.5]))
    velocity.assign(np.array([-1., 0.25, 2., 1.]))

    combined = mass + 0.125 * stiffness
    x = u.snapshot()[1]
    result = combined @ u
    np.testing.assert_allclose(result, combined @ x, rtol=0., atol=1e-14)
    np.testing.assert_allclose(stiffness @ np.ones(4), 0., rtol=0., atol=2e-14)
    exact = d.assemble(
        0.5 * (velocity * velocity + ufl.inner(ufl.grad(u), ufl.grad(u))) * ufl.dx,
        cache_dir=tmp_path,
    )
    energy = 0.5 * (mass.matrix_norm_square(velocity) + stiffness.matrix_norm_square(u))
    assert energy == pytest.approx(exact, rel=0., abs=2e-13)
    assert energy == pytest.approx(
        0.5 * (velocity.snapshot()[1] @ (mass @ velocity) + x @ (stiffness @ u)),
        rel=0., abs=2e-13,
    )
    np.testing.assert_allclose(combined.matrix_norm_square(x), x @ result, rtol=0., atol=2e-14)
    unaligned = np.ndarray(x.shape, dtype=np.float64, buffer=bytearray(x.nbytes + 1), offset=1)
    unaligned[:] = x
    assert combined.matrix_norm_square(unaligned) == combined.matrix_norm_square(x)
    u.assign(np.zeros_like(x))
    np.testing.assert_allclose(result, combined @ x, rtol=0., atol=1e-14)

    other = _space()
    with pytest.raises(ValueError, match="same DoF handler"):
        combined @ d.Function(other)
    with pytest.raises(ValueError, match="same DoF handler"):
        mass.copy_from(_matrix(other, np.eye(4)))
    for wrong in (x.astype(np.float32), x[::-1]):
        with pytest.raises(TypeError, match="contiguous float64"):
            combined.matrix_norm_square(wrong)
    with pytest.raises(ValueError, match="matching the column count"):
        combined.matrix_norm_square(np.zeros(7))
    with pytest.raises(ValueError, match="square sparse matrix"):
        _raw_matrix((2, 3)).matrix_norm_square(np.ones(3))
    with pytest.raises(ValueError, match="finite vector entries"):
        combined.matrix_norm_square(np.full(4, np.inf))
    d.DoFRenumbering.Cuthill_McKee(space.dof_handler)
    with pytest.raises(ValueError, match="stale"):
        combined.copy()
    with pytest.raises(ValueError, match="stale"):
        combined @ u


def test_revision_records_constraint_scatter_condensation_and_boundary_elimination():
    space = _space()
    u = d.Function(space)
    matrix = _matrix(space, np.eye(4))
    rhs = np.zeros(4)
    revision = matrix.value_revision
    values = d.VectorTools.interpolate_boundary_values(space.dof_handler, 0, 2.)
    d.MatrixTools.apply_boundary_values(values, matrix, u, rhs)
    assert matrix.value_revision == revision + 1
    copied = matrix.copy()
    copied_revision = copied.value_revision
    with pytest.raises(ValueError, match="already been applied"):
        d.MatrixTools.apply_boundary_values(values, copied, u, rhs)
    assert copied.value_revision == copied_revision

    constraints = d.AffineConstraints(space.dof_handler)
    constraints.add_constraint(0, [])
    constraints.close()
    matrix = _matrix(space, np.eye(4))
    revision = matrix.value_revision
    constraints.condense(matrix, rhs)
    assert matrix.value_revision == revision + 1
    with pytest.raises(ValueError, match="already been condensed"):
        matrix.add(0, 0, 1.)
    assert matrix.value_revision == revision + 1

    target = _matrix(space, np.zeros((4, 4)))
    revision = target.value_revision
    constraints.distribute_local_to_global(np.eye(4), np.ones(4), np.arange(4), target, rhs)
    assert target.value_revision == revision + 1


def test_eager_level_matrices_preserve_multigrid_provenance_and_generation():
    space = _space()
    handler = space.dof_handler
    handler.distribute_mg_dofs()
    pattern = d.DynamicSparsityPattern(space.n_dofs, space.n_dofs)
    d.MGTools.make_sparsity_pattern(handler, pattern, 0)
    compressed = d.SparsityPattern()
    compressed.copy_from(pattern)
    matrix = d.SparseMatrix(compressed)
    indices = np.arange(space.n_dofs)
    matrix.add(indices, indices, np.eye(space.n_dofs))

    active = _matrix(space, np.eye(space.n_dofs))
    copy = matrix.copy()
    combination = 2. * matrix + copy
    np.testing.assert_array_equal(combination @ np.ones(space.n_dofs), 3.)
    with pytest.raises(ValueError, match="multigrid matrix"):
        copy @ d.Function(space)
    with pytest.raises(ValueError, match="same multigrid level"):
        active.copy_from(copy)
    with pytest.raises(ValueError, match="same multigrid level"):
        combination.add(1., active)

    handler.distribute_mg_dofs()
    for level_matrix in (matrix, copy, combination):
        with pytest.raises(ValueError, match="stale multigrid level"):
            level_matrix.value_revision
    assert active.shape == (space.n_dofs, space.n_dofs)
