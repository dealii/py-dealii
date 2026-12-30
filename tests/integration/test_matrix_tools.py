"""Verify symmetric elimination and transactional Function publication."""

import numpy as np
import pytest
import ufl

import dealii as d

pytest.importorskip("dealii._native")


def new_space(*, adaptive=False):
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(
        tria, [2, 2], (0., 0.), (1., 1.), colorize=True
    )
    if adaptive:
        next(iter(tria.active_cells())).set_refine_flag()
        tria.execute_coarsening_and_refinement()
    return d.FunctionSpace(tria, "Q", 1)


def dense(matrix):
    return np.array([[matrix.el(i, j) for j in range(matrix.shape[1])]
                     for i in range(matrix.shape[0])])


def raw_system(space):
    matrix = d.SparseMatrix(d.DoFTools.make_sparsity_pattern(space.dof_handler))
    solution = d.Function(space)
    solution.assign(-1. - np.arange(space.n_dofs))
    rhs = np.arange(2., space.n_dofs + 2.)
    return matrix, solution, rhs


def check_unchanged(matrix, solution, rhs, state):
    before_matrix, (revision, before_solution), before_rhs = state
    np.testing.assert_array_equal(dense(matrix), before_matrix)
    after_revision, after_solution = solution.snapshot()
    assert after_revision == revision
    np.testing.assert_array_equal(after_solution, before_solution)
    np.testing.assert_array_equal(rhs, before_rhs)


def test_symmetric_elimination_matches_free_equations_from_system_assembler(tmp_path):
    space = new_space()
    u = d.Function(space)
    u.assign(np.linspace(-4., 1., space.n_dofs))
    v, p = ufl.TestFunction(space), ufl.TrialFunction(space)
    x = ufl.SpatialCoordinate(space.triangulation)
    a = (ufl.inner(ufl.grad(p), ufl.grad(v)) + p * v) * ufl.dx
    L = (1 + x[0] + x[1]) * v * ufl.dx
    g = 1.5 + x[1]
    options = dict(quadrature=d.QGauss(2), cache_dir=tmp_path)
    matrix, rhs = d.assemble(a, **options), d.assemble(L, **options)
    before_snapshot = matrix.to_csr()
    before = before_snapshot.toarray()
    original_rhs = rhs.copy()
    revision, initial_solution = u.snapshot()
    functional = u * ufl.dx

    dh = space.dof_handler
    values = d.VectorTools.interpolate_boundary_values(dh, 0, g)
    indices = sorted(values)
    prescribed = np.array([values[i] for i in indices])
    free = sorted(set(range(space.n_dofs)) - set(indices))
    assert len(indices) == 3 and np.ptp(prescribed) > 0

    assert d.Dimensions(2).MatrixTools.apply_boundary_values(values, matrix, u, rhs) is None
    current_revision, solution = u.snapshot()
    assert current_revision == revision + 1
    assert functional.coefficients()[0] is u
    np.testing.assert_array_equal(solution[indices], prescribed)
    np.testing.assert_array_equal(solution[free], initial_solution[free])

    eliminated_snapshot = matrix.to_csr()
    eliminated = eliminated_snapshot.toarray()
    np.testing.assert_array_equal(before_snapshot.toarray(), before)
    np.testing.assert_array_equal(eliminated, dense(matrix))
    np.testing.assert_array_equal(eliminated_snapshot.indices, before_snapshot.indices)
    np.testing.assert_array_equal(eliminated_snapshot.indptr, before_snapshot.indptr)
    np.testing.assert_allclose(eliminated, eliminated.T, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(eliminated[np.ix_(free, indices)], 0.)
    np.testing.assert_array_equal(eliminated[np.ix_(indices, free)], 0.)
    np.testing.assert_array_equal(eliminated[np.ix_(free, free)], before[np.ix_(free, free)])
    np.testing.assert_array_equal(eliminated[np.ix_(indices, indices)], np.diag(before.diagonal()[indices]))
    np.testing.assert_allclose(rhs[indices], before.diagonal()[indices] * prescribed,
                               rtol=0, atol=1e-14)
    np.testing.assert_allclose(rhs[free], original_rhs[free] - before[np.ix_(free, indices)] @ prescribed,
                               rtol=0, atol=1e-14)

    local = d.LocalAssembler(a, L, **options)
    builder = d.SystemAssembler(space, [d.DirichletBC(space, g, 0)])
    for cell in space.active_cells():
        builder.add(cell, *local.assemble(cell))
    system = builder.finalize()
    np.testing.assert_allclose(system.matrix.to_csr().toarray()[np.ix_(free, free)],
                               eliminated[np.ix_(free, free)], rtol=0, atol=1e-14)
    np.testing.assert_allclose(system.rhs[free], rhs[free], rtol=0, atol=1e-14)

    state = eliminated, u.snapshot(), rhs.copy()
    with pytest.raises(ValueError, match="already been applied"):
        d.MatrixTools.apply_boundary_values(values, matrix, u, rhs)
    check_unchanged(matrix, u, rhs, state)


@pytest.mark.parametrize("first_nonzero_diagonal", [0., 3.])
def test_native_zero_diagonal_convention(first_nonzero_diagonal):
    space = new_space()
    matrix, solution, rhs = raw_system(space)
    values = d.VectorTools.interpolate_boundary_values(space.dof_handler, 0, 2.)
    free = next(i for i in range(space.n_dofs) if i not in values)
    matrix.add(free, free, first_nonzero_diagonal)
    previous_rhs = rhs.copy()
    d.MatrixTools.apply_boundary_values(values, matrix, solution, rhs)
    expected_diagonal = first_nonzero_diagonal or 1.
    for index in values:
        assert matrix.el(index, index) == expected_diagonal
        assert rhs[index] == 2. * expected_diagonal
    assert rhs[free] == previous_rhs[free]


def test_preflight_leaves_matrix_rhs_and_solution_unchanged():
    space = new_space()
    matrix, solution, rhs = raw_system(space)
    values = d.VectorTools.interpolate_boundary_values(space.dof_handler, 0, 2.)
    foreign = new_space()
    foreign_values = d.VectorTools.interpolate_boundary_values(foreign.dof_handler, 0, 2.)
    foreign_matrix, foreign_solution, _ = raw_system(foreign)
    readonly = rhs.copy()
    readonly.setflags(write=False)
    strided = np.repeat(rhs, 2)[::2]
    state = dense(matrix), solution.snapshot(), rhs.copy()

    for invalid_rhs, error, message in (
        (readonly, ValueError, "writable"),
        (strided, ValueError, "C-contiguous"),
        (rhs.astype(np.float32), TypeError, "float64"),
        (rhs[:-1], ValueError, "shape"),
    ):
        with pytest.raises(error, match=message):
            d.MatrixTools.apply_boundary_values(values, matrix, solution, invalid_rhs)
    with pytest.raises(ValueError, match="different DoF handler"):
        d.MatrixTools.apply_boundary_values(foreign_values, matrix, solution, rhs)
    with pytest.raises(ValueError, match="same DoF handler"):
        d.MatrixTools.apply_boundary_values(values, foreign_matrix, solution, rhs)
    with pytest.raises(ValueError, match="different DoF handler"):
        d.MatrixTools.apply_boundary_values(values, matrix, foreign_solution, rhs)

    with solution.edit():
        with pytest.raises(RuntimeError, match="already being edited"):
            d.MatrixTools.apply_boundary_values(values, matrix, solution, rhs)
    np.testing.assert_array_equal(dense(matrix), state[0])
    np.testing.assert_array_equal(rhs, state[2])
    np.testing.assert_array_equal(solution.snapshot()[1], state[1][1])
    assert solution.snapshot()[0] == state[1][0] + 1


def test_constrained_matrix_and_hanging_layout_are_rejected():
    for adaptive in (False, True):
        space = new_space(adaptive=adaptive)
        matrix, solution, rhs = raw_system(space)
        if adaptive:
            message = "hanging constraints"
        else:
            matrix = d.SystemAssembler(space).finalize().matrix
            message = "constrained path"
        values = d.VectorTools.interpolate_boundary_values(space.dof_handler, 0, 2.)
        state = dense(matrix), solution.snapshot(), rhs.copy()
        with pytest.raises(ValueError, match=message):
            d.MatrixTools.apply_boundary_values(values, matrix, solution, rhs)
        check_unchanged(matrix, solution, rhs, state)


def test_elimination_overflow_does_not_commit():
    space = new_space()
    matrix, solution, rhs = raw_system(space)
    values = d.VectorTools.interpolate_boundary_values(space.dof_handler, 0, 2.)
    matrix.add(min(values), min(values), 1e308)
    state = dense(matrix), solution.snapshot(), rhs.copy()
    with pytest.raises(OverflowError, match="non-finite right-hand side"):
        d.MatrixTools.apply_boundary_values(values, matrix, solution, rhs)
    check_unchanged(matrix, solution, rhs, state)

    smaller = d.VectorTools.interpolate_boundary_values(space.dof_handler, 0, .5)
    d.MatrixTools.apply_boundary_values(smaller, matrix, solution, rhs)
    assert solution.snapshot()[0] == state[1][0] + 1


def test_renumbering_invalidates_matrix_and_boundary_values():
    space = new_space()
    dh = space.dof_handler
    matrix, _, rhs = raw_system(space)
    values = d.VectorTools.interpolate_boundary_values(dh, 0, 2.)
    d.DoFRenumbering.Cuthill_McKee(dh)
    current = d.Function(d.FunctionSpace(space.triangulation, dh.finite_element, dh))
    current_matrix = d.SparseMatrix(d.DoFTools.make_sparsity_pattern(dh))
    current_values = d.VectorTools.interpolate_boundary_values(dh, 0, 2.)
    state = dense(current_matrix), current.snapshot(), rhs.copy()
    with pytest.raises(ValueError, match="DoF layout changed"):
        d.MatrixTools.apply_boundary_values(values, current_matrix, current, rhs)
    with pytest.raises(ValueError, match="matrix.*stale"):
        d.MatrixTools.apply_boundary_values(current_values, matrix, current, rhs)
    check_unchanged(current_matrix, current, rhs, state)
