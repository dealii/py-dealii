"""Verify zero-start raw solves and the MatrixTools handoff."""

import numpy as np
import pytest

import dealii as d

pytest.importorskip("dealii._native")


def new_space(repetitions=(1, 1)):
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(
        tria, repetitions, (0., 0.), (1., 1.), colorize=True
    )
    return d.FunctionSpace(tria, "Q", 1)


def matrix_entries(matrix):
    rows, columns = matrix.shape
    return np.array([[matrix.el(i, j) for j in range(columns)] for i in range(rows)])


def spd_problem():
    space = new_space()
    matrix = d.SparseMatrix(d.DoFTools.make_sparsity_pattern(space.dof_handler))
    entries = np.array([[4., -1., 0., 0.],
                        [-1., 3., -1., 0.],
                        [0., -1., 3., -1.],
                        [0., 0., -1., 2.]])
    indices = np.arange(space.n_dofs)
    matrix.add(indices, indices, entries)
    return matrix, entries, space


@pytest.mark.parametrize("backend,controls", [
    ("cg", {"preconditioner": "identity", "rtol": 1e-12}),
    ("cg", {"preconditioner": "ssor", "rtol": 1e-12}),
    ("gmres", {}),
])
def test_solve_sparse_matrix_matches_dense_reference(backend, controls):
    matrix, entries, space = spd_problem()
    # Raw solve can read a strided, immutable NumPy view.
    rhs = np.arange(8, dtype=np.int16)[1::2]
    rhs.setflags(write=False)
    old_rhs = rhs.copy()
    exact = np.linalg.solve(entries, rhs)
    u = d.Function(space)
    u.assign(exact)
    revision, _ = u.snapshot()
    report = d.Dimensions(2).solve(matrix, u, rhs, backend=backend, **controls)
    after_revision, after = u.snapshot()
    assert report.converged and report.iterations > 0
    if backend == "cg":
        assert report.iterations <= space.n_dofs
    assert after_revision == revision + 1
    np.testing.assert_allclose(after, exact, rtol=0, atol=1e-12)
    assert report.algebraic_residual_norm == pytest.approx(
        np.linalg.norm(rhs - entries @ after), abs=1e-13
    )
    assert report.free_residual_norm == report.algebraic_residual_norm
    assert report.algebraic_residual_norm <= report.residual_tolerance
    if backend == "cg":
        assert report.initial_algebraic_residual_norm == pytest.approx(np.linalg.norm(rhs))
    np.testing.assert_array_equal(matrix_entries(matrix), entries)
    np.testing.assert_array_equal(rhs, old_rhs)


def test_zero_rhs_uses_a_zero_start():
    matrix, _, space = spd_problem()
    u = d.Function(space)
    u.assign(np.ones(space.n_dofs))
    rhs = np.zeros(space.n_dofs)
    report = d.solve(matrix, u, rhs, backend="cg", preconditioner="identity")
    assert report.converged and report.iterations == 0
    assert report.algebraic_residual_norm == report.free_residual_norm == 0.
    np.testing.assert_array_equal(u.snapshot()[1], rhs)


def test_matrix_tools_boundary_values_survive_failure_and_solution():
    space = new_space((2, 2))
    handler = space.dof_handler
    pattern = d.DoFTools.make_sparsity_pattern(handler)
    matrix = d.SparseMatrix(pattern)
    n = space.n_dofs
    for i in range(n):
        for j in range(n):
            if pattern.exists(i, j):
                matrix.add(i, j, i + 2. if i == j else -.125)
    u = d.Function(space)
    u.assign(np.linspace(0, -4, n))
    rhs = np.arange(1., n + 1.)
    values = d.VectorTools.interpolate_boundary_values(handler, 0, 1.5)
    d.MatrixTools.apply_boundary_values(values, matrix, u, rhs)
    before_rhs = rhs.copy()
    eliminated = matrix_entries(matrix)
    revision, prescribed_state = u.snapshot()

    with pytest.raises(d.LinearSolveError) as failed:
        d.solve(matrix, u, rhs, backend="cg", preconditioner="identity",
                rtol=0., atol=0., max_iterations=1)
    report = failed.value.report
    assert not report.converged
    assert report.termination_reason == "iteration_limit" and report.iterations == 1
    alpha = (rhs @ rhs) / (rhs @ eliminated @ rhs)
    assert report.algebraic_residual_norm == pytest.approx(
        np.linalg.norm(rhs - eliminated @ (alpha * rhs)), abs=1e-13
    )
    assert u.snapshot()[0] == revision
    np.testing.assert_array_equal(u.snapshot()[1], prescribed_state)
    np.testing.assert_array_equal(matrix_entries(matrix), eliminated)
    np.testing.assert_array_equal(rhs, before_rhs)

    report = d.solve(matrix, u, rhs, backend="cg", preconditioner="identity", rtol=1e-13)
    assert report.converged
    assert u.snapshot()[0] == revision + 1
    solution = u.snapshot()[1]
    np.testing.assert_allclose(solution, np.linalg.solve(eliminated, before_rhs),
                               rtol=0, atol=1e-12)
    for i, value in values.items():
        assert solution[i] == pytest.approx(value, abs=1e-12)
    np.testing.assert_array_equal(matrix_entries(matrix), eliminated)
    np.testing.assert_array_equal(rhs, before_rhs)


def test_bad_arguments_and_active_edit_do_not_write(tmp_path):
    matrix, entries, space = spd_problem()
    n = space.n_dofs
    u = d.Function(space)
    u.assign(np.linspace(-4, 1, n))
    revision, before = u.snapshot()
    rhs = np.ones(n)
    options = dict(backend="cg", preconditioner="identity")
    for invalid, error, message in (
        (list(rhs), TypeError, "real NumPy"),
        (rhs.astype(complex), TypeError, "real NumPy"),
        (rhs.astype(bool), TypeError, "real NumPy"),
        (rhs.reshape(n, 1), ValueError, "shape"),
        (np.full(n, np.inf), ValueError, "finite"),
    ):
        with pytest.raises(error, match=message):
            d.solve(matrix, u, invalid, **options)
    with pytest.raises(TypeError, match="third positional argument"):
        d.solve(matrix, u, **options)
    for argument in ({"bcs": ()}, {"mapping": d.MappingQ1()}, {"quadrature": d.QGauss(2)},
                     {"cache_dir": tmp_path}, {"compiler": "clang++"}):
        with pytest.raises(TypeError, match="Assembly, boundary and Newton"):
            d.solve(matrix, u, rhs, **options, **argument)
    with pytest.raises(TypeError, match="initial_guess"):
        d.solve(matrix, u, rhs, initial_guess="current", **options)
    with pytest.raises(TypeError, match="max_backtracks"):
        d.solve(matrix, u, rhs, max_backtracks=1, **options)
    assert u.snapshot()[0] == revision
    np.testing.assert_array_equal(u.snapshot()[1], before)

    with u.edit():
        with pytest.raises(RuntimeError, match="being edited"):
            d.solve(matrix, u, rhs, **options)
    assert u.snapshot()[0] == revision + 1
    np.testing.assert_array_equal(u.snapshot()[1], before)
    np.testing.assert_array_equal(matrix_entries(matrix), entries)
    np.testing.assert_array_equal(rhs, 1.)


def test_raw_solve_rejects_foreign_and_stale_layouts():
    matrix, _, space = spd_problem()
    rhs = np.ones(space.n_dofs)
    foreign = d.Function(new_space())
    with pytest.raises(ValueError, match="same DoF handler"):
        d.solve(matrix, foreign, rhs, backend="cg")
    assert foreign.snapshot()[0] == 0

    dh = space.dof_handler
    d.DoFRenumbering.Cuthill_McKee(dh)
    current = d.Function(d.FunctionSpace(space.triangulation, dh.finite_element, dh))
    with pytest.raises(ValueError, match="matrix.*stale"):
        d.solve(matrix, current, rhs, backend="cg")
    assert current.snapshot()[0] == 0
