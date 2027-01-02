"""Exercise native iterative stopping policies and detached history."""

import numpy as np
import pytest

import dealii as d


def problem(entries=None):
    if entries is None:
        entries = np.diag([1., 2., 4., 8.])
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)
    space = d.FunctionSpace(mesh, "Q", 1)
    matrix = d.SparseMatrix(d.DoFTools.make_sparsity_pattern(space.dof_handler))
    for (i, j), value in np.ndenumerate(entries):
        matrix.add(i, j, value)
    return entries, matrix, d.Function(space), np.ones(space.n_dofs)


def test_iteration_cap_keyword_and_configured_control_parity():
    entries, matrix, target, rhs = problem()
    control = d.IterationNumberControl(1, 1.e-14, record_residual_history=True)
    solver = d.SolverCG(control)
    configured = solver.solve(matrix, target, rhs, preconditioner="identity")
    expected = rhs * (rhs @ rhs) / (rhs @ entries @ rhs)
    np.testing.assert_allclose(target.snapshot()[1], expected, atol=1e-14)
    expected_history = (np.linalg.norm(rhs), np.linalg.norm(rhs - entries @ expected))
    np.testing.assert_allclose(configured.residual_history, expected_history, atol=1e-14)
    assert configured.converged and configured.iterations == 1
    assert configured.termination_reason == "accepted_iteration_limit"
    assert configured.algebraic_residual_norm > 1.e-14

    compact = d.solve(matrix, target, rhs, solver="cg", preconditioner="identity",
                      max_iterations=1, atol=1.e-14, rtol=0., accept_max_iterations=True,
                      record_residual_history=True)
    assert compact.residual_history == configured.residual_history
    assert compact.termination_reason == configured.termination_reason

    for alias in ("solver", "linear_solver"):
        report = d.solve(matrix, target, rhs, preconditioner="identity", **{alias: solver})
        assert report.residual_history == configured.residual_history
        assert report.termination_reason == configured.termination_reason
    with pytest.raises(TypeError, match="configured solver"):
        d.solve(matrix, target, rhs, solver=solver, record_residual_history=False)

    before = target.snapshot()
    with pytest.raises(d.LinearSolveError) as failure:
        d.solve(matrix, target, rhs, solver="cg", preconditioner="identity",
                control=d.SolverControl(1, 1.e-14, record_residual_history=True))
    assert failure.value.report.termination_reason == "iteration_limit"
    assert failure.value.report.residual_history == configured.residual_history
    assert target.snapshot()[0] == before[0]
    np.testing.assert_array_equal(target.snapshot()[1], before[1])


@pytest.mark.parametrize(("name", "solver_class"), [
    ("cg", d.SolverCG), ("gmres", d.SolverGMRES),
])
def test_reduction_is_relative_to_initial_residual_and_history_restarts(name, solver_class):
    entries, matrix, target, rhs = problem()
    configured = solver_class(d.ReductionControl(12, 1.e-14, .3, record_residual_history=True))

    def solve(load):
        if name == "cg":
            return configured.solve(matrix, target, load, preconditioner="identity")
        return configured.solve(matrix, target, load)

    report = solve(rhs)
    expected_tolerance = .3 * np.linalg.norm(rhs)
    assert report.converged and report.termination_reason == "solved"
    assert 0 < report.iterations < 4
    assert report.algebraic_residual_norm == pytest.approx(np.linalg.norm(rhs - entries @ target.snapshot()[1]))
    assert report.algebraic_residual_norm <= expected_tolerance
    assert report.residual_tolerance == pytest.approx(expected_tolerance)
    assert report.residual_history[0] == pytest.approx(np.linalg.norm(rhs))
    history = report.residual_history

    zero = solve(np.zeros_like(rhs))
    assert zero.iterations == 0 and zero.termination_reason == "solved"
    assert zero.residual_history == (0.,)
    assert report.residual_history == history


def test_cap_converges_early_and_disabled_history_is_empty():
    _, matrix, target, rhs = problem(np.eye(4))
    report = d.solve(matrix, target, rhs, solver="cg", preconditioner="identity",
                     control=d.IterationNumberControl(6, 1.e-14, record_residual_history=False))
    assert report.converged and report.termination_reason == "solved"
    assert report.iterations == 1 and report.residual_history == ()
    assert report.monitored_residual_norm == 0.


def test_control_rejects_conflicts_and_does_not_accept_breakdown():
    _, matrix, target, rhs = problem()
    with pytest.raises(TypeError, match="cannot be combined"):
        d.solve(matrix, target, rhs, solver="cg", control=d.SolverControl(3, 1.e-8),
                max_iterations=3)
    with pytest.raises(TypeError, match="explicit max_iterations"):
        d.solve(matrix, target, rhs, solver="cg", accept_max_iterations=True)
    with pytest.raises(TypeError, match="mutually exclusive"):
        d.solve(matrix, target, rhs, solver="cg", reduction=.1,
                accept_max_iterations=True, max_iterations=1)
    with pytest.raises(ValueError, match="reduction"):
        d.ReductionControl(3, 1.e-8, 1.)
    with pytest.raises(TypeError, match="must be a bool"):
        d.SolverControl(3, 1.e-8, record_residual_history=1)

    _, indefinite, other, rhs = problem(np.diag([-1., 2., 3., 4.]))
    with pytest.raises(d.LinearSolveError) as failure:
        d.solve(indefinite, other, rhs, solver="cg", preconditioner="identity",
                accept_max_iterations=True, max_iterations=1)
    assert failure.value.report.termination_reason == "incompatible_matrix"


def test_iteration_cap_does_not_accept_nonfinite_residual():
    _, matrix, target, rhs = problem()
    with pytest.raises(d.LinearSolveError) as failure:
        d.solve(matrix, target, rhs * np.finfo(np.float64).max, solver="gmres",
                accept_max_iterations=True, max_iterations=1, record_residual_history=True)
    assert failure.value.report.termination_reason == "non_finite_result"
    assert failure.value.report.residual_history == ()
    np.testing.assert_array_equal(target.snapshot()[1], np.zeros_like(rhs))
