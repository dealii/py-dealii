"""Compose Newton with the serial algebraic solver protocol."""

import numpy as np
import pytest
import ufl

import dealii as d
from dealii.nonlinear import NewtonSolveError

pytest.importorskip("dealii._native")


@pytest.fixture
def problem():
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)
    mesh.refine_global(1)
    next(iter(mesh.active_cells())).set_refine_flag()
    mesh.execute_coarsening_and_refinement()
    space = d.FunctionSpace(mesh, "Q", 1)
    seed = np.full(space.n_dofs, 0.25)
    u = d.Function(space).assign(seed)
    v, p = ufl.TestFunction(space), ufl.TrialFunction(space)
    residual = (u**2 - 4.) * v * ufl.dx
    tangent = 2. * u * p * v * ufl.dx
    bcs = [d.DirichletBC(space, 2., "on_boundary")]
    return u, seed, residual, tangent, bcs


class DenseSolver:
    def __init__(self, visible, seed, *, fail_on=None):
        self.visible = visible
        self.seed = seed
        self.fail_on = fail_on
        self.diagonals = []

    def solve(self, matrix, candidate, rhs, preconditioner):
        np.testing.assert_array_equal(self.visible.snapshot()[1], self.seed)
        np.testing.assert_array_equal(candidate, 0.)
        assert isinstance(matrix, d.AlgebraicMatrix) and not rhs.flags.writeable
        diagonal = np.array([matrix.el(i, i) for i in range(matrix.shape[0])])
        np.testing.assert_allclose(preconditioner.vmult(rhs), rhs / diagonal, atol=1e-14, rtol=0.)
        self.diagonals.append(diagonal)
        if len(self.diagonals) == self.fail_on:
            candidate[:] = 99.
            return d.LinearSolverResult(False, 2, "inner method stopped")
        dense = np.column_stack([matrix @ axis for axis in np.eye(matrix.shape[0])])
        candidate[:] = np.linalg.solve(dense, rhs)
        return d.LinearSolverResult(True, 1)


def test_keyword_aliases_and_configured_native_solver(problem, tmp_path):
    u, seed, residual, tangent, bcs = problem
    options = dict(bcs=bcs, cache_dir=tmp_path, preconditioner="jacobi", sufficient_decrease=0.8,
                   atol=1e-12, rtol=1e-10, linear_options={"atol": 1e-14, "rtol": 1e-12})
    named = d.solve(residual == 0, u, J=tangent, solver="gmres", **options)
    u.assign(seed)
    alias = d.solve(residual == 0, u, J=tangent, linear_solver="gmres",
                    nonlinear_solver="newton", **options)
    assert named == alias
    assert named.converged and named.rejected_trials > 0
    assert len(named.linear_reports) == named.linear_solves == named.iterations
    assert all(report.converged for report in named.linear_reports)
    np.testing.assert_allclose(u.snapshot()[1], 2., atol=1e-9, rtol=0.)

    u.assign(seed)
    data = d.SolverGMRES.AdditionalData(max_basis_size=5, use_default_residual=False)
    inner = d.SolverGMRES(d.SolverControl(100, 1e-13), data)
    outer = d.NewtonSolver(linear_solver=inner, preconditioner="jacobi", sufficient_decrease=0.8, rtol=1e-10)
    native = d.solve(residual == 0, u, bcs, cache_dir=tmp_path, nonlinear_solver=outer)
    assert native.converged and native.rejected_trials > 0
    assert all(report.residual_tolerance == 1e-13 for report in native.linear_reports)
    assert all(report.additional_data.max_basis_size == 5 for report in native.linear_reports)
    assert all(not report.additional_data.use_default_residual for report in native.linear_reports)
    np.testing.assert_allclose(u.snapshot()[1], 2., atol=1e-9, rtol=0.)


def test_python_solver_uses_private_candidates_and_current_tangent(problem, tmp_path):
    u, seed, residual, _, bcs = problem
    solver = DenseSolver(u, seed)
    config = d.NewtonSolver(linear_solver=solver, preconditioner="jacobi", sufficient_decrease=0.8, rtol=1e-10)
    first = d.solve(residual == 0, u, bcs, nonlinear_solver=config, cache_dir=tmp_path)
    assert first.converged and first.rejected_trials > 0
    assert len(solver.diagonals) == len(first.linear_reports) >= 2
    assert any(not np.array_equal(solver.diagonals[0], later) for later in solver.diagonals[1:])
    assert all(report.iterations == 1 and report.additional_data is None for report in first.linear_reports)
    np.testing.assert_allclose(u.snapshot()[1], 2., atol=1e-9, rtol=0.)

    u.assign(seed)
    second = d.solve(residual == 0, u, bcs, nonlinear_solver=config, cache_dir=tmp_path)
    assert first == second
    np.testing.assert_allclose(u.snapshot()[1], 2., atol=1e-9, rtol=0.)


def test_failed_inner_step_preserves_last_accepted_state(problem, tmp_path):
    u, seed, residual, _, bcs = problem
    common = dict(preconditioner="jacobi", cache_dir=tmp_path)
    with pytest.raises(NewtonSolveError) as after_first:
        d.solve(residual == 0, u, bcs, solver=DenseSolver(u, seed), max_iterations=1, **common)
    assert after_first.value.report.termination_reason == "iteration_limit"
    accepted = u.snapshot()[1]
    u.assign(seed)

    with pytest.raises(NewtonSolveError) as caught:
        d.solve(residual == 0, u, bcs, linear_solver=DenseSolver(u, seed, fail_on=2), **common)
    failure = caught.value
    assert failure.report.termination_reason == "linear_solve_failure"
    assert failure.report.iterations == 1 and failure.report.linear_solves == 2
    success, inner_failure = failure.report.linear_reports
    assert success.converged and not inner_failure.converged
    assert inner_failure.termination_reason == "solve_failed"
    assert inner_failure.iterations == 2
    np.testing.assert_array_equal(failure.solution, accepted)
    np.testing.assert_array_equal(u.snapshot()[1], accepted)


def test_configuration_snapshots_and_rejects_conflicts(problem, tmp_path):
    u, seed, residual, _, bcs = problem
    data = d.SolverGMRES.AdditionalData(max_basis_size=4, use_default_residual=False)
    inner_options = {"additional_data": data, "atol": 1e-13}
    config = d.NewtonSolver(linear_solver="gmres", linear_options=inner_options,
                            preconditioner="jacobi", atol=1e-10)
    data.max_basis_size = 8
    inner_options["atol"] = 1.
    for extra in ({"solver": "gmres"}, {"linear_solver": "gmres"}, {"atol": 1e-7},
                  {"linear_options": {}}, {"preconditioner": "jacobi"}):
        with pytest.raises(TypeError, match="configured NewtonSolver"):
            d.solve(residual == 0, u, bcs, nonlinear_solver=config, cache_dir=tmp_path, **extra)
    with pytest.raises(TypeError, match="Specify preconditioner only once"):
        d.NewtonSolver(linear_solver="gmres", preconditioner="jacobi",
                       linear_options={"preconditioner": "identity"})
    with pytest.raises(ValueError, match="GMRES preconditioner"):
        d.solve(residual == 0, u, bcs, solver="gmres", preconditioner="unavailable", cache_dir=tmp_path)
    np.testing.assert_array_equal(u.snapshot()[1], seed)

    report = d.solve(residual == 0, u, bcs, nonlinear_solver=config, cache_dir=tmp_path)
    assert report.converged
    for inner in report.linear_reports:
        assert inner.residual_tolerance < 1e-8
        snapshot = inner.additional_data
        assert snapshot.max_basis_size == 4
        snapshot.max_basis_size = 9
        assert inner.additional_data.max_basis_size == 4
