"""Native Richardson settings, checked block preconditioning and solve reports."""

import dealii as d
import numpy as np
import pytest
import ufl

pytest.importorskip("dealii._native")


def serial_system():
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)
    space = d.FunctionSpace(mesh, "Q", 1)
    dense = np.array([
        [0.8, 0.1, 0., 0.1],
        [-0.2, 0.5, 0.1, 0.],
        [0.1, 0., 0.6, -0.1],
        [0., 0.2, 0.1, 0.7],
    ])
    matrix = d.SparseMatrix(d.DoFTools.make_sparsity_pattern(space.dof_handler))
    for row, col in zip(*dense.nonzero(), strict=True):
        matrix.add(int(row), int(col), dense[row, col])
    exact = np.array([4., -3., 1., 2.])
    return matrix, d.Function(space), dense @ exact, exact


def test_defaults_and_configured_damping():
    matrix, solution, rhs, exact = serial_system()
    defaults = d.solver_additional_data("richardson")
    assert type(defaults) is d.SolverRichardson.AdditionalData
    assert defaults.omega == 1.
    assert defaults.use_preconditioned_residual is False
    report = d.solve(matrix, solution, rhs, solver="richardson")
    assert report.converged
    assert report.residual_tolerance == 1e-12
    assert report.monitored_residual_norm == pytest.approx(report.algebraic_residual_norm)
    np.testing.assert_allclose(solution.snapshot()[1], exact, rtol=0., atol=3e-12)

    defaults.omega = np.float64(0.85)
    configured = d.SolverRichardson(d.SolverControl(1000, 1e-12), additional_data=defaults)
    defaults.omega = 0.3
    for report in (
        configured.solve(matrix, solution, rhs),
        d.solve(matrix, solution, rhs, linear_solver=configured),
    ):
        assert report.converged
        assert report.additional_data.omega == 0.85
        copy = report.additional_data
        copy.omega = 0.2
        assert report.additional_data.omega == 0.85
    assert configured.additional_data.omega == 0.85
    assert d.SolverRichardson.AdditionalData(omega=-0.5).omega == -0.5
    np.testing.assert_allclose(solution.snapshot()[1], exact, rtol=0., atol=3e-12)


def test_dg_block_residual_monitoring(tmp_path):
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [2, 1], (0., 0.), (2., 1.))
    space = d.FunctionSpace(mesh, "DGQ", 1)
    u, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    a = (u * v + 0.1 * u.dx(0) * v) * ufl.dx
    load = v * ufl.dx
    system = d.assemble_system(a, load, cache_dir=tmp_path)
    solution = d.Function(space)
    preconditioner = d.PreconditionBlockSSOR()
    preconditioner.initialize(system.matrix, relaxation=0.8)
    data = d.SolverRichardson.AdditionalData(omega=0.85, use_preconditioned_residual=True)
    configured = d.SolverRichardson(d.SolverControl(1000, 1e-12), additional_data=data)
    for report in (
        configured.solve(system.matrix, solution, system.rhs, preconditioner),
        d.solve(system, solution, solver=configured, preconditioner=preconditioner),
        d.solve(a == load, solution, solver="richardson", preconditioner="block_ssor",
                preconditioner_relaxation=0.8, additional_data=data, cache_dir=tmp_path),
    ):
        assert report.converged
        assert report.additional_data.omega == 0.85
        assert report.additional_data.use_preconditioned_residual
        assert report.preconditioner_additional_data.block_size == 4
        assert report.preconditioner_additional_data.relaxation == 0.8
        algebraic = system.rhs - system.matrix.vmult(solution.snapshot()[1])
        assert report.monitored_residual_norm == pytest.approx(
            np.linalg.norm(preconditioner.vmult(algebraic)), abs=2e-14
        )
        assert report.algebraic_residual_norm == pytest.approx(np.linalg.norm(algebraic), abs=2e-14)
    np.testing.assert_allclose(solution.snapshot()[1], 1., rtol=0., atol=2e-12)
    with pytest.raises(TypeError, match="owns its settings"):
        d.solve(system, solution, solver=configured, preconditioner=preconditioner,
                preconditioner_relaxation=0.7)


def test_invalid_controls_and_failure_preserve_field():
    matrix, solution, rhs, _ = serial_system()
    data_type = d.SolverRichardson.AdditionalData
    data = data_type()
    for value in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="must be finite"):
            data_type(omega=value)
        with pytest.raises(ValueError, match="must be finite"):
            data.omega = value
    with pytest.raises(TypeError, match="real number"):
        data_type(omega=True)
    with pytest.raises(TypeError, match="AdditionalData type"):
        d.solve(matrix, solution, rhs, solver="richardson",
                additional_data=d.SolverCG.AdditionalData())
    with pytest.raises(ValueError, match="positive signed 32-bit integer"):
        d.solve(matrix, solution, rhs, solver="richardson", max_iterations=0)
    with pytest.raises(ValueError, match="must be.*identity.*block_ssor"):
        d.solve(matrix, solution, rhs, solver="richardson", preconditioner="jacobi")
    revision, baseline = solution.snapshot()
    with pytest.raises(d.LinearSolveError) as failed:
        d.solve(matrix, solution, rhs, solver="richardson", max_iterations=1, atol=1e-15)
    assert failed.value.report.termination_reason == "iteration_limit"
    assert failed.value.report.iterations == 1
    assert failed.value.report.monitored_residual_norm > 1e-15
    assert solution.snapshot()[0] == revision
    np.testing.assert_array_equal(solution.snapshot()[1], baseline)


def test_common_iteration_controls_use_selected_richardson_monitor():
    matrix, target, rhs, _ = serial_system()
    preconditioner = d.PreconditionBlockSSOR()
    preconditioner.initialize(matrix, block_size=2, relaxation=0.8)
    data = d.SolverRichardson.AdditionalData(omega=0.85, use_preconditioned_residual=True)
    control = d.ReductionControl(100, 1.e-14, 0.3, record_residual_history=True)
    solver = d.SolverRichardson(control, additional_data=data)
    report = solver.solve(matrix, target, rhs, preconditioner)
    initial = np.linalg.norm(preconditioner.vmult(rhs))
    assert report.residual_history[0] == pytest.approx(initial)
    assert report.residual_tolerance == pytest.approx(0.3 * initial)
    assert report.monitored_residual_norm <= report.residual_tolerance
    assert report.termination_reason == "solved"

    report = d.solve(matrix, target, rhs, solver="richardson", additional_data=data,
                     preconditioner=preconditioner,
                     control=d.IterationNumberControl(1, 1.e-14, record_residual_history=True))
    assert len(report.residual_history) == 2
    assert report.iterations == 1
    assert report.termination_reason == "accepted_iteration_limit"
