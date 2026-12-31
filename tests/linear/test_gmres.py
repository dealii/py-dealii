"""Compare the public GMRES entry points and their true residual targets."""

import dealii as d
import numpy as np
import pytest
import ufl


pytest.importorskip("dealii._native")


@pytest.fixture
def nonsymmetric():
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)
    space = d.FunctionSpace(mesh, "Q", 1)
    dense = np.array([[8., 1., 0., 1.], [-2., 5., 1., 0.], [1., 0., 6., -1.], [0., 2., 1., 7.]])
    matrix = d.SparseMatrix(d.DoFTools.make_sparsity_pattern(space.dof_handler))
    for (i, j), entry in np.ndenumerate(dense):
        matrix.add(i, j, entry)
    return space, matrix, dense


@pytest.mark.parametrize("scale", [0.0, 1e-8, 1.0, 1e6])
@pytest.mark.parametrize("omega", [None, 1.0, 0.7])
def test_gmres_keywords_and_explicit_objects_share_absolute_target(nonsymmetric, scale, omega):
    space, matrix, dense = nonsymmetric
    solution = d.Function(space)
    exact = scale * np.array([3., 1., -2., 4.])
    rhs = dense @ exact
    target = 1e-12 * float(np.linalg.norm(rhs))
    solver = d.SolverGMRES(d.SolverControl(20, target))
    preconditioner = None
    options = dict(backend="gmres", rtol=1e-12, atol=0., max_iterations=20)
    if omega is not None:
        preconditioner = d.PreconditionJacobi()
        preconditioner.initialize(matrix, omega=omega)
        options.update(preconditioner="jacobi", omega=omega)

    solution.assign(np.ones(space.n_dofs))
    high = d.solve(matrix, solution, rhs, **options)
    actual = solution.snapshot()[1].copy()
    solution.assign(np.full(space.n_dofs, 7.0))
    low = solver.solve(matrix, solution, rhs, preconditioner)
    result = solution.snapshot()[1]
    np.testing.assert_array_equal(result, actual)
    np.testing.assert_allclose(result, exact, rtol=2e-12, atol=1e-22)
    assert low.iterations == high.iterations
    if scale == 0:
        assert low.iterations == 0

    true_residual = np.linalg.norm(rhs - dense @ result)
    for report in (low, high):
        assert report.converged
        assert report.residual_tolerance == pytest.approx(target, rel=2e-15, abs=0)
        assert report.algebraic_residual_norm <= report.residual_tolerance
        assert report.algebraic_residual_norm == pytest.approx(true_residual, abs=2e-14 * scale)


def test_gmres_equation_and_assembled_system_reconstruct_constraints(tmp_path):
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)
    mesh.refine_global(1)
    next(iter(mesh.active_cells())).set_refine_flag()
    mesh.execute_coarsening_and_refinement()
    space = d.FunctionSpace(mesh, "Q", 2)
    u, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    x, _ = ufl.SpatialCoordinate(mesh)
    a = (ufl.inner(ufl.grad(u), ufl.grad(v)) + u.dx(0) * v) * ufl.dx
    L = v * ufl.dx
    bcs = [d.DirichletBC(space, 1 + x, "on_boundary")]
    system = d.assemble_system(a, L, bcs, cache_dir=tmp_path)
    solution = d.Function(space)
    points = d.DoFTools.map_dofs_to_support_points(space.dof_handler)
    options = dict(backend="gmres", preconditioner="jacobi", omega=1.0,
                   rtol=1e-12, atol=1e-14, max_iterations=100)

    for equation in (False, True):
        report = (d.solve(a == L, solution, bcs=bcs, cache_dir=tmp_path, **options)
                  if equation else d.solve(system, solution, **options))
        assert report.converged and report.free_residual_norm <= report.residual_tolerance
        values = solution.snapshot()[1]
        np.testing.assert_allclose(values, 1 + points[:, 0], rtol=0, atol=2e-11)
        np.testing.assert_array_equal(values, system.constraints.distribute(values.tolist()))


@pytest.mark.parametrize("limit, tolerance", [(0, 1e-12), (True, 1e-12), (2**31, 1e-12),
                                               (20, -1.0), (20, float("inf"))])
def test_control_rejects_invalid_limits_or_tolerances(limit, tolerance):
    with pytest.raises(ValueError):
        d.SolverControl(limit, tolerance)


def test_gmres_exhaustion_and_invalid_preconditioner_leave_field_unchanged(nonsymmetric):
    space, matrix, dense = nonsymmetric
    solution = d.Function(space)
    solution.assign(np.arange(space.n_dofs, dtype=float))
    revision, values = solution.snapshot()
    rhs = dense @ np.ones(space.n_dofs)
    solver = d.SolverGMRES(d.SolverControl(1, 1e-15))
    jacobi = d.PreconditionJacobi()

    with pytest.raises(TypeError, match="SolverControl"):
        d.SolverGMRES(None)
    with pytest.raises(ValueError, match="Initialize"):
        solver.solve(matrix, solution, rhs, jacobi)
    with pytest.raises(TypeError, match="PreconditionJacobi"):
        solver.solve(matrix, solution, rhs, object())
    with pytest.raises(ValueError, match="omega"):
        jacobi.initialize(matrix, omega=float("inf"))
    with pytest.raises(ValueError, match="omega"):
        d.solve(matrix, solution, rhs, backend="gmres", omega=1.0)
    jacobi.initialize(matrix)
    with pytest.raises(d.LinearSolveError) as failed:
        solver.solve(matrix, solution, rhs, jacobi)
    assert failed.value.report.termination_reason == "iteration_limit"
    assert failed.value.report.iterations == 1
    assert failed.value.report.algebraic_residual_norm > 1e-15
    with pytest.raises(d.LinearSolveError, match="convergence") as high_failed:
        d.solve(matrix, solution, rhs, backend="gmres", preconditioner="jacobi", rtol=0,
                atol=1e-15, max_iterations=1)
    assert high_failed.value.report.termination_reason == failed.value.report.termination_reason
    assert solution.snapshot()[0] == revision
    np.testing.assert_array_equal(solution.snapshot()[1], values)


def test_jacobi_reuse_requires_live_layout_and_unchanged_diagonal(nonsymmetric):
    space, matrix, dense = nonsymmetric
    solution = d.Function(space)
    rhs = dense @ np.ones(space.n_dofs)
    solver = d.SolverGMRES(d.SolverControl(20, 1e-12))
    jacobi = d.PreconditionJacobi()
    jacobi.initialize(matrix)
    assert solver.solve(matrix, solution, rhs, jacobi).converged

    wrong_field = d.Function(d.FunctionSpace(space.triangulation, "Q", 1))
    with pytest.raises(ValueError, match="same DoF handler"):
        solver.solve(matrix, wrong_field, rhs, jacobi)
    np.testing.assert_array_equal(wrong_field.snapshot()[1], 0.0)

    other = d.SparseMatrix(d.DoFTools.make_sparsity_pattern(space.dof_handler))
    with pytest.raises(ValueError, match="different matrix"):
        solver.solve(other, solution, rhs, jacobi)
    with pytest.raises(ValueError, match="diagonal"):
        d.PreconditionJacobi().initialize(other)

    matrix.add(0, 1, 1.0)
    assert solver.solve(matrix, solution, rhs, jacobi).converged
    matrix.add(0, 0, 1.0)
    with pytest.raises(ValueError, match="diagonal changed"):
        solver.solve(matrix, solution, rhs, jacobi)
    jacobi.initialize(matrix)
    assert solver.solve(matrix, solution, rhs, jacobi).converged

    handler, element = space.dof_handler, space.finite_element
    space.triangulation.refine_global(1)
    with pytest.raises(ValueError, match="mesh changed after distribution"):
        solver.solve(matrix, solution, rhs, jacobi)
    handler.distribute_dofs(element)
    with pytest.raises(ValueError, match="stale DoF layout"):
        solver.solve(matrix, solution, rhs, jacobi)
