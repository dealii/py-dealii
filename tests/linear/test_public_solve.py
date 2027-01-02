"""Check explicit solver selection through the public Python dispatcher."""

import numpy as np
import pytest
import ufl

import dealii as d

pytest.importorskip("dealii._native")


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("solver", [None, "gmres"])
def test_affine_poisson(degree, solver, tmp_path):
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [3, 3], (0., 0.), (1., 1.), colorize=True)
    V = d.FunctionSpace(mesh, "Q", degree)
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    x = ufl.SpatialCoordinate(mesh)
    a = ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
    L = d.Constant(mesh, 0.0) * v * ufl.dx
    u = d.Function(V)
    bcs = [d.DirichletBC(V, 1.0, 0), d.DirichletBC(V, 2.0, 1)]
    options = {} if solver is None else {"solver": solver}
    report = d.solve(a == L, u, bcs=bcs, cache_dir=tmp_path, **options)
    assert report.converged
    assert report.termination_reason == "solved"
    assert report.residual_history[-1] < 1e-10
    assert report.free_residual_norm < 1e-10
    if solver is None:
        assert report.iterations == 1
        assert report.monitored_residual_norm is None
        assert report.residual_tolerance is None
    else:
        assert report.iterations > 0
        assert report.monitored_residual_norm <= report.residual_tolerance
    error_squared = d.assemble((u - (1 + x[0]))**2 * ufl.dx, cache_dir=tmp_path)
    assert error_squared < 1e-20

    generation, accepted = u.snapshot()
    with pytest.raises(ValueError, match="umfpack.*gmres"):
        d.solve(a == L, u, bcs=bcs, solver="unknown", cache_dir=tmp_path)
    after_generation, after_values = u.snapshot()
    assert after_generation == generation
    np.testing.assert_array_equal(after_values, accepted)


@pytest.mark.parametrize("preconditioner", ["identity", "ssor"])
def test_cg_zero_rhs_and_absolute_tolerance(preconditioner, tmp_path):
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)
    mesh.refine_global(1)
    space = d.FunctionSpace(mesh, "Q", 1)
    p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    a = ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
    L = d.Constant(mesh, 0.) * v * ufl.dx
    bcs = [d.DirichletBC(space, 0., "on_boundary")]
    system = d.assemble_system(a, L, bcs, cache_dir=tmp_path)
    u = d.Function(space)
    options = dict(solver="cg", preconditioner=preconditioner)
    for solve in (lambda: d.solve(system, u, **options),
                  lambda: d.solve(a == L, u, bcs, cache_dir=tmp_path, **options)):
        u.assign(np.ones(space.n_dofs))
        report = solve()
        assert report.converged and report.iterations == 0
        assert report.residual_tolerance == report.algebraic_residual_norm == 0.
        assert report.monitored_residual_norm == report.free_residual_norm == 0.
        np.testing.assert_array_equal(u.snapshot()[1], 0.)

    L = v * ufl.dx
    system = d.assemble_system(a, L, bcs, cache_dir=tmp_path)
    norm = np.linalg.norm(system.rhs)
    report = d.solve(system, u, **options, rtol=0., atol=2 * norm)
    assert report.iterations == 0
    assert report.residual_tolerance == 2 * norm
    assert report.monitored_residual_norm == pytest.approx(norm)


def test_cg_invalid_controls_and_iteration_limit(tmp_path):
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)
    mesh.refine_global(3)
    space = d.FunctionSpace(mesh, "Q", 1)
    p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    u = d.Function(space)
    x = ufl.SpatialCoordinate(mesh)
    a = ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
    L = (1 + x[0]) * v * ufl.dx
    bcs = [d.DirichletBC(space, 0., "on_boundary")]
    system = d.assemble_system(a, L, bcs, cache_dir=tmp_path)
    u.assign(np.arange(space.n_dofs, dtype=float))
    revision, values = u.snapshot()

    for solve in (lambda **options: d.solve(system, u, **options),
                  lambda **options: d.solve(a == L, u, bcs, cache_dir=tmp_path, **options)):
        for invalid, match in (
            ({"preconditioner": "jacobi"}, "preconditioner"),
            ({"preconditioner": "identity", "omega": 1.2}, "omega requires"),
            ({"omega": 2.}, "omega"),
            ({"omega": 0.}, "omega"),
            ({"omega": float("nan")}, "omega"),
            ({"rtol": -1e-6}, "rtol"),
            ({"rtol": 10**400}, "rtol"),
            ({"atol": float("inf")}, "atol"),
            ({"max_iterations": 0}, "max_iterations"),
            ({"max_iterations": 1.5}, "max_iterations"),
            ({"max_iterations": True}, "max_iterations"),
            ({"max_iterations": 2**31}, "max_iterations"),
        ):
            with pytest.raises(ValueError, match=match):
                solve(solver="cg", **invalid)
        with pytest.raises(TypeError, match="Linear solver controls require"):
            solve(solver="umfpack", preconditioner="identity")
        with pytest.raises(TypeError, match="Linear solver controls require"):
            solve(solver="umfpack", rtol=1e-6)
        with pytest.raises(d.LinearSolveError) as failed:
            solve(solver="cg", max_iterations=1, rtol=1e-12)
        report = failed.value.report
        assert not report.converged and report.termination_reason == "iteration_limit"
        assert report.iterations == 1
        assert report.monitored_residual_norm > report.residual_tolerance
        assert report.algebraic_residual_norm > report.residual_tolerance
        assert report.free_residual_norm is None

    residual = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx - L
    with pytest.raises(TypeError, match="Linear solver controls require"):
        d.solve(residual == 0, u, bcs, omega=1.2, cache_dir=tmp_path)
    assert u.snapshot()[0] == revision
    np.testing.assert_array_equal(u.snapshot()[1], values)
    report = d.solve(residual == 0, u, bcs, solver="cg", cache_dir=tmp_path)
    assert report.converged and report.linear_reports
    assert all(inner.converged for inner in report.linear_reports)


@pytest.mark.parametrize("bad_block,match", [
    ([[1., 2.], [0., 1.]], "symmetric"),
    ([[-1., 0.], [0., 1.]], "positive diagonal"),
    ([[1., 2.], [2., 1.]], "curvature"),
])
def test_cg_rejects_unsuitable_matrices(bad_block, match):
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)
    space = d.FunctionSpace(mesh, "Q", 1)
    builder = d.SystemAssembler(space)
    local = np.eye(4)
    local[:2, :2] = bad_block
    builder.add(next(iter(space.active_cells())), local, np.array([1., -1., 0., 0.]))
    system = builder.finalize()
    u = d.Function(space)
    u.assign(np.full(4, 3.))
    revision, values = u.snapshot()
    with pytest.raises(d.LinearSolveError, match=match) as failed:
        d.solve(system, u, solver="cg", preconditioner="identity")
    assert failed.value.report.termination_reason == "incompatible_matrix"
    assert u.snapshot()[0] == revision
    np.testing.assert_array_equal(u.snapshot()[1], values)


@pytest.mark.parametrize("use_context", [False, True], ids=["module", "dimensions"])
def test_linear_solver_aliases_and_rejection_before_mutation(use_context, tmp_path):
    api = d.Dimensions(2, 2) if use_context else d
    mesh = api.Triangulation()
    api.GridGenerator.hyper_cube(mesh)
    space = api.FunctionSpace(mesh, "Q", 1)
    trial, test = ufl.TrialFunction(space), ufl.TestFunction(space)
    a = trial * test * ufl.dx
    load = test * ufl.dx
    system = api.assemble_system(a, load, cache_dir=tmp_path)
    u = api.Function(space)
    calls = (
        lambda **kw: api.solve(a == load, u, cache_dir=tmp_path, **kw),
        lambda **kw: api.solve(system, u, **kw),
        lambda **kw: api.solve(system.matrix, u, system.rhs, **kw),
    )
    for solve in calls:
        report = solve()
        assert report.converged and report.iterations == 1
        assert report.monitored_residual_norm is None
        np.testing.assert_allclose(u.snapshot()[1], 1., rtol=0, atol=1e-14)
        opts = {"preconditioner": "jacobi"}
        gmres = solve(**opts, solver="gmres")
        report = solve(**opts, **{"linear_solver": "gmres"})
        assert gmres == report
        assert report.converged and report.monitored_residual_norm <= report.residual_tolerance
        np.testing.assert_allclose(u.snapshot()[1], 1., rtol=0, atol=1e-14)

        revision, values = u.snapshot()
        for bad, error, message in (
            ({"backend": "gmres"}, TypeError, "backend=.*solver="),
            ({"solver": "cg", "backend": "cg"}, TypeError, "backend=.*solver="),
            ({"linear_solver": "cg", "backend": None}, TypeError, "backend=.*solver="),
            ({"solver": "cg", "linear_solver": "cg"}, TypeError, "only one of"),
            ({"solver": "cg", "linear_solver": "gmres"}, TypeError, "only one of"),
            ({"solver": None}, TypeError, "linear solver must be a string"),
            ({"linear_solver": None}, TypeError, "linear solver must be a string"),
            ({"solver": "newton"}, ValueError, "Unsupported serial linear solver"),
            ({"linear_solver": "newton"}, ValueError, "Unsupported serial linear solver"),
            ({"nonlinear_solver": "newton"}, TypeError, "requires a UFL residual"),
            ({"nonlinear_solver": None}, TypeError, "requires a UFL residual"),
        ):
            with pytest.raises(error, match=message):
                solve(**bad)
        assert u.snapshot()[0] == revision
        np.testing.assert_array_equal(u.snapshot()[1], values)


@pytest.mark.parametrize("use_direct_adapter", [False, True], ids=["equation", "residual-adapter"])
def test_nonlinear_solver_selects_outer_method_and_preserves_inner_alias(use_direct_adapter, tmp_path):
    api = d.Dimensions(2, 2)
    mesh = api.Triangulation()
    api.GridGenerator.hyper_cube(mesh)
    space = api.FunctionSpace(mesh, "Q", 1)
    u = api.Function(space)
    test = ufl.TestFunction(space)
    residual = (u**2 - 1) * test * ufl.dx
    seed = np.full(space.n_dofs, 0.6)
    u.assign(seed)

    def solve(**options):
        if use_direct_adapter:
            return api.solve_nonlinear(residual, u, cache_dir=tmp_path, **options)
        return d.solve(residual == 0, u, cache_dir=tmp_path, **options)

    first = solve(solver="gmres")
    first_solution = u.snapshot()[1]
    u.assign(seed)
    second = solve(**{"linear_solver": "gmres", "nonlinear_solver": "newton"})
    assert first == second and second.converged
    np.testing.assert_array_equal(u.snapshot()[1], first_solution)
    np.testing.assert_allclose(first_solution, 1., rtol=0, atol=1e-9)

    u.assign(seed)
    revision, values = u.snapshot()
    for bad, error, message in (
        ({"backend": "gmres"}, TypeError, "backend=.*solver="),
        ({"backend": "gmres", "solver": "gmres"}, TypeError, "backend=.*solver="),
        ({"solver": "gmres", "linear_solver": "gmres"}, TypeError, "only one of"),
        ({"linear_solver": "newton"}, ValueError, "Unsupported serial linear solver"),
        ({"nonlinear_solver": "gmres"}, ValueError, "Unsupported nonlinear solver"),
        ({"nonlinear_solver": None}, ValueError, "Unsupported nonlinear solver"),
    ):
        with pytest.raises(error, match=message):
            solve(**bad)
    assert u.snapshot()[0] == revision
    np.testing.assert_array_equal(u.snapshot()[1], values)
