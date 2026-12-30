"""Check both serial CG entry points and the reconstructed free residual."""

import numpy as np
import pytest
import ufl

import dealii as d

native = pytest.importorskip("dealii._native")


def _poisson(degree, adaptive):
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [3, 3], (0., 0.), (1., 1.))
    if adaptive:
        next(iter(mesh.active_cells())).set_refine_flag()
        mesh.execute_coarsening_and_refinement()
    space = d.FunctionSpace(mesh, "Q", degree)
    return space, *_poisson_forms(space)


def _poisson_forms(space):
    p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    x, y = ufl.SpatialCoordinate(space.triangulation)
    a = ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
    L = (1 + x + y) * v * ufl.dx
    bcs = [d.DirichletBC(space, 1 + x + 2 * y, "on_boundary")]
    return a, L, bcs


def _dense(matrix):
    rows, cols = matrix.shape
    return np.array([[matrix.el(i, j) for j in range(cols)] for i in range(rows)])


def _algebraic_start(system, matrix, physical):
    constrained = np.array([system.constraints.is_constrained(i) for i in range(len(physical))])
    expected = physical.copy()
    expected[constrained] = system.rhs[constrained] / matrix.diagonal()[constrained]
    return expected, constrained


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("adaptive", [False, True])
def test_cg_routes_and_free_residual(degree, adaptive, tmp_path):
    space, a, L, bcs = _poisson(degree, adaptive)
    quadrature = d.QGauss(degree + 1)
    assembly = dict(quadrature=quadrature, cache_dir=tmp_path)
    builder = d.SystemAssembler(space, bcs)
    flags = (d.update_values | d.update_gradients | d.update_quadrature_points
             | d.update_JxW_values)
    fe = d.FEValues(space, quadrature, flags=flags)
    for cell in space.active_cells():
        fe.reinit(cell)
        gradients, weights = fe.shape_gradients, fe.JxW
        forcing = 1 + fe.quadrature_points.sum(axis=1)
        local_A = np.einsum("qid,qjd,q->ij", gradients, gradients, weights)
        local_b = fe.shape_values.T @ (forcing * weights)
        builder.add(cell, local_A, local_b)
    system = builder.finalize()

    direct = d.Function(space)
    d.solve(system, direct)
    raw_A, raw_b = d.assemble(a, **assembly), d.assemble(L, **assembly)
    dofs = space.n_dofs
    free = [i for i in range(dofs) if not system.constraints.is_constrained(i)]
    lift = np.asarray(system.constraints.distribute([0.] * dofs))
    extension = np.column_stack([
        np.asarray(system.constraints.distribute(unit.tolist())) - lift
        for unit in np.eye(dofs)[free]
    ])

    for preconditioner in ("identity", "ssor"):
        for tolerance in (1e-6, 1e-12):
            options = dict(backend="cg", preconditioner=preconditioner,
                           rtol=tolerance, atol=0., max_iterations=1000)
            if preconditioner == "ssor":
                options["omega"] = 1.2
            manual, variational = d.Function(space), d.Function(space)
            manual.assign(np.full(dofs, -10.))
            report = d.solve(system, manual, **options)
            other = d.solve(a == L, variational, bcs, **assembly, **options)
            assert report.iterations == other.iterations > 0
            values = manual.snapshot()[1]
            np.testing.assert_allclose(values, variational.snapshot()[1], rtol=0., atol=2e-13)
            np.testing.assert_allclose(values, direct.snapshot()[1], rtol=0.,
                                       atol=1e-4 if tolerance == 1e-6 else 2e-10)
            target = tolerance * np.linalg.norm(system.rhs)
            assert report.residual_tolerance == pytest.approx(target, rel=2e-14)
            for result, field in ((report, manual), (other, variational)):
                assert result.converged and result.termination_reason == "solved"
                assert result.linear_solves == 1
                assert result.residual_history == (result.algebraic_residual_norm,)
                assert result.initial_algebraic_residual_norm == pytest.approx(
                    np.linalg.norm(system.rhs), rel=2e-14,
                )
                assert result.monitored_residual_norm <= result.residual_tolerance
                assert result.algebraic_residual_norm <= result.residual_tolerance
                assert result.free_residual_norm <= result.residual_tolerance
                physical = extension.T @ (np.asarray(raw_A.vmult(field.snapshot()[1].tolist())) - raw_b)
                assert result.free_residual_norm == pytest.approx(np.linalg.norm(physical), abs=2e-13)
            if adaptive:
                full = np.asarray(system.matrix.vmult(values.tolist())) - system.rhs
                assert np.linalg.norm(full) > 1e-2


def test_current_cg_routes_and_transaction(tmp_path):
    space, a, L, bcs = _poisson(2, True)
    assembly = dict(quadrature=d.QGauss(3), cache_dir=tmp_path)
    system = d.assemble_system(a, L, bcs, **assembly)
    rhs = system.rhs.copy()
    matrix = _dense(system.matrix)
    seed = system.constraints.distribute(np.linspace(-1., 1., space.n_dofs).tolist())
    field, variational = (d.Function(space).assign(seed) for _ in range(2))
    revision, values = field.snapshot()
    initial, constrained = _algebraic_start(system, matrix, values)
    assert np.max(np.abs(initial[constrained] - values[constrained])) > 1e-2
    x, y = d.DoFTools.map_dofs_to_support_points(space.dof_handler).T
    assert np.any(constrained & (x > 0) & (x < 1) & (y > 0) & (y < 1))
    norm = np.linalg.norm(rhs - matrix @ initial)
    assert abs(norm - np.linalg.norm(rhs - matrix @ values)) > 1e-2
    options = dict(backend="cg", initial_guess="current", rtol=1e-10)

    with pytest.raises(d.LinearSolveError) as failure:
        d.solve(system, field, **options, max_iterations=1)
    report = failure.value.report
    assert report.termination_reason == "iteration_limit"
    assert report.iterations == 1
    assert report.initial_algebraic_residual_norm == pytest.approx(norm, rel=2e-14)
    assert report.algebraic_residual_norm > report.residual_tolerance
    assert field.snapshot()[0] == revision
    np.testing.assert_array_equal(field.snapshot()[1], values)

    report = d.solve(system, field, **options)
    other = d.solve(a == L, variational, bcs, **assembly, **options)
    assert report.iterations == other.iterations > 0
    for result in report, other:
        assert result.initial_algebraic_residual_norm == pytest.approx(norm, rel=2e-14)
        assert result.algebraic_residual_norm <= result.residual_tolerance
        assert result.free_residual_norm <= result.residual_tolerance
    revision_after, solved = field.snapshot()
    assert revision_after == revision + 1
    np.testing.assert_allclose(solved, variational.snapshot()[1], rtol=0., atol=2e-13)
    np.testing.assert_array_equal(solved, system.constraints.distribute(solved.tolist()))

    # The converged field already meets the same stopping target at entry.
    exact = d.solve(system, field, **options)
    assert exact.iterations == 0
    assert exact.initial_algebraic_residual_norm <= exact.residual_tolerance
    assert field.snapshot()[0] == revision + 2
    np.testing.assert_array_equal(field.snapshot()[1], solved)
    np.testing.assert_array_equal(system.rhs, rhs)
    np.testing.assert_array_equal(_dense(system.matrix), matrix)


def test_current_cg_with_zero_rhs(tmp_path):
    space, a, L, _ = _poisson(1, False)
    v, = L.arguments()
    zero = d.Constant(space.triangulation, 0.) * v * ufl.dx
    bcs = [d.DirichletBC(space, 0., "on_boundary")]
    system = d.assemble_system(a, zero, bcs, cache_dir=tmp_path)
    matrix = _dense(system.matrix)
    np.testing.assert_array_equal(system.rhs, np.zeros(space.n_dofs))
    field = d.Function(space).assign(np.ones(space.n_dofs))
    initial, _ = _algebraic_start(system, matrix, field.snapshot()[1])
    options = dict(backend="cg", preconditioner="identity", rtol=1e-6, atol=1e-12)
    report = d.solve(system, field, initial_guess="current", **options)
    assert report.iterations > 0
    assert report.initial_algebraic_residual_norm == pytest.approx(np.linalg.norm(matrix @ initial))
    assert report.residual_tolerance == options["atol"]
    np.testing.assert_allclose(field.snapshot()[1], 0., rtol=0., atol=1e-12)

    field.assign(np.ones(space.n_dofs))
    report = d.solve(system, field, **options)
    assert report.initial_algebraic_residual_norm == 0.
    assert report.iterations == 0


def test_current_cg_rejects_invalid_policy_field_and_layout(tmp_path):
    space, a, L, bcs = _poisson(1, False)
    system = d.assemble_system(a, L, bcs, cache_dir=tmp_path)
    field = d.Function(space).assign(np.ones(space.n_dofs))
    revision, values = field.snapshot()

    for policy in ("zero", "previous", None, ...):
        with pytest.raises(ValueError, match="initial_guess"):
            d.solve(system, field, backend="cg", initial_guess=policy)
    for backend in ("gmres", "umfpack"):
        with pytest.raises(TypeError, match="linear system"):
            d.solve(system, field, backend=backend, initial_guess="current")
    residual = ufl.action(a, field) - L
    with pytest.raises(TypeError, match="linear system"):
        d.solve(residual == 0, field, bcs, backend="cg", initial_guess="current")
    with pytest.raises(RuntimeError, match="being edited"), field.edit() as editing:
        editing[:] = 2.
        d.solve(system, field, backend="cg", initial_guess="current")
    assert field.snapshot()[0] == revision
    np.testing.assert_array_equal(field.snapshot()[1], values)

    values[0] = np.nan
    field.assign(values)
    revision = field.snapshot()[0]
    with pytest.raises(ValueError, match="finite"):
        d.solve(system, field, backend="cg", initial_guess="current")
    assert field.snapshot()[0] == revision
    np.testing.assert_array_equal(field.snapshot()[1], values)

    other_space = d.FunctionSpace(space.triangulation, "Q", 1)
    with pytest.raises(ValueError, match="DoF handler"):
        d.solve(system, d.Function(other_space), backend="cg", initial_guess="current")
    space.dof_handler.distribute_dofs(space.finite_element)
    with pytest.raises(ValueError, match="stale"):
        d.solve(system, field, backend="cg", initial_guess="current")


def test_current_cg_after_solution_transfer(tmp_path):
    space, a, L, bcs = _poisson(2, False)
    assembly = dict(quadrature=d.QGauss(3), cache_dir=tmp_path)
    options = dict(backend="cg", preconditioner="ssor", omega=1.2, rtol=1e-10, atol=0.)
    source = d.Function(space)
    d.solve(a == L, source, bcs, **assembly, **options)

    mesh, handler, element = space.triangulation, space.dof_handler, space.finite_element
    next(iter(mesh.active_cells())).set_refine_flag()
    transfer = d.SolutionTransfer(source)
    mesh.prepare_coarsening_and_refinement()
    transfer.prepare()
    mesh.execute_coarsening_and_refinement()
    handler.distribute_dofs(element)
    new_space = d.FunctionSpace(mesh, element, handler)
    a, L, bcs = _poisson_forms(new_space)
    transferred = transfer.interpolate(new_space, bcs=bcs)

    system = d.assemble_system(a, L, bcs, **assembly)
    matrix = _dense(system.matrix)
    rhs = system.rhs.copy()
    transferred_revision, physical = transferred.snapshot()
    initial, constrained = _algebraic_start(system, matrix, physical)
    assert np.max(np.abs(initial[constrained] - physical[constrained])) > 1e-2
    np.testing.assert_array_equal(physical, system.constraints.distribute(physical.tolist()))

    zero = d.Function(new_space)
    cold = d.solve(system, zero, **options)
    warm = d.solve(system, transferred, initial_guess="current", **options)
    assert cold.initial_algebraic_residual_norm == pytest.approx(np.linalg.norm(rhs), rel=2e-14)
    assert warm.initial_algebraic_residual_norm == pytest.approx(
        np.linalg.norm(rhs - matrix @ initial), abs=2e-13,
    )
    target = cold.residual_tolerance
    assert warm.residual_tolerance == target
    for report in cold, warm:
        assert report.algebraic_residual_norm <= target
        assert report.free_residual_norm <= target
    print(f"Q2 after transfer: zero {cold.iterations} iterations, current {warm.iterations} iterations")

    free = ~constrained
    lambda_min = np.linalg.eigvalsh(matrix[np.ix_(free, free)])[0]
    assert lambda_min > 0.
    revision, warm_values = transferred.snapshot()
    assert revision == transferred_revision + 1
    assert np.linalg.norm((warm_values - zero.snapshot()[1])[free]) <= 2 * target / lambda_min
    for values in warm_values, zero.snapshot()[1]:
        np.testing.assert_array_equal(values, system.constraints.distribute(values.tolist()))
    np.testing.assert_array_equal(system.rhs, rhs)
    np.testing.assert_array_equal(_dense(system.matrix), matrix)


def test_step3_identity_and_ssor_on_the_same_square(tmp_path):
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh, -1., 1.)
    mesh.refine_global(5)
    space = d.FunctionSpace(mesh, "Q", 1)
    p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    a = ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
    bcs = [d.DirichletBC(space, 0., "on_boundary")]
    system = d.assemble_system(a, v * ufl.dx, bcs, quadrature=d.QGauss(2), cache_dir=tmp_path)
    identity, ssor, direct = (d.Function(space) for _ in range(3))
    identity_report = d.solve(system, identity, backend="cg", preconditioner="identity")
    ssor_report = d.solve(system, ssor, backend="cg")
    d.solve(system, direct)
    assert space.n_dofs == 1089
    # The independent FEValues step-3 fixture in serial_system.cc uses the
    # tutorial's MatrixTools boundary elimination and reports the native count.
    assert identity_report.iterations == 36
    assert 0 < ssor_report.iterations < identity_report.iterations
    for report, field in ((identity_report, identity), (ssor_report, ssor)):
        values = field.snapshot()[1]
        free_residual = np.linalg.norm(np.asarray(system.matrix.vmult(values.tolist())) - system.rhs)
        assert free_residual == pytest.approx(report.free_residual_norm, abs=1e-14)
        assert free_residual <= 1e-6 * np.linalg.norm(system.rhs)
        np.testing.assert_allclose(values, direct.snapshot()[1], rtol=0., atol=1e-6)


def test_step4_identity_on_hexahedra(tmp_path):
    if native._for_dimensions(3, 3) is None:
        pytest.skip("This runtime has no (3, 3) pair")
    d3 = d.Dimensions(3)
    mesh = d3.Triangulation()
    d3.GridGenerator.hyper_cube(mesh, -1., 1.)
    mesh.refine_global(4)
    space = d3.FunctionSpace(mesh, "Q", 1)
    p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    x = ufl.SpatialCoordinate(mesh)
    a = ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
    L = sum(4 * x[i]**4 for i in range(3)) * v * ufl.dx
    bcs = [d3.DirichletBC(space, ufl.dot(x, x), "on_boundary")]
    assembly = dict(quadrature=d3.QGauss(2), cache_dir=tmp_path)
    system = d3.assemble_system(a, L, bcs, **assembly)
    assembled, variational, direct = (d3.Function(space) for _ in range(3))
    options = dict(backend="cg", preconditioner="identity")
    report = d3.solve(system, assembled, **options)
    other = d3.solve(a == L, variational, bcs, **assembly, **options)
    d3.solve(system, direct)
    assert space.n_dofs == 4913
    assert report.iterations == other.iterations > 0
    assert report.free_residual_norm <= report.residual_tolerance
    np.testing.assert_allclose(assembled.snapshot()[1], variational.snapshot()[1], rtol=0., atol=2e-13)
    np.testing.assert_allclose(assembled.snapshot()[1], direct.snapshot()[1], rtol=0., atol=2e-5)
