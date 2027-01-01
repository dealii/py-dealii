"""Typed solver settings are applied by the native solver and copied in reports."""

import dealii as d
import numpy as np
import pytest
import ufl


pytest.importorskip("dealii._native")


@pytest.fixture
def sparse_problem():
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)
    space = d.FunctionSpace(mesh, "Q", 1)

    def problem(entries):
        matrix = d.SparseMatrix(d.DoFTools.make_sparsity_pattern(space.dof_handler))
        for (i, j), entry in np.ndenumerate(entries):
            matrix.add(i, j, entry)
        exact = np.array([3., 1., -2., 4.])
        return matrix, d.Function(space), entries @ exact, exact

    return problem


@pytest.mark.parametrize(("name", "solver", "defaults"), [
    ("cg", d.SolverCG, {"use_default_residual": True}),
    ("gmres", d.SolverGMRES, {
        "max_basis_size": 30, "right_preconditioning": False, "use_default_residual": True,
        "force_re_orthogonalization": False, "batched_mode": False,
        "orthogonalization_strategy": d.SolverGMRES.OrthogonalizationStrategy.delayed_classical_gram_schmidt,
    }),
    ("umfpack", d.SparseDirectUMFPACK, {}),
])
def test_additional_data_compliance(name, solver, defaults):
    data = d.solver_additional_data(name)
    other = d.Dimensions(2).solver_additional_data(name)
    assert type(data) is type(other) is solver.AdditionalData
    assert {key: getattr(data, key) for key in defaults} == defaults
    assert data is not other
    with pytest.raises(AttributeError):
        data.typo = False


def test_restarted_gmres_mutable_options_and_detached_report(sparse_problem):
    matrix, target, rhs, exact = sparse_problem(
        np.array([[8., 1., 0., 1.], [-2., 5., 1., 0.], [1., 0., 6., -1.], [0., 2., 1., 7.]]),
    )
    strategy = d.SolverGMRES.OrthogonalizationStrategy.modified_gram_schmidt
    data = d.SolverGMRES.AdditionalData(
        max_basis_size=2, orthogonalization_strategy=strategy,
        right_preconditioning=True, batched_mode=True,
    )
    solver = d.SolverGMRES(d.SolverControl(100, 1e-12), additional_data=data)
    data.max_basis_size = 3
    solver.additional_data.force_re_orthogonalization = True
    restarted = solver.solve(matrix, target, rhs)
    np.testing.assert_allclose(target.snapshot()[1], exact, rtol=0, atol=4e-13)
    used = restarted.additional_data
    assert used.max_basis_size == 2
    assert used.batched_mode and used.right_preconditioning and used.force_re_orthogonalization
    assert used.orthogonalization_strategy == strategy
    used.max_basis_size = 4
    assert restarted.additional_data.max_basis_size == 2
    solver.additional_data.max_basis_size = 4
    full = solver.solve(matrix, target, rhs)
    assert restarted.iterations > full.iterations == 4
    same = d.solve(matrix, target, rhs, linear_solver="gmres", additional_data=used,
                   rtol=0., atol=1e-12, max_iterations=100)
    assert same.iterations == full.iterations
    shorthand = d.solve(matrix, target, rhs, solver="gmres", max_basis_size=2,
                         rtol=0., atol=1e-12, max_iterations=100)
    assert shorthand.additional_data.max_basis_size == 2
    assert shorthand.iterations == restarted.iterations


def test_jacobi_default_monitor_and_explicit_override(sparse_problem):
    matrix, target, rhs, _ = sparse_problem(np.diag([2., 3., 5., 7.]))
    jacobi = d.PreconditionJacobi()
    jacobi.initialize(matrix)
    solver = d.SolverGMRES(d.SolverControl(10, 1.e-12))
    assert solver.additional_data.use_default_residual
    default = solver.solve(matrix, target, rhs, jacobi)
    assert not default.additional_data.use_default_residual
    solver.additional_data.use_default_residual = True
    assert solver.solve(matrix, target, rhs, jacobi).additional_data.use_default_residual


def test_cg_and_umfpack_report_options_and_preserve_failed_solution(sparse_problem):
    matrix, target, rhs, exact = sparse_problem(np.diag([2., 3., 5., 7.]))
    data = d.SolverCG.AdditionalData(use_default_residual=False)
    cg = d.SolverCG(d.SolverControl(20, 1e-12), additional_data=data)
    data.use_default_residual = True
    report = cg.solve(matrix, target, rhs, preconditioner="identity")
    assert not report.additional_data.use_default_residual
    np.testing.assert_allclose(target.snapshot()[1], exact, rtol=0, atol=2e-13)
    before = target.snapshot()
    with pytest.raises(d.LinearSolveError) as failure:
        d.solve(matrix, target, rhs, solver="cg", additional_data=report.additional_data,
                preconditioner="identity", max_iterations=1, rtol=0., atol=1e-14)
    assert not failure.value.report.additional_data.use_default_residual
    assert target.snapshot()[0] == before[0]
    np.testing.assert_array_equal(target.snapshot()[1], before[1])
    try:
        direct = d.SparseDirectUMFPACK().solve(matrix, target, rhs)
    except d.LinearSolveError as error:
        assert error.report.termination_reason == "backend_unavailable"
        direct = error.report
    assert isinstance(direct.additional_data, d.SparseDirectUMFPACK.AdditionalData)
    assert direct.additional_data is not direct.additional_data


def test_invalid_options_and_duplicate_keyword_are_transactional(sparse_problem):
    matrix, target, rhs, _ = sparse_problem(np.eye(4))
    gmres = d.SolverGMRES.AdditionalData()
    before = target.snapshot()
    with pytest.raises(TypeError, match="selected solver"):
        d.solve(matrix, target, rhs, solver="cg", additional_data=gmres)
    with pytest.raises(TypeError, match="without additional_data"):
        d.solve(matrix, target, rhs, solver="gmres", additional_data=gmres, max_basis_size=2)
    with pytest.raises(TypeError, match="integer"):
        gmres.max_basis_size = False
    gmres.max_basis_size = 0
    with pytest.raises(ValueError, match="max_basis_size"):
        d.solve(matrix, target, rhs, solver="gmres", additional_data=gmres)
    assert target.snapshot()[0] == before[0]
    np.testing.assert_array_equal(target.snapshot()[1], before[1])


def test_equation_and_assembled_system_accept_typed_data(tmp_path):
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)
    space = d.FunctionSpace(mesh, "Q", 1)
    p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    a, L = p * v * ufl.dx, v * ufl.dx
    system = d.assemble_system(a, L, cache_dir=tmp_path)
    output = d.Function(space)
    data = d.SolverCG.AdditionalData(use_default_residual=False)
    raw = d.solve(a == L, output, cache_dir=tmp_path, linear_solver="cg", additional_data=data)
    assembled = d.solve(system, output, solver="cg", additional_data=data)
    assert not raw.additional_data.use_default_residual
    assert not assembled.additional_data.use_default_residual
    np.testing.assert_allclose(output.snapshot()[1], 1., rtol=0, atol=2e-13)


def test_newton_forwards_inner_settings_without_a_single_linear_report(tmp_path):
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)
    space = d.FunctionSpace(mesh, "Q", 1)
    output = d.Function(space)
    v = ufl.TestFunction(space)
    residual = (output * output + output - 2.) * v * ufl.dx
    data = d.SolverGMRES.AdditionalData(max_basis_size=2)
    result = d.solve(residual == 0, output, cache_dir=tmp_path, linear_solver="gmres",
                     nonlinear_solver="newton", additional_data=data)
    assert result.converged and result.linear_solves > 0
    assert result.additional_data is None
    np.testing.assert_allclose(output.snapshot()[1], 1., rtol=0, atol=1e-10)
