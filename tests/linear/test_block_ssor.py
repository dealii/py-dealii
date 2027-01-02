"""BlockSSOR native setup, raw and DG solve paths, and stale ownership."""

import gc

import dealii as d
import numpy as np
import pytest
import ufl

pytest.importorskip("dealii._native")


def make_raw_matrix():
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)
    space = d.FunctionSpace(mesh, "Q", 1)
    dense = np.array([[8., 1., 0., 1.], [-2., 5., 1., 0.], [1., 0., 6., 0.], [0., 2., 0., 7.]])
    matrix = d.SparseMatrix(d.DoFTools.make_sparsity_pattern(space.dof_handler))
    for i, j in zip(*dense.nonzero(), strict=True):
        matrix.add(int(i), int(j), dense[i, j])
    return space, matrix, dense


@pytest.mark.parametrize("inversion", ["gauss_jordan", "householder", "svd"])
@pytest.mark.parametrize("invert_diagonal", [True, False])
def test_native_block_action_on_raw_sparse_blocks(inversion, invert_diagonal):
    _, matrix, dense = make_raw_matrix()
    prec = d.PreconditionBlockSSOR()
    with pytest.raises(ValueError, match="requires explicit block_size"):
        prec.initialize(matrix)
    data = prec.AdditionalData(block_size=2, invert_diagonal=invert_diagonal)
    data.inversion = getattr(prec.Inversion, inversion)
    data.relaxation = 0.8
    prec.initialize(matrix, additional_data=data)
    data.relaxation = 1.0
    assert prec.additional_data.relaxation == 0.8
    rhs = np.arange(1., 5.)
    lower = np.block([[dense[:2, :2], np.zeros((2, 2))], [0.8 * dense[2:, :2], dense[2:, 2:]]])
    upper = np.block([[dense[:2, :2], 0.8 * dense[:2, 2:]], [np.zeros((2, 2)), dense[2:, 2:]]])
    diagonal = np.block([[dense[:2, :2], np.zeros((2, 2))], [np.zeros((2, 2)), dense[2:, 2:]]])
    expected = 0.8 * (2 - 0.8) * np.linalg.solve(upper, diagonal @ np.linalg.solve(lower, rhs))
    np.testing.assert_allclose(prec.vmult(rhs), expected, atol=1e-14, rtol=0.)
    with pytest.raises(ValueError, match="matching the matrix size"):
        prec.vmult(rhs[:2])


def test_raw_keyword_and_typed_solver_paths_share_checked_residual():
    space, matrix, dense = make_raw_matrix()
    solution = d.Function(space)
    exact = np.array([3., 1., -2., 4.])
    rhs = dense @ exact
    prec = d.PreconditionBlockSSOR()
    prec.initialize(matrix, block_size=2, relaxation=0.8)
    gmres = d.SolverGMRES(d.SolverControl(1000, 1e-10),
                          additional_data=d.SolverGMRES.AdditionalData(max_basis_size=100,
                                                                     use_default_residual=False))
    reports = (
        d.solve(matrix, solution, rhs, solver="gmres", preconditioner="block_ssor", block_size=2,
                omega=0.8, max_basis_size=100, rtol=0., atol=1e-10, max_iterations=1000),
        gmres.solve(matrix, solution, rhs, prec),
        d.solve(matrix, solution, rhs, solver="gmres", preconditioner="block_ssor",
                preconditioner_additional_data=prec.additional_data, rtol=0., atol=1e-10),
    )
    np.testing.assert_allclose(solution.snapshot()[1], exact, rtol=0, atol=1e-12)
    for report in reports:
        assert report.converged
        assert report.preconditioner_additional_data.block_size == 2
        assert report.preconditioner_additional_data.relaxation == 0.8
        assert report.additional_data.max_basis_size > 0
        assert report.algebraic_residual_norm <= report.residual_tolerance == 1e-10
        assert report.monitored_residual_norm <= report.residual_tolerance
    copied = reports[0].preconditioner_additional_data
    copied.block_size = 1
    assert reports[0].preconditioner_additional_data.block_size == 2
    revision, values = solution.snapshot()
    monitor = d.SolverGMRES.AdditionalData(use_default_residual=True)
    with pytest.raises(d.LinearSolveError) as failed:
        d.solve(matrix, solution, rhs, solver="gmres", preconditioner="block_ssor", block_size=2,
                max_iterations=1, rtol=0., atol=1e-14, additional_data=monitor)
    failure = failed.value.report
    assert failure.preconditioner_additional_data.block_size == 2
    assert failure.additional_data.use_default_residual
    assert failure.termination_reason == "iteration_limit"
    assert failure.monitored_residual_norm != pytest.approx(failure.algebraic_residual_norm)
    assert solution.snapshot()[0] == revision
    np.testing.assert_array_equal(solution.snapshot()[1], values)


def test_dg_inferred_size_matches_explicit_through_assembled_and_equation(tmp_path):
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [2, 1], (0., 0.), (2., 1.))
    space = d.FunctionSpace(mesh, "DGQ", 1)
    u, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    a = (u * v + 0.1 * u.dx(0) * v) * ufl.dx
    L = v * ufl.dx
    system = d.assemble_system(a, L, cache_dir=tmp_path)
    inferred = d.PreconditionBlockSSOR()
    inferred.initialize(system.matrix)
    assert inferred.additional_data.block_size == 4
    explicit = d.PreconditionBlockSSOR()
    explicit.initialize(system.matrix, block_size=4)
    np.testing.assert_array_equal(inferred.vmult(system.rhs), explicit.vmult(system.rhs))

    f = d.Function(space)
    reports = (
        d.solve(system, f, solver="gmres", preconditioner="block_ssor"),
        d.solve(a == L, f, solver="gmres", preconditioner="block_ssor", cache_dir=tmp_path),
    )
    for report in reports:
        assert report.preconditioner_additional_data.block_size == 4
        assert report.algebraic_residual_norm <= report.residual_tolerance
    np.testing.assert_allclose(f.snapshot()[1], 1., rtol=0, atol=1e-12)

    d.DoFRenumbering.Cuthill_McKee(space.dof_handler)
    with pytest.raises(ValueError, match="stale"):
        inferred.vmult(system.rhs)


def test_block_setup_tracks_all_diagonal_block_entries_and_retains_owner():
    space, matrix, dense = make_raw_matrix()
    assert d.Dimensions(2).PreconditionBlockSSOR is d.PreconditionBlockSSOR
    prec = d.PreconditionBlockSSOR()
    with pytest.raises(TypeError):
        prec.AdditionalData()
    with pytest.raises(TypeError, match="block_size"):
        prec.AdditionalData(True)
    with pytest.raises(ValueError, match="dividing block_size"):
        prec.initialize(matrix, block_size=3)
    with pytest.raises(ValueError, match="relaxation"):
        prec.initialize(matrix, block_size=2, relaxation=np.nan)
    data = prec.AdditionalData(2, same_diagonal=True)
    with pytest.raises(ValueError, match="identical"):
        prec.initialize(matrix, additional_data=data)
    prec.initialize(matrix, block_size=2)
    before = prec.vmult(np.ones(4))
    matrix.add(0, 3, 0.3)
    assert not np.array_equal(before, prec.vmult(np.ones(4)))
    matrix.add(0, 1, 0.25)
    with pytest.raises(ValueError, match="diagonal blocks changed"):
        prec.vmult(np.ones(4))
    with pytest.raises(ValueError, match="diagonal blocks changed"):
        d.SolverGMRES(d.SolverControl(20, 1e-12)).solve(matrix, d.Function(space), dense @ np.ones(4), prec)
    prec.initialize(matrix, block_size=2)
    after = prec.vmult(np.ones(4))
    del matrix
    gc.collect()
    np.testing.assert_array_equal(after, prec.vmult(np.ones(4)))


def test_singular_block_rejected_before_native_inversion():
    _, matrix, _ = make_raw_matrix()
    matrix.add(0, 0, -8.)
    matrix.add(0, 1, -1.)
    with pytest.raises(ValueError, match="nonsingular"):
        d.PreconditionBlockSSOR().initialize(matrix, block_size=2)


def test_unassociated_matrix_requires_and_accepts_explicit_block_size():
    space, _, _ = make_raw_matrix()
    pattern = d.SparsityPattern()
    pattern.copy_from(d.DynamicSparsityPattern(4, 4))
    matrix = d.SparseMatrix(pattern)
    for i in range(4):
        matrix.add(i, i, 2.)
    f = d.Function(space)
    rhs = np.arange(2., 10., 2.)
    with pytest.raises(ValueError, match="explicit block_size.*unassociated"):
        d.solve(matrix, f, rhs, solver="gmres", preconditioner="block_ssor")
    assert d.solve(matrix, f, rhs, solver="gmres", preconditioner="block_ssor", block_size=2).converged
    np.testing.assert_allclose(f.snapshot()[1], rhs / 2., rtol=0., atol=1e-14)


def test_block_ssor_report_retains_residual_history():
    space, matrix, dense = make_raw_matrix()
    solution = d.Function(space)
    exact = np.array([3., 1., -2., 4.])
    preconditioner = d.PreconditionBlockSSOR()
    preconditioner.initialize(matrix, block_size=2)
    control = d.SolverControl(100, 1e-10, record_residual_history=True)
    report = d.SolverGMRES(control).solve(matrix, solution, dense @ exact, preconditioner)
    assert report.converged
    assert report.preconditioner_additional_data.block_size == 2
    assert len(report.residual_history) > 1
    assert report.residual_history[-1] == pytest.approx(report.monitored_residual_norm)
    np.testing.assert_allclose(solution.snapshot()[1], exact, rtol=0., atol=1e-10)
