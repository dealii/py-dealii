"""Exercise the installed serial multigrid components and their ownership."""

import gc

import numpy as np
import pytest

import dealii as d

pytest.importorskip("dealii._native")


def make_matrix(coefficients):
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)
    space = d.FunctionSpace(mesh, "Q", 1)
    pattern = d.DoFTools.make_sparsity_pattern(space.dof_handler)
    matrix = d.SparseMatrix(pattern)
    indices = np.arange(space.n_dofs)
    matrix.add(indices, indices, coefficients)
    return matrix


A = np.array([[4., 1., -1., 0.], [2., 5., 1., 0.], [0., 2., 6., 1.], [0., 0., -1., 4.]])
RHS = np.array([2., -1., 3., 1.])


def test_coarse_solve_snapshots_values_and_does_not_need_the_matrix_owner():
    owner = make_matrix(A)
    coarse = d.MGCoarseGridHouseholder(owner)
    result = coarse.solve(RHS, level=4)
    np.testing.assert_allclose(A @ result, RHS, rtol=0, atol=1e-13)
    owner.add(0, 0, 1.)
    np.testing.assert_allclose(coarse.solve(RHS), result, rtol=0, atol=1e-13)
    coarse.initialize(owner)
    changed = coarse.solve(RHS)
    assert not np.allclose(changed, result)
    del owner
    gc.collect()
    np.testing.assert_allclose(coarse.solve(RHS), changed, rtol=0, atol=1e-13)


def test_sor_level_range_live_matrix_and_effective_settings():
    first = make_matrix(A)
    second = make_matrix(2. * A)
    data = d.MGSmootherRelaxation.AdditionalData(relaxation=1.2)
    smoother = d.MGSmootherRelaxation({3: second, 2: first}, additional_data=data)
    result = smoother.apply(2, RHS)
    expected = np.linalg.solve(np.diag(np.diag(A)) / 1.2 + np.tril(A, -1), RHS)
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-13)
    np.testing.assert_allclose(smoother.apply(3, RHS), result / 2., rtol=0, atol=1e-13)
    assert (smoother.min_level, smoother.max_level) == (2, 3)
    data.relaxation = .6
    settings = smoother.additional_data
    settings.relaxation = .9
    assert smoother.additional_data.relaxation == 1.2
    other = d.MGSmootherRelaxation([first], additional_data=data)
    assert other.additional_data.relaxation == .6

    initial = np.array([.3, -.7, .4, .2])
    saved = initial.copy()
    forward = smoother.smooth(2, initial, RHS)
    np.testing.assert_array_equal(initial, saved)
    smoother.transpose = True
    assert not np.allclose(smoother.smooth(2, initial, RHS), forward)
    smoother.steps = 2
    smoother.symmetric = True
    assert (smoother.steps, smoother.symmetric, smoother.transpose) == (2, True, True)
    first.add(0, 0, 1.)
    assert not np.allclose(smoother.apply(2, RHS), result)
    expected_after_delete = smoother.apply(3, RHS)
    del first, second
    gc.collect()
    np.testing.assert_array_equal(smoother.apply(3, RHS), expected_after_delete)


def test_validation_and_reinitialization_preserve_working_components():
    matrix = make_matrix(A)
    smoother = d.MGSmootherRelaxation()
    coarse = d.MGCoarseGridHouseholder()
    with pytest.raises(ValueError, match="initialize"):
        smoother.apply(0, RHS)
    with pytest.raises(ValueError, match="initialize"):
        coarse.solve(RHS)
    with pytest.raises(ValueError, match="contiguous"):
        smoother.initialize({2: matrix, 4: matrix})
    with pytest.raises(ValueError, match="smoother"):
        d.MGSmootherRelaxation([matrix], smoother="jacobi")
    with pytest.raises(ValueError, match="steps"):
        d.MGSmootherRelaxation([matrix], steps=True)
    coarse.initialize(matrix)
    smoother.initialize([matrix])
    rectangular = d.SparsityPattern()
    rectangular.copy_from(d.DynamicSparsityPattern(2, 3))
    with pytest.raises(ValueError, match="square"):
        coarse.initialize(d.SparseMatrix(rectangular))
    assert np.isfinite(coarse.solve(RHS)).all()
    with pytest.raises(ValueError, match="diagonal"):
        smoother.initialize([make_matrix(np.zeros_like(A))])
    with pytest.raises(ValueError, match="relaxation"):
        smoother.initialize([matrix], additional_data=smoother.AdditionalData(3.))
    assert np.isfinite(smoother.apply(0, RHS)).all()
    with pytest.raises(ValueError, match="range"):
        smoother.apply(1, RHS)
    with pytest.raises(ValueError, match="length"):
        coarse.solve([1., 2.])
    with pytest.raises(ValueError, match="length"):
        smoother.smooth(0, [1., 2.], RHS)
    with pytest.raises(ValueError, match="finite"):
        smoother.apply(0, [1., 2., np.nan, 0.])


def test_live_smoother_rejects_stale_dof_layouts():
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)
    space = d.FunctionSpace(mesh, "Q", 1)
    matrix = d.SparseMatrix(d.DoFTools.make_sparsity_pattern(space.dof_handler))
    for row in range(space.n_dofs):
        matrix.add(row, row, 2.)
    rhs = np.ones(space.n_dofs)
    smoother = d.MGSmootherRelaxation([matrix])
    coarse = d.MGCoarseGridHouseholder(matrix)
    mesh.refine_global(1)
    with pytest.raises(ValueError, match="stale|changed"):
        smoother.apply(0, rhs)
    with pytest.raises(ValueError, match="stale|changed"):
        coarse.initialize(matrix)
    np.testing.assert_allclose(coarse.solve(rhs), rhs / 2., atol=1e-13, rtol=0)
