"""Check public flux patterns and explicit directed matrix insertion."""

from itertools import product

import numpy as np
import pytest
import ufl

import dealii as d

pytest.importorskip("dealii._native")


def strip(cells, *, refine_left=False):
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [cells, 1], (0., 0.), (float(cells), 1.))
    if refine_left:
        next(cell for cell in tria.active_cells() if cell.center[0] < 1.).set_refine_flag()
        tria.execute_coarsening_and_refinement()
    return d.FunctionSpace(tria, "DG", 1)


def edges(pattern):
    rows, columns = pattern.shape
    return {(i, j) for i in range(rows) for j in range(columns) if pattern.exists(i, j)}


def test_manual_flux_insertion_for_both_upwind_directions():
    api = d.Dimensions(2, 2)
    space = strip(2)
    dh = space.dof_handler
    left, right = sorted(space.active_cells(), key=lambda cell: cell.center[0])
    flux = api.DoFTools.make_flux_sparsity_pattern(dh)
    cell_only = d.DoFTools.make_sparsity_pattern(dh)
    expected = set(product(range(space.n_dofs), repeat=2))
    dynamic = api.DynamicSparsityPattern(*flux.shape)
    assert d.DoFTools.make_flux_sparsity_pattern(dh, dynamic) is None
    copied = api.SparsityPattern()
    copied.copy_from(dynamic)
    assert edges(dynamic) == edges(copied) == edges(flux) == expected

    for velocity in (1., -1.):
        source, destination = (left, right) if velocity > 0 else (right, left)
        rows, columns = destination.dof_indices, source.dof_indices
        matrix = d.SparseMatrix(copied)
        matrix.add(rows, columns, -abs(velocity) * np.eye(len(rows)))
        for row, column in zip(rows, columns, strict=True):
            assert matrix.el(int(row), int(column)) == -abs(velocity)
            assert matrix.el(int(column), int(row)) == 0.
        with pytest.raises(ValueError, match="outside the matrix sparsity pattern"):
            d.SparseMatrix(cell_only).add(int(rows[0]), int(columns[0]), -abs(velocity))


def test_hanging_flux_pattern_tracks_renumbering_and_keeps_old_storage():
    space = strip(2, refine_left=True)
    dh = space.dof_handler
    cells = tuple(space.active_cells())
    coarse, = [cell for cell in cells if cell.center[0] > 1.]
    adjacent = [cell for cell in cells if 0.5 < cell.center[0] < 1.]
    distant = [cell for cell in cells if cell.center[0] < 0.5]
    assert len(adjacent) == len(distant) == 2

    pattern = d.DoFTools.make_flux_sparsity_pattern(dh)
    initial = edges(pattern)
    for fine in adjacent:
        assert set(product(coarse.dof_indices, fine.dof_indices)) <= initial
        assert set(product(fine.dof_indices, coarse.dof_indices)) <= initial
    for fine in distant:
        assert initial.isdisjoint(product(coarse.dof_indices, fine.dof_indices))

    matrix = d.SparseMatrix(pattern)
    dynamic = d.DynamicSparsityPattern(*pattern.shape)
    d.DoFTools.make_flux_sparsity_pattern(dh, dynamic)
    constraints = d.AffineConstraints(dh)
    constraints.close()
    permutation = d.DoFRenumbering.Cuthill_McKee(dh).tolist()
    with pytest.raises(ValueError, match="stale"):
        matrix.add(0, 0, 1.)
    with pytest.raises(ValueError, match="stale"):
        d.DoFTools.make_flux_sparsity_pattern(dh, dynamic, constraints)
    assert edges(dynamic) == initial

    expected = {(permutation[i], permutation[j]) for i, j in initial}
    d.DoFTools.make_flux_sparsity_pattern(dh, dynamic)
    assert edges(dynamic) == edges(d.DoFTools.make_flux_sparsity_pattern(dh)) == expected
    assert edges(pattern) == initial


def test_flux_pattern_follows_nontrivial_cuthill_mckee_permutation():
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [2, 3], (0., 0.), (1., 1.))
    space = d.FunctionSpace(tria, "Q", 2)
    dh = space.dof_handler
    size = dh.n_dofs()
    initial = edges(d.DoFTools.make_flux_sparsity_pattern(dh))
    permutation = d.DoFRenumbering.Cuthill_McKee(dh).tolist()
    assert permutation != list(range(size))
    expected = {(permutation[i], permutation[j]) for i, j in initial}
    assert edges(d.DoFTools.make_flux_sparsity_pattern(dh)) == expected


def test_flux_constraints_expand_cross_cell_couplings():
    space = strip(4)
    dh = space.dof_handler
    left, middle, _, far = sorted(space.active_cells(), key=lambda cell: cell.center[0])
    row, dependent, master = (int(cell.dof_indices[0]) for cell in (left, middle, far))
    raw = d.DoFTools.make_flux_sparsity_pattern(dh)
    assert raw.exists(row, dependent) and not raw.exists(row, master)

    constraints = d.AffineConstraints(dh)
    constraints.add_constraint(dependent, [(master, 1.)])
    dynamic = d.DynamicSparsityPattern(*raw.shape)
    with pytest.raises(ValueError, match="close"):
        d.DoFTools.make_flux_sparsity_pattern(dh, dynamic, constraints)
    assert dynamic.n_nonzero_elements() == 0
    constraints.close()

    for keep in (False, True):
        compressed = d.DoFTools.make_flux_sparsity_pattern(
            dh, constraints=constraints, keep_constrained_dofs=keep,
        )
        assert compressed.exists(row, master) and compressed.exists(master, row)
        assert compressed.exists(dependent, dependent)
        assert compressed.exists(row, dependent) == keep

    foreign = d.AffineConstraints(strip(4).dof_handler)
    foreign.close()
    with pytest.raises(ValueError, match="another DoF handler"):
        d.DoFTools.make_flux_sparsity_pattern(dh, dynamic, foreign)
    assert dynamic.n_nonzero_elements() == 0


def test_flux_validation_preserves_existing_dynamic_snapshot():
    space = strip(2)
    dh = space.dof_handler
    dynamic = d.DynamicSparsityPattern(space.n_dofs, space.n_dofs)
    wrong = d.DynamicSparsityPattern(space.n_dofs, space.n_dofs + 1)
    with pytest.raises(ValueError, match="shape must match"):
        d.DoFTools.make_flux_sparsity_pattern(dh, wrong)
    with pytest.raises(TypeError, match="DoFHandler"):
        d.DoFTools.make_flux_sparsity_pattern(space)
    assert wrong.n_nonzero_elements() == 0

    d.DoFTools.make_flux_sparsity_pattern(dh, dynamic)
    snapshot = edges(dynamic)
    dh.triangulation.refine_global(1)
    with pytest.raises(ValueError, match="mesh changed after distribution"):
        d.DoFTools.make_flux_sparsity_pattern(dh, dynamic)
    assert edges(dynamic) == snapshot


def test_flux_csr_is_canonical():
    pytest.importorskip("scipy.sparse")
    space = strip(2)
    flux = d.DoFTools.make_flux_sparsity_pattern(space.dof_handler)
    csr = flux.to_csr()
    size = space.n_dofs
    assert csr.has_canonical_format
    np.testing.assert_array_equal(csr.indices, np.tile(np.arange(size), size))
    np.testing.assert_array_equal(csr.indptr, size * np.arange(size + 1))
    np.testing.assert_array_equal(csr.data, np.ones(size**2, dtype=bool))


@pytest.mark.parametrize("with_exterior", [False, True])
def test_cell_and_exterior_operators_keep_cell_sparsity(with_exterior, tmp_path):
    pytest.importorskip("scipy.sparse")
    space = strip(2)
    trial, test = ufl.TrialFunction(space), ufl.TestFunction(space)
    operator = trial * test * ufl.dx
    if with_exterior:
        operator += trial * test * ufl.ds
    cell_pattern = d.DoFTools.make_sparsity_pattern(space.dof_handler).to_csr()
    matrices = (
        d.assemble(operator, cache_dir=tmp_path),
        d.assemble_system(operator, test * ufl.dx, cache_dir=tmp_path).matrix,
    )
    for matrix in matrices:
        graph = matrix.to_csr()
        np.testing.assert_array_equal(graph.indices, cell_pattern.indices)
        np.testing.assert_array_equal(graph.indptr, cell_pattern.indptr)
