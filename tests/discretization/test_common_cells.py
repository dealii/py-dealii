"""Common-mesh pairs and active integration regions on related deal.II grids."""

import numpy as np
import pytest

import dealii as d

pytest.importorskip("dealii._native")


def rectangle(api=d):
    grid = api.Triangulation()
    dim = grid.dim
    api.GridGenerator.subdivided_hyper_rectangle(
        grid, [2] + [1] * (dim - 1), [0.] * dim, [2.] + [1.] * (dim - 1),
    )
    return grid


def signatures(pairs):
    return {(first.id, second.id) for first, second in pairs}


def test_native_common_cells_retain_inactive_parents():
    mesh = rectangle()
    other = mesh.copy()
    equal = list(d.GridTools.get_finest_common_cells(mesh, other))
    assert len(equal) == 2
    assert all(first.id == second.id and not second.has_children for first, second in equal)

    other.refine_global(3)
    raw = list(d.GridTools.get_finest_common_cells(mesh, other))
    assert len(raw) == 2
    assert all(not first.has_children and second.has_children for first, second in raw)
    first, second = d.FunctionSpace(mesh, "Q", 1), d.FunctionSpace(other, "Q", 1)
    assert signatures(d.GridTools.get_finest_common_cells(first.dof_handler, second.dof_handler)) == signatures(raw)

    active = list(d.common_cells(first, second))
    assert len(active) == other.n_active_cells()
    assert len({fine.id for _, fine in active}) == len(active)
    assert len({coarse.id for coarse, _ in active}) == mesh.n_active_cells()
    assert all(not a.has_children and not b.has_children for a, b in active)
    assert sum(fine.measure for _, fine in active) == pytest.approx(2., abs=1e-14)
    assert signatures(d.common_cells(second, first)) == {(b.id, a.id) for a, b in active}


def test_alternating_refinement_uses_both_integration_sides():
    first = rectangle()
    second = first.copy()
    for mesh, x in ((first, .5), (second, 1.5)):
        cell = min(mesh.active_cells(), key=lambda candidate: abs(candidate.center[0] - x))
        cell.set_refine_flag()
        mesh.prepare_coarsening_and_refinement()
        mesh.execute_coarsening_and_refinement()
    assert len(list(d.GridTools.get_finest_common_cells(first, second))) == 2
    left, right = d.FunctionSpace(first, "Q", 1), d.FunctionSpace(second, "Q", 1)
    active = list(d.common_cells(left, right, first_mapping=d.MappingQ(1)))
    assert len(active) == 8
    fine = [a if a.level > b.level else b for a, b in active]
    assert len({cell.id for cell in fine}) == 8
    assert sum(cell.measure for cell in fine) == pytest.approx(2., abs=1e-14)
    assert {a.level > b.level for a, b in active} == {True, False}


def test_native_cursor_validates_both_owners_and_dof_revisions():
    first = rectangle()
    second = first.copy()
    first_space = d.FunctionSpace(first, "Q", 1)
    second_space = d.FunctionSpace(second, "Q", 1)
    cursor = iter(d.common_cells(first_space, second_space))
    left, right = next(cursor)
    assert left.id == right.id
    d.DoFRenumbering.Cuthill_McKee(second_space.dof_handler)
    with pytest.raises(ValueError, match="stale"):
        next(cursor)
    with pytest.raises(ValueError, match="stale"):
        _ = right.dof_indices

    cursor = d.GridTools.get_finest_common_cells(first, second)
    first.refine_global(1)
    with pytest.raises(ValueError, match="stale"):
        next(cursor)

    cursor = d.GridTools.get_finest_common_cells(first, second)
    with second.edit_vertices() as points:
        points[:, 0] += .1
    with pytest.raises(ValueError, match="geometry changed"):
        next(cursor)

    retained = rectangle()
    cursor = d.GridTools.get_finest_common_cells(retained, retained.copy())
    del retained
    assert len(list(cursor)) == 2


def test_reject_same_bounds_wrong_coarse_grid_and_moved_fine_geometry():
    first = rectangle()
    incompatible = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(incompatible, [1, 2], [0., 0.], [2., 1.])
    with pytest.raises(ValueError, match="same coarse grid"):
        d.GridTools.get_finest_common_cells(first, incompatible)
    with pytest.raises(ValueError, match="degree-one"):
        d.GridTools.get_finest_common_cells(first, first, second_mapping=d.MappingQ(2))
    with pytest.raises(TypeError, match="two triangulations or two DoFHandlers"):
        d.GridTools.get_finest_common_cells(first, d.DoFHandler(first))

    fine = first.copy()
    fine.refine_global(1)
    with fine.edit_vertices() as points:
        midpoint = np.all(np.isclose(points, [.5, .5]), axis=1)
        assert midpoint.sum() == 1
        points[midpoint, 0] += .1
    with pytest.raises(ValueError, match="mapped Q1 geometry"):
        d.GridTools.get_finest_common_cells(first, fine)


def test_volume_dimensions_expose_common_cells():
    api = d.Dimensions(3)
    first, second = rectangle(api), rectangle(api)
    second.refine_global(1)
    assert len(list(api.GridTools.get_finest_common_cells(first, second))) == 2
    left, right = api.FunctionSpace(first, "Q", 1), api.FunctionSpace(second, "Q", 1)
    active = list(api.common_cells(left, right))
    assert len(active) == 16
    assert sum(b.measure for _, b in active) == pytest.approx(2., abs=1e-14)
