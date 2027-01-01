"""Check independent storage, traversal and lifetimes of level DoF layouts."""

import numpy as np
import pytest

import dealii as d

pytest.importorskip("dealii._native")


def disk(api, refinements=2):
    tria = api.Triangulation()
    api.GridGenerator.hyper_ball(tria)
    tria.refine_global(refinements)
    return tria, api.FunctionSpace(tria, "Q", 1)


@pytest.mark.parametrize("api", [d, d.Dimensions(2)])
def test_level_and_active_dof_layouts_are_independent(api):
    tria, space = disk(api)
    handler = space.dof_handler
    field = api.Function(space)
    field.assign(np.arange(89, dtype=float))
    active = next(iter(handler.active_cells()))
    before = active.dof_indices
    active_generation = handler.layout_generation
    assert tria.n_active_cells() == 80
    assert tria.n_levels() == 3
    assert handler.n_dofs() == space.n_dofs == 89
    with pytest.raises(ValueError, match="distribute_mg_dofs"):
        space.levels()

    handler.distribute_mg_dofs()
    assert handler.layout_generation == active_generation
    assert handler.n_dofs() == space.n_dofs == 89
    np.testing.assert_array_equal(active.dof_indices, before)
    np.testing.assert_array_equal(active.get_dof_values(field), before)

    levels = space.levels()
    assert [level.level for level in levels] == [0, 1, 2]
    assert [level.n_dofs() for level in levels] == [8, 25, 89]
    assert [handler.n_dofs(level) for level in range(3)] == [8, 25, 89]
    assert [len(list(level.cells())) for level in levels] == [5, 20, 80]
    for level in levels:
        cells = level.cells()
        by_handler = handler.cells(level.level)
        assert [cell.id for cell in cells] == [cell.id for cell in by_handler]
        numbers = set()
        for cell, same_cell in zip(cells, cells, strict=True):
            assert isinstance(cell, api.DoFLevelCell)
            assert not isinstance(cell, api.DoFCell)
            assert cell.level == same_cell.level == level.level
            assert cell.id == same_cell.id
            assert len(cell.vertices) == 4
            np.testing.assert_array_equal(cell.dof_indices, cell.get_mg_dof_indices())
            numbers.update(cell.dof_indices)
        assert numbers == set(range(level.n_dofs()))

    assert len(list(handler.cells())) == 105
    ordinary_parent = next(iter(handler.cells()))
    parent = next(iter(levels[0].cells()))
    assert parent.has_children and parent.id == ordinary_parent.id
    with pytest.raises(ValueError, match="active cell"):
        _ = ordinary_parent.dof_indices

    evaluation = api.FEValues(space, api.QGauss(2))
    evaluation.reinit(parent)
    assert evaluation.shape_gradients.shape == (4, 4, 2)
    np.testing.assert_allclose(evaluation.shape_gradients.sum(axis=1), 0., atol=1e-14)
    assert evaluation.JxW.sum() == pytest.approx(parent.measure, abs=1e-13)
    with pytest.raises(ValueError, match="active Function"):
        evaluation.get_function_values(field)
    geometry = api.FEValues(tria.get_default_mapping(), api.QGauss(2))
    geometry.reinit(parent)
    np.testing.assert_allclose(geometry.JxW, evaluation.JxW, atol=1e-14, rtol=0.)
    evaluation.reinit(active)
    assert evaluation.get_function_gradients(field).shape == (4, 2)


def test_level_views_and_evaluation_fail_after_redistribution_or_adaptation():
    tria, space = disk(d, refinements=1)
    handler = space.dof_handler
    handler.distribute_mg_dofs()
    level = space.levels()[0]
    cells = level.cells()
    cursor = iter(cells)
    parent = next(cursor)
    evaluation = d.FEValues(space, d.QGauss(2))
    evaluation.reinit(parent)
    geometry = parent.triangulation_cell()

    handler.distribute_mg_dofs()
    for operation in (level.n_dofs, level.cells, lambda: level.level, lambda: iter(cells),
                      lambda: next(cursor), lambda: parent.vertices, lambda: parent.dof_indices,
                      lambda: evaluation.JxW):
        with pytest.raises(ValueError, match="stale"):
            operation()
    assert len(geometry.vertices) == 4
    level = space.levels()[0]
    cells = level.cells()
    cursor = iter(cells)
    parent = next(cursor)
    evaluation.reinit(parent)
    tria.refine_global(1)
    for operation in (level.n_dofs, lambda: iter(cells), lambda: next(cursor),
                      lambda: parent.vertices, lambda: evaluation.JxW):
        with pytest.raises(ValueError, match="stale|mesh changed"):
            operation()


def test_level_preconditions_and_handler_identity():
    tria, space = disk(d, refinements=0)
    handler = space.dof_handler
    with pytest.raises(ValueError, match="distribute_mg_dofs"):
        handler.n_dofs(0)
    with pytest.raises(ValueError, match="distribute_mg_dofs"):
        handler.cells(0)
    handler.distribute_mg_dofs()
    for operation in (handler.n_dofs, handler.cells):
        for invalid in (-1, 1, 2**64):
            with pytest.raises(IndexError, match="out of range"):
                operation(invalid)
        for invalid in (False, 1.5, "0"):
            with pytest.raises(TypeError, match="integer"):
                operation(invalid)

    parent = next(iter(handler.cells(0)))
    other = d.FunctionSpace(tria, "Q", 1)
    with pytest.raises(ValueError, match="different DoF handler"):
        d.FEValues(other, d.QGauss(2)).reinit(parent)
    with pytest.raises(ValueError, match="volume FEValues"):
        d.FEFaceValues(space, d.QGauss(2)).reinit(parent, 0)
    with pytest.raises(ValueError, match=r"scalar FE_Q\(1\)"):
        d.FunctionSpace(tria, "Q", 2).dof_handler.distribute_mg_dofs()

    handler.distribute_dofs(space.finite_element)
    with pytest.raises(ValueError, match="distribute_mg_dofs"):
        handler.cells(0)
    handler.distribute_mg_dofs()
    with pytest.raises(ValueError, match="stale"):
        parent.get_mg_dof_indices()
