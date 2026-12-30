import gc
from itertools import product

import numpy as np
import pytest

import dealii as d


@pytest.fixture
def tria():
    pytest.importorskip("dealii._native")
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [2, 2], (0., 0.), (1., 1.))
    return tria


@pytest.mark.parametrize("kind", ["Q1", "Q2", "vector"])
def test_local_indices_and_field_gather(tria, kind):
    if kind == "Q1":
        V = d.FunctionSpace(tria, "Q", 1)
    else:
        fe = d.FE_Q(2) if kind == "Q2" else d.FESystem(d.FE_Q(1), 2)
        dh = d.DoFHandler(tria)
        dh.distribute_dofs(fe)
        V = d.FunctionSpace(tria, fe, dh)
    u = d.Function(V)
    u.assign(np.arange(V.n_dofs) + 0.25)
    _, snapshot = u.snapshot()
    traversal = V.active_cells()
    cells = {cell.id: cell for cell in traversal}
    assert set(cells) == {cell.id for cell in V.dof_handler.active_cells()}
    assert list(cells) == [cell.id for cell in tria.active_cells()]
    assert [(a.id, b.id) for a in traversal for b in traversal] == list(product(cells, repeat=2))

    for cell in cells.values():
        assert isinstance(cell, d.DoFCell)
        assert isinstance(cell, d.TriangulationCell)
        indices = cell.dof_indices
        assert indices.dtype.kind == "u"
        assert indices.shape == (V.finite_element.n_dofs_per_cell(),)
        gathered = cell.get_dof_values(u)
        np.testing.assert_array_equal(gathered, snapshot[indices])
        gathered[:] = -1
        np.testing.assert_array_equal(cell.get_dof_values(u), snapshot[indices])
        for index, face in enumerate(cell.faces()):
            if not face.at_boundary:
                neighbor = cells[cell.neighbor(index).id]
                assert 0 < np.intersect1d(indices, neighbor.dof_indices).size < indices.size
        indices[:] = 0
        assert np.unique(cell.dof_indices).size == indices.size


def test_redistribution_and_editing(tria):
    V = d.FunctionSpace(tria, "Q", 2)
    field = d.Function(V)
    cell_range = V.active_cells()
    iterator = iter(cell_range)
    cell = next(iterator)
    geometry = cell.triangulation_cell()
    expected_id, center = geometry.id, geometry.center
    with field.edit() as draft:
        draft[:] = 3
        with pytest.raises(RuntimeError, match="being edited"):
            cell.get_dof_values(field)
    assert np.all(cell.get_dof_values(field) == 3)
    field.assign(np.ones(V.n_dofs))
    assert np.all(cell.get_dof_values(field) == 1)
    foreign = d.Function(d.FunctionSpace(tria, "Q", 2))
    assert foreign.function_space.n_dofs == V.n_dofs
    with pytest.raises(ValueError, match="different DoF handlers"):
        cell.get_dof_values(foreign)
    with pytest.raises(TypeError, match="Function"):
        cell.get_dof_values(field.snapshot()[1])

    V.dof_handler.distribute_dofs(V.finite_element)
    for operation in (lambda: cell.id, lambda: cell.dof_indices, lambda: cell.get_dof_values(field),
                      lambda: next(iterator), lambda: iter(cell_range), V.active_cells):
        with pytest.raises(ValueError, match="stale"):
            operation()
    assert geometry.id == expected_id
    assert geometry.center == center
    valid = d.FunctionSpace(tria, V.finite_element, V.dof_handler)
    assert len(list(valid.active_cells())) == len(list(tria.active_cells()))
    tria.refine_global(1)
    with pytest.raises(ValueError, match="stale"):
        _ = geometry.id


def test_inactive_parents_and_retained_handles(tria):
    tria.refine_global(1)
    V = d.FunctionSpace(tria, "Q", 1)
    field = d.Function(V)
    parent = next(cell for cell in V.dof_handler.cells() if cell.has_children)
    assert len(parent.children()) == 4
    with pytest.raises(ValueError, match="active cell"):
        _ = parent.dof_indices
    with pytest.raises(ValueError, match="active cell"):
        parent.get_dof_values(field)

    retained = next(iter(V.active_cells()))
    identity = retained.id
    del parent, V, tria, field
    gc.collect()
    assert retained.id == identity
    assert retained.dof_indices.shape == (4,)


def test_triangle_dof_counts_and_field_gather():
    pytest.importorskip("dealii._native")
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(tria, [1, 1], (0., 0.), (1., 1.))
    space = d.FunctionSpace(tria, "P", 2)
    field = d.Function(space)
    values = np.arange(space.n_dofs) + 0.25
    field.assign(values)
    for cell in space.active_cells():
        assert cell.dof_indices.shape == (6,)
        assert len(cell.vertices) == 3
        np.testing.assert_array_equal(cell.get_dof_values(field), values[cell.dof_indices])
