"""Exercise the public hexahedral cell, evaluator and builder bindings."""

import gc

import numpy as np
import pytest

import dealii as d

pytest.importorskip("dealii._native")


def cube(s, *, refine=1):
    tria = s.Triangulation()
    s.GridGenerator.hyper_cube(tria)
    tria.refine_global(refine)
    return tria, s.FunctionSpace(tria, "Q", 1)


def test_hexahedral_geometry_local_data_and_snapshot_lifetime():
    s = d.Dimensions(3)
    tria, V = cube(s)
    cells = tria.cells()
    active = tuple(tria.active_cells())
    parent, *descendants = cells
    assert isinstance(parent, s.TriangulationCell)
    assert len(active) == len(descendants) == 8
    assert parent.level == 0 and parent.has_children and parent.measure == 1.
    assert sorted(child.id for child in parent.children()) == sorted(c.id for c in active)
    assert [cell.id for cell in cells] == [parent.id, *(cell.id for cell in descendants)]
    assert set(cell.active_cell_index for cell in active) == set(range(8))
    assert np.asarray(parent.vertices).shape == (8, 3)
    assert parent.center == [0.5, 0.5, 0.5]
    assert parent.diameter == pytest.approx(np.sqrt(3.))
    with pytest.raises(ValueError, match="active cell"):
        _ = parent.active_cell_index

    dofs = V.dof_handler.cells()
    dof_parent = next(iter(dofs))
    assert dof_parent.id == parent.id
    with pytest.raises(ValueError, match="active cell"):
        _ = dof_parent.dof_indices
    cell, other, *_ = V.active_cells()
    assert isinstance(cell, s.DoFCell) and isinstance(cell, s.TriangulationCell)
    assert (cell.dim, cell.spacedim) == (3, 3)
    assert cell.triangulation_cell().id == cell.id == active[0].id
    points = s.DoFTools.map_dofs_to_support_points(V.dof_handler)
    indices = cell.dof_indices
    np.testing.assert_array_equal(points[indices], cell.vertices)

    gradient = np.array([2., 3., 5.])
    u = s.Function(V)
    u.assign(1. + points @ gradient)
    np.testing.assert_array_equal(cell.get_dof_values(u), 1. + points[indices] @ gradient)
    fe = s.FEValues(V, s.QGauss(2))
    with pytest.raises(ValueError, match="active cell"):
        fe.reinit(parent)
    with pytest.raises(RuntimeError, match="reinit"):
        _ = fe.JxW
    fe.reinit(cell)
    weights, locations, values, gradients = fe.JxW, fe.quadrature_points, fe.shape_values, fe.shape_gradients
    assert weights.shape == (8,) and weights.sum() == pytest.approx(cell.measure)
    assert locations.shape == (8, 3) and values.shape == (8, 8) and gradients.shape == (8, 8, 3)
    np.testing.assert_array_equal(fe.quadrature_point(0), locations[0])
    np.testing.assert_array_equal(fe.shape_grad(6, 7), gradients[7, 6])
    assert fe.shape_value(6, 7) == values[7, 6]
    np.testing.assert_allclose(values.sum(axis=1), 1., atol=1e-14)
    np.testing.assert_allclose(fe.get_function_values(u), 1. + locations @ gradient, atol=1e-14)
    np.testing.assert_allclose(fe.get_function_gradients(u), np.tile(gradient, (8, 1)), atol=1e-14)
    for array in (weights, locations, values, gradients):
        assert not array.flags.writeable

    explicit = s.FEValues(s.MappingQ1(), V.finite_element, s.QGauss(2))
    explicit.reinit(cell.triangulation_cell())
    np.testing.assert_array_equal(explicit.quadrature_points, locations)
    before = locations.copy()
    fe.reinit(other)
    assert not np.array_equal(fe.quadrature_points, before)
    tria.refine_global(1)
    with pytest.raises(ValueError, match="stale"):
        _ = cell.id
    with pytest.raises(ValueError, match="stale|changed"):
        _ = fe.shape_values
    with pytest.raises(ValueError, match="stale|changed"):
        next(iter(dofs))
    with pytest.raises(ValueError, match="stale"):
        next(iter(cells))
    del explicit, fe, cell, other, tria, V, u
    gc.collect()
    np.testing.assert_array_equal(locations, before)
    assert np.isfinite(gradients).all() and len(np.unique(indices)) == 8


def test_manual_hexahedral_assembly_rejects_mixed_pairs_and_handlers():
    three, two = d.Dimensions(3), d.Dimensions(2)
    tria, V = cube(three, refine=0)
    _, W = cube(two, refine=0)
    given, square_cell = next(iter(V.active_cells())), next(iter(W.active_cells()))
    with pytest.raises(ValueError, match="expects dimensions"):
        three.FEValues(W, three.QGauss(2))
    fe = three.FEValues(V, three.QGauss(2))
    with pytest.raises(TypeError, match="TriangulationCell"):
        fe.reinit(square_cell)
    builder = three.SystemAssembler(V)
    with pytest.raises(ValueError, match="expects dimensions"):
        builder.add(square_cell, np.eye(4), np.ones(4))
    with pytest.raises(TypeError, match="DoFCell"):
        builder.add(given.triangulation_cell(), np.eye(8), np.ones(8))

    unrelated = three.FunctionSpace(tria, "Q", 1)
    other = next(iter(unrelated.active_cells()))
    with pytest.raises(ValueError, match="different DoF handler"):
        fe.reinit(other)
    with pytest.raises(ValueError, match="another DoF handler"):
        builder.add(other, np.eye(8), np.ones(8))

    builder.add(given, np.eye(8), np.ones(8))
    system = builder.finalize()
    np.testing.assert_array_equal(system.matrix.vmult(system.rhs.tolist()), np.ones(8))
    with pytest.raises(RuntimeError, match="finalized"):
        builder.finalize()
