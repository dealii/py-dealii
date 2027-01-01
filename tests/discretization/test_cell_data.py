import gc
import weakref

import numpy as np
import pytest

import dealii as d


def rectangle(nx=3, ny=2):
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [nx, ny], (0, 0), (1, 1))
    return tria


def refine_first(tria):
    first = next(iter(tria.active_cells()))
    identity = first.id
    first.set_refine_flag()
    tria.execute_coarsening_and_refinement()
    return next(cell for cell in tria.cells() if cell.id == identity)


def flags(tria):
    return {cell.id: (cell.refine_flag, cell.coarsen_flag) for cell in tria.active_cells()}


def test_indexed_data_and_owned_snapshots():
    tria = rectangle()
    parent = refine_first(tria)
    cells = list(tria.active_cells())
    by_id = {identity: -i - 0.25 for i, identity in enumerate(sorted(c.id for c in cells))}
    assert len(by_id) == len(cells)
    assert {cell.level for cell in cells} == {0, 1}

    eta = d.Dimensions(2).CellData(tria)
    assert eta.triangulation is tria
    assert len(eta) == tria.n_active_cells()
    np.testing.assert_array_equal(np.asarray(eta), np.zeros(len(cells)))
    for cell in reversed(cells):
        eta[cell] = by_id[cell.id]
        assert eta[np.int64(cell.active_cell_index)] == by_id[cell.id]

    ordered = sorted(cells, key=lambda cell: cell.active_cell_index)
    expected = [by_id[cell.id] for cell in ordered]
    snapshot = np.asarray(eta)
    assert snapshot.dtype == np.float64 and snapshot.flags.owndata
    np.testing.assert_array_equal(snapshot, expected)
    np.testing.assert_array_equal(np.asarray(eta, dtype=np.float32), expected)
    snapshot[0] = 100
    assert eta[0] == expected[0]
    eta[0] = 250
    assert snapshot[0] == 100
    with pytest.raises(ValueError, match="requires a copy"):
        eta.__array__(copy=False)
    if np.lib.NumpyVersion(np.__version__) >= "2.0.0":
        with pytest.raises(ValueError, match="requires a copy"):
            np.asarray(eta, copy=False)
        np.testing.assert_array_equal(np.asarray(eta, copy=True), np.asarray(eta))

    with pytest.raises(ValueError, match="active cell"):
        eta[parent]
    other = rectangle()
    refine_first(other)
    with pytest.raises(ValueError, match="different triangulation"):
        eta[next(iter(other.active_cells()))] = 1
    for bad_index in (-1, len(eta), 2**100):
        with pytest.raises(IndexError, match="out of range"):
            eta[bad_index]
    for bad_index in (True, np.bool_(False), 0.0, slice(None)):
        with pytest.raises(TypeError):
            eta[bad_index]

    retained = weakref.ref(tria)
    del tria
    gc.collect()
    assert retained() is eta.triangulation
    eta.triangulation.refine_global(1)
    for access in (lambda: len(eta), lambda: eta[0], lambda: eta[cells[0]],
                   lambda: eta.__setitem__(0, 1), lambda: np.asarray(eta)):
        with pytest.raises(ValueError, match="stale CellData"):
            access()
    del eta
    gc.collect()
    assert retained() is None
    np.testing.assert_array_equal(snapshot, [100, *expected[1:]])


def test_constructor_array_validation_and_float_storage():
    tria = rectangle()
    values = np.arange(12, dtype=np.float32)[::2]
    eta = d.CellData(tria, values)
    values[:] = -1
    np.testing.assert_array_equal(np.asarray(eta), [0, 2, 4, 6, 8, 10])
    eta[0] = 1 + 2**-40
    assert eta[0] == 1
    double = d.CellData(tria, np.arange(6))
    double[0] = 1 + 2**-40
    assert double[0] == 1 + 2**-40
    for bad_values in (1, [[1] * 6], [1] * 5, [1] * 7, ["1"] * 6, [1 + 2j] * 6):
        with pytest.raises(ValueError):
            d.CellData(tria, bad_values)
    for bad_value in ([2], 1 + 2j, "3"):
        with pytest.raises(ValueError, match="real numeric scalar"):
            eta[0] = bad_value


@pytest.mark.parametrize("value_shape", [(2,), (2, 2)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_shaped_storage_and_cell_assignment(value_shape, dtype):
    tria = rectangle()
    shape = (tria.n_active_cells(), *value_shape)
    original = np.arange(np.prod(shape), dtype=dtype).reshape(shape)
    values = original[:, ::-1]
    expected = values.copy()
    field = d.CellData(tria, values)
    assert field.shape == shape and field.value_shape == value_shape
    assert len(field) == tria.n_active_cells()
    values[...] = -1
    np.testing.assert_array_equal(np.asarray(field), expected)

    cell = min(tria.active_cells(), key=lambda c: c.active_cell_index)
    value = field[cell]
    value[...] = 50
    np.testing.assert_array_equal(field[0], expected[0])
    replacement = np.full(value_shape, 1 + 2.**-40)
    field[cell] = replacement
    np.testing.assert_array_equal(field[0], replacement.astype(dtype))
    with pytest.raises(ValueError, match="real with shape"):
        field[cell] = 4
    with pytest.raises(ValueError, match="real with shape"):
        field[cell] = replacement.astype(complex)


def test_value_broadcasting_reductions_and_scalar_only_consumers():
    tria = rectangle()
    tensor = np.arange(24, dtype=float).reshape(6, 2, 2) + 1
    vector = np.arange(12, dtype=float).reshape(6, 2) + 1
    measure = np.arange(6, dtype=float) + 1
    data = d.CellData(tria, tensor)
    directional = d.CellData(tria, vector)
    area = d.CellData(tria, measure)

    rates = data / area
    assert isinstance(rates, d.CellData) and rates.triangulation is tria
    np.testing.assert_array_equal(np.asarray(rates), tensor / measure[:, None, None])
    np.testing.assert_array_equal(np.asarray(directional * data), vector[:, None, :] * tensor)
    np.testing.assert_array_equal(np.asarray(data + [10., 20.]), tensor + [10., 20.])
    np.testing.assert_array_equal(np.asarray(np.sum(data, axis=-1)), tensor.sum(axis=-1))
    scalar = np.sum(data, axis=(1, 2))
    assert scalar.value_shape == ()
    np.testing.assert_array_equal(np.asarray(scalar), tensor.sum(axis=(1, 2)))
    np.testing.assert_array_equal(np.asarray(np.mean(data, axis=1)), tensor.mean(axis=1))
    np.testing.assert_array_equal(np.asarray(data.component(1, 0)), tensor[:, 1, 0])
    across = np.sum(data, axis=0, keepdims=True)
    assert isinstance(across, np.ndarray)
    np.testing.assert_array_equal(across, tensor.sum(axis=0, keepdims=True))
    assert np.add.reduce(data, axis=None) == tensor.sum()
    with pytest.raises((IndexError, ValueError), match="axis"):
        np.sum(data, axis=3)
    with pytest.raises(ValueError, match="different triangulation"):
        data + d.CellData(rectangle(), tensor)
    with pytest.raises(TypeError, match="initialized out"):
        np.divide(data, area, where=np.asarray(area) > 0)
    with pytest.raises(TypeError, match="do not write to out"):
        np.add(data, 1, out=data)

    for candidate in (directional, d.CellData(tria, vector[:, :1])):
        with pytest.raises(ValueError, match="requires scalar CellData"):
            d.GridRefinement.refine_and_coarsen_fixed_number(
                tria, candidate, refine_fraction=.2, coarsen_fraction=0.,
            )
        with pytest.raises(ValueError, match="requires scalar CellData"):
            d.DataOut().add_data_vector(candidate, "components")


def test_empty_shaped_data_and_remeshed_axes():
    empty = d.Triangulation()
    data = d.CellData(empty, np.empty((0, 2, 2)))
    assert (data * 2).shape == (0, 2, 2)
    np.testing.assert_array_equal(np.sum(data, axis=0), np.zeros((2, 2)))
    assert np.sum(data, axis=-1).shape == (0, 2)

    tria = rectangle(3, 1)
    parent = refine_first(tria)
    right = max(tria.active_cells(), key=lambda cell: cell.center[0])
    count = tria.n_active_cells()
    current = d.CellData(tria, np.ones((count, 2)))
    for child in parent.children():
        child.set_coarsen_flag()
    right.set_refine_flag()
    tria.execute_coarsening_and_refinement()
    assert tria.n_active_cells() == count
    other = d.CellData(tria, np.ones((count, 2)))
    with pytest.raises(ValueError, match="stale CellData"):
        other + current


@pytest.mark.parametrize("strategy", ["fixed_number", "fixed_fraction"])
def test_invalid_marking_preserves_existing_flags(strategy):
    mark = getattr(d.GridRefinement, f"refine_and_coarsen_{strategy}")
    tria = rectangle()
    eta = d.CellData(tria, np.ones(6))
    cell = next(iter(tria.active_cells()))
    cell.set_refine_flag()
    previous = flags(tria)
    for refine, coarsen in [(-0.2, 0.3), (0.3, -0.2), (1.01, 0), (0.4, 0.7),
                            (np.nan, 0), (0, np.inf)]:
        with pytest.raises(ValueError, match="marking fractions"):
            mark(tria, eta, refine_fraction=refine, coarsen_fraction=coarsen)
        assert flags(tria) == previous
    for bad in (-1, np.nan, np.inf, -np.inf):
        eta[cell] = bad
        with pytest.raises(ValueError, match="finite and nonnegative"):
            mark(tria, eta, refine_fraction=0.3, coarsen_fraction=0.1)
        assert flags(tria) == previous
    with pytest.raises(ValueError, match="different triangulation"):
        mark(rectangle(), eta, refine_fraction=0.3, coarsen_fraction=0.1)
    assert flags(tria) == previous


def test_empty_zero_and_bulk_endpoints():
    number = d.GridRefinement.refine_and_coarsen_fixed_number
    bulk = d.GridRefinement.refine_and_coarsen_fixed_fraction
    empty = d.Triangulation()
    eta = d.CellData(empty, [])
    assert len(eta) == 0
    assert np.asarray(eta).shape == (0,)
    for mark in (number, bulk):
        mark(empty, eta, refine_fraction=0.5, coarsen_fraction=0.5)
    d.GridGenerator.hyper_ball(empty)
    with pytest.raises(ValueError, match="stale CellData"):
        bulk(empty, eta, refine_fraction=0.5, coarsen_fraction=0.5)

    tria = rectangle(1, 1)
    tria.refine_global(1)
    zero = d.CellData(tria)
    number(tria, zero, refine_fraction=0.5, coarsen_fraction=0.25)
    assert set(flags(tria).values()) == {(False, True)}
    bulk(tria, zero, refine_fraction=0.5, coarsen_fraction=0.25)
    assert set(flags(tria).values()) == {(False, False)}
    eta = d.CellData(tria, [1, 1, 1, 1])
    bulk(tria, eta, refine_fraction=1, coarsen_fraction=0)
    assert set(flags(tria).values()) == {(True, False)}
    bulk(tria, eta, refine_fraction=0, coarsen_fraction=1)
    assert set(flags(tria).values()) == {(False, True)}
    with pytest.raises(ValueError, match="accumulated marking criterion"):
        bulk(tria, d.CellData(tria, np.full(4, np.finfo(np.float64).max)),
             refine_fraction=0.5, coarsen_fraction=0.5)
    assert set(flags(tria).values()) == {(False, True)}

    concentrated = d.CellData(tria, [100, 1, 1, 1])
    bulk(tria, concentrated, refine_fraction=0.4, coarsen_fraction=0.3)
    for cell in tria.active_cells():
        assert flags(tria)[cell.id] == (concentrated[cell] == 100, concentrated[cell] == 1)

    one = rectangle(1, 1)
    bulk(one, d.CellData(one, [1.0]), refine_fraction=0.3, coarsen_fraction=0)
    assert set(flags(one).values()) == {(True, False)}


def test_concentrated_criterion_and_user_overrides():
    tria = rectangle()
    refine_first(tria)
    cells = list(tria.active_cells())
    size = len(cells)
    eta = d.CellData(tria, np.arange(1, size + 1))
    target = cells[0]
    eta[target] = 1000
    geometry = tria.generation
    center = target.center
    space = d.FunctionSpace(tria, "Q", 2)
    field = d.Function(space)
    values = np.arange(space.n_dofs)
    field.assign(values)

    grid = d.Dimensions(2).GridRefinement
    grid.refine_and_coarsen_fixed_number(tria, eta, refine_fraction=0.4, coarsen_fraction=0)
    assert sum(refine for refine, _ in flags(tria).values()) == 3
    grid.refine_and_coarsen_fixed_fraction(tria, eta, refine_fraction=0.4, coarsen_fraction=0)
    assert {key for key, (refine, _) in flags(tria).items() if refine} == {target.id}
    assert tria.generation == geometry
    assert target.center == center
    assert space.n_dofs == len(values)
    np.testing.assert_array_equal(field.snapshot()[1], values)
    assert eta[target] == 1000

    target.clear_refine_flag()
    override = max(cells, key=lambda cell: cell.center[0])
    override_id = override.id
    override.set_refine_flag()
    tria.execute_coarsening_and_refinement()
    assert tria.n_active_cells() == size + 3
    assert next(cell for cell in tria.cells() if cell.id == override_id).has_children
    with pytest.raises(ValueError, match="stale CellData"):
        len(eta)
    with pytest.raises(ValueError, match="triangulation change|mesh changed"):
        field.snapshot()


def test_complete_siblings_and_same_count_topology_change():
    tria = rectangle(3, 1)
    parent = refine_first(tria)
    right = max(tria.active_cells(), key=lambda cell: cell.center[0])
    previous_ids = set(flags(tria))
    eta = d.CellData(tria, np.full(len(previous_ids), 2.0))
    eta[right] = 100
    siblings = parent.children()
    for i, child in enumerate(siblings):
        eta[child] = 0.1 * (i + 1)
    mark = d.GridRefinement.refine_and_coarsen_fixed_number
    mark(tria, eta, refine_fraction=0, coarsen_fraction=0.5)
    assert sum(coarsen for _, coarsen in flags(tria).values()) == 3
    assert tria.prepare_coarsening_and_refinement()
    assert not any(coarsen for _, coarsen in flags(tria).values())

    mark(tria, eta, refine_fraction=0.2, coarsen_fraction=0.7)
    assert all(child.coarsen_flag for child in siblings)
    assert right.refine_flag
    retained = np.asarray(eta)
    tria.execute_coarsening_and_refinement()
    assert tria.n_active_cells() == len(previous_ids)
    assert set(flags(tria)) != previous_ids
    assert len(retained) == len(previous_ids)
    with pytest.raises(ValueError, match="stale CellData"):
        np.asarray(eta)
    with pytest.raises(ValueError, match="stale CellData"):
        mark(tria, eta, refine_fraction=0.2, coarsen_fraction=0.7)


def test_triangle_cell_data_and_refinement_marking():
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(tria, [1, 1], (0, 0), (1, 1))
    eta = d.CellData(tria)
    cells = list(tria.active_cells())
    for cell in cells:
        eta[cell] = cell.measure
    np.testing.assert_array_equal(np.asarray(eta), [0.5, 0.5])
    eta[cells[1]] = 1.
    d.GridRefinement.refine_and_coarsen_fixed_number(
        tria, eta, refine_fraction=0.5, coarsen_fraction=0
    )
    assert [cell.refine_flag for cell in cells] == [False, True]


def test_dof_cell_access_follows_layout_generation():
    tria = rectangle()
    refine_first(tria)
    space = d.FunctionSpace(tria, "Q", 1)
    eta = d.CellData(tria)
    dof_cells = {cell.id: cell for cell in space.active_cells()}
    for cell in tria.active_cells():
        eta[dof_cells[cell.id]] = cell.active_cell_index
        assert eta[cell] == cell.active_cell_index
    foreign = d.FunctionSpace(rectangle(), "Q", 1)
    with pytest.raises(ValueError, match="different triangulation"):
        eta[next(iter(foreign.active_cells()))]
    space.dof_handler.distribute_dofs(space.finite_element)
    with pytest.raises(ValueError, match="stale|layout|distribution"):
        eta[next(iter(dof_cells.values()))]
    assert len(eta) == tria.n_active_cells()


@pytest.mark.parametrize("strategy", ["fixed_number", "fixed_fraction"])
def test_marking_invalidates_transfer_preparation(strategy):
    tria = rectangle(2, 1)
    space = d.FunctionSpace(tria, "Q", 1)
    transfer = d.SolutionTransfer(d.Function(space))
    mark = getattr(d.GridRefinement, f"refine_and_coarsen_{strategy}")
    eta = d.CellData(tria, [10, 1])

    tria.prepare_coarsening_and_refinement()
    mark(tria, eta, refine_fraction=0.5, coarsen_fraction=0)
    with pytest.raises(ValueError, match="Prepare current triangulation flags"):
        transfer.prepare()

    tria.prepare_coarsening_and_refinement()
    transfer.prepare()
    mark(tria, eta, refine_fraction=0, coarsen_fraction=0)
    tria.prepare_coarsening_and_refinement()
    tria.execute_coarsening_and_refinement()
    handler = space.dof_handler
    handler.distribute_dofs(space.finite_element)
    updated = d.FunctionSpace(tria, space.finite_element, handler)
    with pytest.raises(ValueError, match="matching executed adaptation"):
        transfer.interpolate(updated)
