"""Native component and block counts, checked field maps and renumbering."""

import numpy as np
import pytest

import dealii as d

pytest.importorskip("dealii._native")


@pytest.fixture
def mixed_layout():
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, (3, 2), (0., 0.), (3., 1.))
    element = d.FESystem(d.FE_Q(2), 2, d.FE_Q(1), 1)
    layout = d.DoFHandler(mesh)
    layout.distribute_dofs(element)
    return layout


def test_native_counts_and_logical_field_index_sets(mixed_layout):
    dh = mixed_layout
    element = dh.finite_element
    assert element.n_blocks == element.n_components == 3
    assert dh.n_dofs() == 82
    assert d.DoFTools.count_dofs_per_fe_component(dh) == [35, 35, 12]
    assert d.DoFTools.count_dofs_per_fe_component(dh, True, [1, 1, 0]) == [12, 70]
    assert d.DoFTools.count_dofs_per_fe_block(dh) == [35, 35, 12]
    assert d.DoFTools.count_dofs_per_fe_block(dh, [1, 1, 0]) == [12, 70]
    assert d.DoFTools.count_dofs_per_fe_block(dh, [0, 0, 2]) == [70, 0, 12]
    velocity = d.DoFTools.extract_dofs(dh, components=[0, 1])
    pressure = d.Dimensions(2).DoFTools.extract_dofs(
        dh, component_mask=d.ComponentMask([False, False, True]),
    )
    assert len(velocity) == 70 and len(pressure) == 12
    assert set(velocity).isdisjoint(pressure)
    assert sorted((*velocity, *pressure)) == list(range(82))
    assert np.any(np.diff(np.asarray(velocity)) > 1)
    assert list(d.DoFTools.extract_dofs(dh)) == list(range(82))
    assert velocity.size == pressure.size == dh.n_dofs()
    velocity.validate_for(dh)
    pressure.validate_for(dh)

    local_blocks = [
        element.system_to_block_index(i)[0] for i in range(element.n_dofs_per_cell())
    ]
    assert [local_blocks.count(i) for i in range(element.n_blocks)] == [9, 9, 4]
    with pytest.raises(IndexError, match="local DoF index"):
        element.system_to_block_index(element.n_dofs_per_cell())


@pytest.mark.parametrize("operation", ["component", "grouped", "block"])
def test_renumbering_preserves_sparse_graph_and_geometry(mixed_layout, operation):
    dh = mixed_layout
    generation = dh.layout_generation
    cells = list(dh.active_cells())
    cell_indices = [cell.dof_indices for cell in cells]
    points = d.DoFTools.map_dofs_to_support_points(dh)
    old_velocity = d.DoFTools.extract_dofs(dh, components=[0, 1])
    old_pressure = d.DoFTools.extract_dofs(dh, components=[2])
    old_pattern = d.DoFTools.make_sparsity_pattern(dh)
    old_matrix = d.SparseMatrix(old_pattern)
    size = dh.n_dofs()
    other = d.DoFHandler(dh.triangulation)
    other.distribute_dofs(dh.finite_element)
    other_generation = other.layout_generation

    if operation == "component":
        permutation = d.DoFRenumbering.component_wise(dh)
    elif operation == "grouped":
        permutation = d.DoFRenumbering.component_wise(dh, target_component=[1, 1, 0])
    else:
        permutation = d.DoFRenumbering.block_wise(dh)

    assert permutation.dtype.kind == "u"
    np.testing.assert_array_equal(np.sort(permutation), np.arange(size))
    assert not np.array_equal(permutation, np.arange(size))
    assert dh.layout_generation == generation + 1
    assert other.layout_generation == other_generation
    assert dh.n_dofs() == other.n_dofs() == size
    np.testing.assert_allclose(d.DoFTools.map_dofs_to_support_points(dh)[permutation], points,
                               atol=1e-14, rtol=0)
    for cell, indices in zip(dh.active_cells(), cell_indices, strict=True):
        np.testing.assert_array_equal(cell.dof_indices, permutation[indices])
    with pytest.raises(ValueError, match="stale"):
        _ = cells[0].dof_indices
    with pytest.raises(ValueError, match="stale"):
        old_velocity.validate_for(dh)
    with pytest.raises(ValueError, match="stale"):
        old_matrix.el(0, 0)
    with pytest.raises(ValueError, match="different DoF layout"):
        old_pressure.validate_for(other)

    velocity = d.DoFTools.extract_dofs(dh, components=[0, 1])
    pressure = d.DoFTools.extract_dofs(dh, components=[2])
    assert list(velocity) == sorted(permutation[np.asarray(old_velocity)])
    assert list(pressure) == sorted(permutation[np.asarray(old_pressure)])
    assert list(pressure) == (
        list(range(12)) if operation == "grouped" else list(range(70, 82))
    )
    pattern = d.DoFTools.make_sparsity_pattern(dh)
    assert pattern.n_nonzero_elements() == old_pattern.n_nonzero_elements()
    assert all(
        pattern.exists(int(permutation[i]), int(permutation[j])) == old_pattern.exists(i, j)
        for i in range(size) for j in range(size)
    )
    detached = permutation.copy()
    d.DoFRenumbering.block_wise(dh)
    np.testing.assert_array_equal(permutation, detached)


def test_grouping_and_mask_validation_precede_mutation(mixed_layout):
    dh = mixed_layout
    generation = dh.layout_generation
    for target in ([0], [0, 0, 3], [0, -1, 1], [True, 0, 1]):
        with pytest.raises((TypeError, ValueError), match="target_component"):
            d.DoFRenumbering.component_wise(dh, target)
    with pytest.raises(ValueError, match="target_component"):
        d.DoFTools.count_dofs_per_fe_component(dh, target_component=[1, 0])
    with pytest.raises(ValueError, match="target_block"):
        d.DoFTools.count_dofs_per_fe_block(dh, [0, 1])
    with pytest.raises(TypeError, match="vector_valued_once"):
        d.DoFTools.count_dofs_per_fe_component(dh, "yes")
    with pytest.raises(ValueError, match="ComponentMask length"):
        d.DoFTools.extract_dofs(dh, component_mask=d.ComponentMask([True]))
    with pytest.raises(ValueError, match="duplicate component"):
        d.DoFTools.extract_dofs(dh, components=[0, 0])
    with pytest.raises(TypeError, match="mutually exclusive"):
        d.DoFTools.extract_dofs(
            dh, components=[0], component_mask=d.ComponentMask([True, False, False]),
        )
    assert dh.layout_generation == generation

    dh.triangulation.refine_global(1)
    for operation in (d.DoFRenumbering.component_wise, d.DoFRenumbering.block_wise,
                      d.DoFTools.count_dofs_per_fe_component, d.DoFTools.count_dofs_per_fe_block,
                      d.DoFTools.extract_dofs):
        with pytest.raises(ValueError, match="mesh changed"):
            operation(dh)
    assert dh.layout_generation == generation


@pytest.mark.parametrize("method", ["component_wise", "block_wise"])
def test_scalar_identity_and_dimension_context(method):
    api = d.Dimensions(3)
    mesh = api.Triangulation()
    api.GridGenerator.hyper_cube(mesh)
    space = api.FunctionSpace(mesh, "Q", 1)
    dh = space.dof_handler
    assert api.DoFTools.count_dofs_per_fe_component(dh) == [8]
    assert api.DoFTools.count_dofs_per_fe_block(dh) == [8]
    assert list(api.DoFTools.extract_dofs(dh, components=[0])) == list(range(8))
    permutation = getattr(api.DoFRenumbering, method)(dh)
    np.testing.assert_array_equal(permutation, np.arange(8))
    with pytest.raises(ValueError, match="stale"):
        _ = space.n_dofs


def test_nonprimitive_counts_and_unsplittable_field_masks():
    rt = getattr(d, "FE_RaviartThomas", None)
    if rt is None:
        pytest.skip("Raviart–Thomas binding is unavailable in this runtime")
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, (2, 1), (0., 0.), (2., 1.))
    dh = d.DoFHandler(mesh)
    dh.distribute_dofs(rt(0))
    assert d.DoFTools.count_dofs_per_fe_component(dh) == [7, 7]
    assert d.DoFTools.count_dofs_per_fe_component(dh, vector_valued_once=True) == [7, 0]
    assert d.DoFTools.count_dofs_per_fe_block(dh) == [7]
    assert list(d.DoFTools.extract_dofs(dh, components=[0, 1])) == list(range(7))
    with pytest.raises(ValueError, match="split a nonprimitive DoF"):
        d.DoFTools.extract_dofs(dh, components=[0])
