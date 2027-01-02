"""Check serial partitioning against cell topology and native DoF numbering."""

import numpy as np
import pytest

import dealii as d


pytest.importorskip("dealii._native")


def expected_owners(dh):
    owners = np.full(dh.n_dofs(), np.iinfo(np.uintc).max, dtype=np.uintc)
    for cell in dh.active_cells():
        np.minimum.at(owners, cell.dof_indices, cell.subdomain_id)
    return owners


def assert_owned_sets(dh, owners, owned):
    assert isinstance(owned, tuple)
    assert sum(map(len, owned)) == dh.n_dofs()
    for rank, indices in enumerate(owned):
        assert isinstance(indices, d.IndexSet)
        assert indices.size == dh.n_dofs()
        indices.validate_for(dh)
        np.testing.assert_array_equal(np.asarray(indices), np.flatnonzero(owners == rank))


@pytest.mark.parametrize("method", ["metis", "zorder"])
def test_step17_serial_cell_and_dof_partition(method):
    if method not in d.GridTools.available_partitioners():
        pytest.skip(f"deal.II was built without {method}")
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh, -1.0, 1.0, colorize=True)
    mesh.refine_global(3)
    cells = tuple(mesh.active_cells())
    materials = [cell.material_id for cell in cells]
    boundary_ids = [tuple(face.boundary_id for face in cell.faces() if face.at_boundary)
                    for cell in cells]
    assert len(cells) == 64

    if method == "metis":
        d.GridTools.partition_triangulation(4, mesh)
    else:
        d.GridTools.partition_triangulation_zorder(4, mesh)

    cell_owners = d.GridTools.get_subdomain_association(mesh)
    assert set(cell_owners) == set(range(4))
    np.testing.assert_array_equal(cell_owners, [cell.subdomain_id for cell in cells])
    assert [cell.material_id for cell in cells] == materials
    assert [tuple(face.boundary_id for face in cell.faces() if face.at_boundary)
            for cell in cells] == boundary_ids
    assert all(cell.is_locally_owned() for cell in cells)
    counts = [d.GridTools.count_cells_with_subdomain_association(mesh, rank) for rank in range(4)]
    np.testing.assert_array_equal(counts, np.bincount(cell_owners, minlength=4))

    space = d.VectorFunctionSpace(mesh, "Q", 1)
    dh = space.dof_handler
    assert dh.n_dofs() == 162
    for cell in dh.active_cells():
        assert cell.subdomain_id == cell_owners[cell.active_cell_index]
        assert cell.subdomain_id == cell.triangulation_cell().subdomain_id
        assert cell.is_locally_owned()

    old_owner = expected_owners(dh)
    old_sets = d.DoFTools.locally_owned_dofs_per_subdomain(dh)
    assert_owned_sets(dh, old_owner, old_sets)
    expected = np.empty(162, dtype=np.int64)
    expected[np.argsort(old_owner, kind="stable")] = np.arange(162)
    np.testing.assert_array_equal(d.DoFRenumbering.subdomain_wise(dh), expected)
    with pytest.raises(ValueError, match="stale"):
        old_sets[0].validate_for(dh)
    with pytest.raises(ValueError, match="stale"):
        space.validate_layout()

    new_sets = d.DoFTools.locally_owned_dofs_per_subdomain(dh)
    new_owner = expected_owners(dh)
    np.testing.assert_array_equal(new_owner, np.sort(old_owner))
    assert_owned_sets(dh, new_owner, new_sets)

    # Repartitioning leaves global DoF numbering unchanged, but ownership
    # snapshots describe the previous partition.
    numbering_revision = dh.layout_generation
    d.GridTools.partition_triangulation_zorder(2, mesh, group_siblings=False)
    assert dh.layout_generation == numbering_revision
    with pytest.raises(ValueError, match="stale mesh partition"):
        new_sets[0].validate_for(dh)
    assert_owned_sets(dh, expected_owners(dh), d.DoFTools.locally_owned_dofs_per_subdomain(dh))

    element = dh.finite_element
    mesh.refine_global(1)
    with pytest.raises(ValueError, match="partition is stale"):
        d.GridTools.get_subdomain_association(mesh)
    d.GridTools.partition_triangulation_zorder(2, mesh)
    dh.distribute_dofs(element)
    assert dh.n_dofs() == 578
    assert_owned_sets(dh, expected_owners(dh), d.DoFTools.locally_owned_dofs_per_subdomain(dh))


def test_absent_partitions_and_invalid_arguments():
    mesh = d.Triangulation()
    with pytest.raises(ValueError, match="populated"):
        d.GridTools.partition_triangulation_zorder(2, mesh)
    d.GridGenerator.hyper_cube(mesh)
    mesh.refine_global(1)
    with pytest.raises(TypeError, match="integer"):
        d.GridTools.partition_triangulation_zorder(True, mesh)
    with pytest.raises(ValueError, match="native subdomain range"):
        d.GridTools.partition_triangulation_zorder(0, mesh)

    dh = d.FunctionSpace(mesh, "Q", 1).dof_handler
    assert_owned_sets(dh, np.zeros(9), d.DoFTools.locally_owned_dofs_per_subdomain(dh))
    d.GridTools.partition_triangulation_zorder(4, mesh)
    sets = d.DoFTools.locally_owned_dofs_per_subdomain(dh)
    assert len(sets) == 4
    assert sorted(map(len, sets)) == [0, 0, 0, 9]
    assert_owned_sets(dh, expected_owners(dh), sets)


def test_volume_partition_uses_dimension_namespace():
    api = d.Dimensions(3)
    mesh = api.Triangulation()
    api.GridGenerator.hyper_cube(mesh)
    mesh.refine_global(1)
    assert "zorder" in api.GridTools.available_partitioners()
    api.GridTools.partition_triangulation_zorder(2, mesh, group_siblings=False)
    dh = api.FunctionSpace(mesh, "Q", 1).dof_handler
    assert dh.n_dofs() == 27
    assert sorted(api.GridTools.get_subdomain_association(mesh)) == [0] * 4 + [1] * 4
    api.DoFRenumbering.subdomain_wise(dh)
    assert_owned_sets(dh, expected_owners(dh), api.DoFTools.locally_owned_dofs_per_subdomain(dh))


def test_subdomain_renumbering_invalidates_multigrid_levels():
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)
    mesh.refine_global(1)
    d.GridTools.partition_triangulation_zorder(2, mesh, group_siblings=False)
    space = d.FunctionSpace(mesh, "Q", 1)
    dh = space.dof_handler
    dh.distribute_mg_dofs()
    level = space.levels()[0]
    assert level.n_dofs() == dh.n_dofs(0) == 4
    mg = d.MGConstrainedDoFs()
    mg.initialize(dh)
    mg_indices = mg.get_refinement_edge_indices(0)
    owned_indices, *_ = d.DoFTools.locally_owned_dofs_per_subdomain(dh)
    mg_indices.validate_for(dh, level=0)
    owned_indices.validate_for(dh)

    d.GridTools.partition_triangulation_zorder(2, mesh, group_siblings=False)
    mg_indices.validate_for(dh, level=0)
    with pytest.raises(ValueError, match="stale mesh partition"):
        owned_indices.validate_for(dh)

    d.DoFRenumbering.subdomain_wise(dh)
    with pytest.raises(ValueError, match="stale"):
        level.n_dofs()
    with pytest.raises(ValueError, match="stale|distribute_mg_dofs"):
        mg_indices.validate_for(dh, level=0)
    with pytest.raises(ValueError, match="distribute_mg_dofs"):
        dh.n_dofs(0)

    dh.distribute_mg_dofs()
    assert dh.n_dofs(0) == 4
