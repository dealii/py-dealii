"""Additional checks for replicated-mesh partitioning in the MPI launcher."""

import numpy as np


def exercise_partition(d, MPI, world, expect_error):
    local_mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(local_mesh)
    local = local_mesh.partition(MPI.COMM_SELF, method="zorder")
    assert (local.rank, local.size) == (0, 1)

    api = d.Dimensions(2, comm=world)
    explicit, compact = api.Triangulation(), api.Triangulation()
    for mesh in (explicit, compact):
        api.GridGenerator.hyper_cube(mesh, -1.0, 1.0)
        mesh.refine_global(3)

    api.GridTools.partition_triangulation_zorder(world.size, explicit)
    partition = compact.partition(world, method="zorder")
    assert partition.comm is world
    assert (partition.rank, partition.size) == (world.rank, world.size)
    np.testing.assert_array_equal(
        api.GridTools.get_subdomain_association(explicit),
        api.GridTools.get_subdomain_association(compact),
    )

    explicit_dh, compact_dh = (
        api.VectorFunctionSpace(mesh, "Q", 1).dof_handler for mesh in (explicit, compact)
    )
    for dh in (explicit_dh, compact_dh):
        api.DoFRenumbering.subdomain_wise(dh)
        assert dh.n_dofs() == 162
    owned = partition.locally_owned_dofs(compact_dh)
    np.testing.assert_array_equal(
        np.asarray(owned),
        np.asarray(api.DoFTools.locally_owned_dofs_per_subdomain(explicit_dh)[world.rank]),
    )
    all_indices = world.allgather(tuple(owned))
    assert sorted(index for indices in all_indices for index in indices) == list(range(162))

    n_cells = sum(cell.subdomain_id == world.rank for cell in compact_dh.active_cells())
    assert world.allreduce(n_cells) == 64
    assert all(cell.is_locally_owned() for cell in compact_dh.active_cells())
    expect_error(ValueError, "different triangulation", partition.locally_owned_dofs, explicit_dh)

    if world.size > 1:
        reversed_comm = world.Split(0, world.size - world.rank)
        try:
            assert MPI.Comm.Compare(world, reversed_comm) == MPI.SIMILAR
            expect_error(ValueError, "same ranks in the same order", compact.partition, reversed_comm)
        finally:
            reversed_comm.Free()
        # A refused communicator leaves the existing partition view usable.
        owned.validate_for(compact_dh)
        assert tuple(partition.locally_owned_dofs(compact_dh)) == tuple(owned)

    api.GridTools.partition_triangulation_zorder(world.size, compact)
    expect_error(ValueError, "partition view is stale", partition.locally_owned_dofs, compact_dh)

    second = compact.partition(world, method="zorder")
    compact.refine_global(1)
    expect_error(ValueError, "partition view is stale", second.locally_owned_dofs, compact_dh)
