"""Installed-runtime checks for native shared-grid topology and ownership."""


def _check_partition(world, grid, dofs, expected_cells):
    cells = list(grid.active_cells())
    layout_cells = list(dofs.active_cells())
    assert len(cells) == len(layout_cells) == grid.n_active_cells() == expected_cells
    geometry = [(cell.id, cell.vertices) for cell in cells]
    assert all(geometry == other for other in world.allgather(geometry))
    local_ids = {cell.id for cell in cells if cell.is_locally_owned()}
    assert local_ids == {cell.id for cell in layout_cells if cell.is_locally_owned()}
    assert len(local_ids) == grid.n_locally_owned_active_cells()
    ownership = world.allgather(local_ids)
    assert sum(map(len, ownership)) == len(set.union(*ownership)) == expected_cells

    owned_dofs = dofs.locally_owned_dofs()
    assert owned_dofs.size == dofs.n_dofs()
    owned_dofs.validate_for(dofs)
    global_indices = world.allgather(set(owned_dofs))
    assert sum(map(len, global_indices)) == dofs.n_dofs()
    assert set.union(*global_indices) == set(range(dofs.n_dofs()))
    return cells[0], layout_cells[0], owned_dofs


def exercise_shared(d, MPI, world, expect_error):
    api = d.Dimensions(3, comm=world)
    grid = api.parallel.shared.Triangulation()
    assert grid.parallel == "shared"
    assert grid.comm is world
    assert (grid.dim, grid.spacedim) == (3, 3)
    api.GridGenerator.subdivided_hyper_rectangle(
        grid, [2, 1, 1], (0., 0., 0.), (2., 1., 1.)
    )
    V = api.VectorFunctionSpace(grid, "Q", 1)
    assert V.ufl_domain() is grid.ufl_domain()
    assert V.ufl_element().reference_value_shape == (3,)
    assert V.dof_handler.triangulation is grid
    assert V.dof_handler.n_dofs() == 36
    cell, dof_cell, owned = _check_partition(world, grid, V.dof_handler, 2)

    serial = api.Triangulation()
    api.GridGenerator.hyper_cube(serial)
    assert serial.comm is world and serial.parallel is None
    assert serial.n_locally_owned_active_cells() == serial.n_active_cells() == 1
    assert all(cell.is_locally_owned() for cell in serial.active_cells())

    if world.size > 1:
        self_api = d.Dimensions(3, comm=MPI.COMM_SELF)
        expect_error(ValueError, "same ranks in the same order", self_api.DoFHandler, grid)

    grid.refine_global(1)
    expect_error(ValueError, "stale", cell.is_locally_owned)
    expect_error(ValueError, "stale", dof_cell.is_locally_owned)
    expect_error(ValueError, "stale", owned.validate_for, V.dof_handler)
    parents = [cell for cell in grid.cells() if cell.has_children]
    assert len(parents) == 2
    for parent in parents:
        expect_error(ValueError, "active cell", parent.is_locally_owned)
    V = api.VectorFunctionSpace(grid, "Q", 1)
    expect_error(ValueError, "different DoF layout", owned.validate_for, V.dof_handler)
    assert V.dof_handler.n_dofs() == 135
    _check_partition(world, grid, V.dof_handler, 16)

    # The explicit constructor overrides the ambient communicator. Each group
    # runs generation and owns layout indices within its own single rank.
    split = world.Split(color=world.rank)
    try:
        split_grid = api.Triangulation(parallel="shared", comm=split)
        assert split_grid.comm is split and split_grid.parallel == "shared"
        api.GridGenerator.hyper_cube(split_grid)
        split_api = d.Dimensions(3, comm=split)
        split_space = split_api.FunctionSpace(split_grid, "Q", 1)
        _check_partition(split, split_grid, split_space.dof_handler, 1)

        planar = d.parallel.shared.Triangulation(split)
        assert planar.comm is split and planar.parallel == "shared"
        assert (planar.dim, planar.spacedim) == (2, 2)
        d.GridGenerator.hyper_cube(planar)
        _check_partition(split, planar, d.FunctionSpace(planar, "Q", 1).dof_handler, 1)
        empty_serial = d.Triangulation(comm=split)
        expect_error(ValueError, "requires serial triangulations", planar.copy)
        expect_error(ValueError, "requires serial triangulations",
                     empty_serial.copy_triangulation, planar)
        assert empty_serial.n_active_cells() == 0
        d.GridGenerator.hyper_cube(empty_serial)
        empty_shared = d.parallel.shared.Triangulation(split)
        expect_error(ValueError, "requires serial triangulations",
                     empty_shared.copy_triangulation, empty_serial)
        assert empty_shared.n_active_cells() == 0
        del split_space, split_grid, planar, empty_shared, empty_serial
    finally:
        split.Free()

    expect_error(ValueError, "requires an MPI communicator", d.Triangulation, parallel="shared")
    expect_error(NotImplementedError, "requires MPI and dimensions",
                 d.Dimensions(2, 3, comm=world).parallel.shared.Triangulation)
