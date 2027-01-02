"""Exercise the installed runtime under mpiexec, without collecting serial pytest."""

import os
import sys
import traceback


def main():
    if sys.argv[1] == "dealii-first":
        import dealii as d
        from dealii import _native

        assert "mpi4py.MPI" not in sys.modules
        assert _native._mpi_enabled, "the required lane needs an MPI-enabled deal.II"
        import mpi4py

        mpi4py.rc.initialize = False
        mpi4py.rc.finalize = False
        from mpi4py import MPI

        assert not MPI.Is_initialized()
        expect_error(RuntimeError, "initialized and active", d.Dimensions, 2, comm=MPI.COMM_SELF)
        MPI.Init()
    else:
        from mpi4py import MPI

        assert MPI.Is_initialized()
        import dealii as d

    world = MPI.COMM_WORLD
    rank = world.rank
    try:
        exercise(d, MPI, world)
        print(f"MPI rank {rank}/{world.size}: communicator checks passed", flush=True)
        assert not MPI.Is_finalized()
        if sys.argv[1] == "dealii-first":
            from io import StringIO

            stream = StringIO()
            abandoned = d.TimerOutput(comm=world, stream=stream)
            abandoned.enter_subsection("abandoned")
            MPI.Finalize()
            expect_error(RuntimeError, "initialized and active", abandoned.summary)
            del abandoned
            assert stream.getvalue() == ""
            expect_error(RuntimeError, "initialized and active", d.Dimensions, 2, comm=MPI.COMM_SELF)
    except BaseException:
        print(f"MPI rank {rank}: communicator checks failed", file=sys.stderr, flush=True)
        traceback.print_exc()
        if not MPI.Is_finalized():
            world.Abort(1)
        raise


def expect_error(error_type, message, operation, *args, **kwargs):
    try:
        operation(*args, **kwargs)
    except error_type as error:
        assert message in str(error), error
    else:
        raise AssertionError(f"{operation} did not raise {error_type.__name__}")


def exercise(d, MPI, world):
    import ufl
    from dealii import _native

    assert _native._mpi_enabled, "the required lane needs an MPI-enabled deal.II"
    assert world.size == int(os.environ["PY_DEALII_MPI_TEST_RANKS"])
    from timer_output import exercise_timer

    exercise_timer(d, world)
    assert "MPI" not in dir(d)
    assert d.Triangulation().comm is None
    assert d.Dimensions(2).Triangulation is d.Triangulation
    mpi_self = d.Dimensions(2, comm=MPI.COMM_SELF)
    mpi_world = d.Dimensions(2, comm=world)
    assert mpi_world.comm is world
    assert mpi_self.comm is MPI.COMM_SELF
    assert mpi_world != mpi_self
    assert d.Dimensions(3, comm=world).Triangulation().dim == 3
    assert d.Triangulation(comm=world).comm is world
    assert mpi_world.Triangulation(comm=None).comm is None
    assert mpi_world.Triangulation(comm=MPI.COMM_SELF).comm is MPI.COMM_SELF

    reverse = world.Split(color=0, key=world.size - 1 - world.rank)
    duplicate = world.Dup()
    try:
        grid = mpi_world.Triangulation()
        assert mpi_self.Triangulation().comm is MPI.COMM_SELF
        assert grid.comm is world
        assert d.Dimensions(2, comm=reverse).Triangulation().comm is reverse

        mpi_world.GridGenerator.hyper_cube(grid)
        assert grid.n_active_cells() == 1
        clone = grid.copy()
        assert clone.comm is world
        assert clone.n_active_cells() == 1
        congruent = d.Triangulation(comm=duplicate)
        congruent.copy_triangulation(grid)
        assert congruent.comm is duplicate
        assert congruent.n_active_cells() == 1
        serial = d.Triangulation(comm=None)
        expect_error(ValueError, "same ranks in the same order", serial.copy_triangulation, grid)
        assert serial.n_active_cells() == 0
        if world.size > 1:
            reordered = d.Triangulation(comm=reverse)
            expect_error(ValueError, "same ranks in the same order", reordered.copy_triangulation, grid)
            assert reordered.n_active_cells() == 0

        space = mpi_world.FunctionSpace(grid, "Q", 1)
        v = ufl.TestFunction(space)
        u = ufl.TrialFunction(space)
        dx = ufl.Measure("dx", domain=grid.ufl_domain())
        raw = mpi_world.assemble(u * v * dx, backend="dealii", comm=duplicate)
        assert raw.backend == "dealii"
        assert abs(mpi_world.assemble(v * dx, comm=duplicate).sum() - 1) < 1e-14
        assert abs(d.assemble(v * dx).sum() - 1) < 1e-14
        constrained = mpi_world.assemble_system(u * v * dx, v * dx, comm=duplicate)
        assert abs(sum(constrained.rhs) - 1) < 1e-14
        explicit = d.AffineConstraints(space.dof_handler)
        explicit.close()
        caller_owned = mpi_world.assemble_system(
            u * v * dx, v * dx, constraints=explicit, backend="dealii", comm=duplicate,
        )
        assert caller_owned.backend == caller_owned.matrix.backend == "dealii"
        assert abs(sum(caller_owned.rhs) - 1) < 1e-14
        expect_error(ValueError, "same ranks in the same order", mpi_world.assemble, v * dx, comm=None)
        if world.size > 1:
            assert MPI.Comm.Compare(world, reverse) == MPI.SIMILAR
            expect_error(ValueError, "same ranks in the same order", mpi_world.assemble, v * dx, comm=reverse)
            expect_error(ValueError, "same ranks in the same order", mpi_self.assemble, v * dx)
    finally:
        reverse.Free()
        duplicate.Free()
    expect_error(ValueError, "cannot be MPI.COMM_NULL", mpi_world.Triangulation, comm=duplicate)
    expect_error(ValueError, "cannot be MPI.COMM_NULL", d.Dimensions, 2, comm=MPI.COMM_NULL)
    expect_error(TypeError, "mpi4py.MPI.Comm", d.Triangulation, comm=world.py2f())

    path = MPI.__file__
    try:
        # Exercise the fail-closed check before any handle is converted.
        MPI.__file__ = path + ".unloaded"
        expect_error(RuntimeError, "identify the loaded mpi4py MPI runtime", d.Triangulation,
                     comm=world)
    finally:
        MPI.__file__ = path

    if world.size == 2:
        local = world.Split(world.rank)
        inter = local.Create_intercomm(0, world, 1 - world.rank)
        try:
            expect_error(ValueError, "must be an MPI intracommunicator", d.Triangulation, comm=inter)
        finally:
            inter.Free()
            local.Free()


if __name__ == "__main__":
    main()
