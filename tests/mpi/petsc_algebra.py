"""Compare the installed distributed bindings with native PETScWrappers."""

import importlib
import os
import sys
import traceback
from types import ModuleType

import numpy as np

from communicators import expect_error


def exercise(d, MPI, world, reference):
    from dealii import _native
    from dealii.petsc4py import check_library

    assert d.PETScWrappers.is_available()
    assert d.PETScWrappers.index_bits() in (32, 64)
    assert "petsc4py.PETSc" not in sys.modules
    assert importlib.import_module("dealii") is d
    assert importlib.import_module("dealii._native") is _native
    assert world.size == int(os.environ["PY_DEALII_MPI_TEST_RANKS"])
    rank = world.rank
    ctx = d.Dimensions(2, comm=world)
    api = ctx.PETScWrappers.MPI
    op = ctx.VectorOperation
    assert op is d.VectorOperation
    expect_error(ValueError, "Provide comm", d.PETScWrappers.MPI.Vector, d.IndexSet(0))
    if world.size == 2:
        expect_error(ValueError, "MPI.COMM_WORLD", api.initialize, comm=MPI.COMM_SELF)
    api.initialize()
    api.initialize()

    # Test the adapter's DSO check without importing or installing petsc4py.
    library = ModuleType("petsc4py.PETSc")
    library.__file__ = _native.__file__
    check_library(library)
    library.__file__ = MPI.__file__
    expect_error(RuntimeError, "same PETSc library", check_library, library)

    width = 4 // world.size
    first = width * rank
    next_first = width * ((rank + 1) % world.size)
    indices = list(range(first, first + width))
    owned = d.IndexSet(4, indices)
    comm = world.Dup()
    x = d.PETScWrappers.MPI.Vector(owned, comm=comm)
    comm.Free()
    y = api.Vector(owned)
    expect_error(RuntimeError, "close all", api.finalize)
    if world.size == 2:
        expect_error(ValueError, "MPI.COMM_WORLD", api.finalize, comm=MPI.COMM_SELF)
    assert x.backend == "petsc"
    assert x.size == 4 and x.local_size == width
    assert x.locally_owned_elements.size == 4
    assert list(x.locally_owned_elements) == indices

    x.set(indices, np.asarray(indices) + 1.)
    expect_error(ValueError, "before switching", x.add, indices[0], 1.)
    expect_error(ValueError, "before reading", x.local_values)
    expect_error(ValueError, "must match", x.compress, op.add)
    if world.size == 2:
        expect_error(ValueError, "must match", x.compress, op.insert if rank == 0 else op.add)
    x.compress(op.insert)
    x.add(next_first, 2. + rank)
    x.compress(op.add)
    if rank == 0:
        x.add(3, 1.25)
    else:
        x.add([], [])
    expect_error(ValueError, "on all ranks", x.l2_norm)
    x.compress(op.add)

    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)
    space = d.FunctionSpace(mesh, "Q", 1)
    pattern = d.DoFTools.make_sparsity_pattern(space.dof_handler)
    shape_error = d.DynamicSparsityPattern(4, 3) if rank == 0 else pattern
    expect_error(ValueError, "sparsity shape", api.SparseMatrix, owned, owned, shape_error)
    matrix = api.SparseMatrix(owned, owned, pattern)
    assert matrix.backend == "petsc"
    assert matrix.shape == (4, 4)
    assert matrix.local_shape == (width, width)
    assert list(matrix.locally_owned_rows) == indices
    assert list(matrix.locally_owned_columns) == indices
    expect_error(ValueError, "shape", matrix.add, indices, indices, np.zeros((1, 1)))
    matrix.insert(indices, indices, np.diag(np.asarray(indices) + 2.))
    matrix.compress(op.insert)
    matrix.add(indices, indices, 0.25 * np.eye(width))
    matrix.add(next_first, indices[-1], 0.5 * (rank + 1))
    matrix.compress(op.add)
    matrix.vmult(y, x)

    actual = [rank, first, width, x.l1_norm(), x.l2_norm(), x.linfty_norm()]
    actual += x.local_values().tolist() + y.local_values().tolist()
    actual += [matrix[i, j] for i in indices for j in range(4)]
    np.testing.assert_allclose(actual, reference[rank], rtol=0, atol=1e-13)
    expect_error(ValueError, "distinct vectors", matrix.vmult, x, x)
    if world.size == 2:
        foreign = api.Vector(d.IndexSet(4, range(4)), comm=MPI.COMM_SELF)
        expect_error(ValueError, "compatible communicators", matrix.vmult, y, foreign)
        foreign.close()
        bad_owned = d.IndexSet(5 if rank == 0 else 4, indices)
        expect_error(ValueError, "common global size", x.reinit, bad_owned)
        backwards = d.IndexSet(4, range(2 * (1 - rank), 2 * (1 - rank) + 2))
        expect_error(ValueError, "communicator rank order", x.reinit, backwards)

    expect_error(ValueError, "sparsity shape", matrix.reinit, owned, owned, shape_error)
    np.testing.assert_array_equal(y.local_values(), actual[6 + width:6 + 2 * width])
    dynamic = d.DynamicSparsityPattern(4, 4)
    d.DoFTools.make_sparsity_pattern(space.dof_handler, dynamic)
    matrix.reinit(owned, owned, dynamic)
    matrix.vmult(y, x)
    np.testing.assert_array_equal(y.local_values(), np.zeros(width))

    rows = d.IndexSet(2, range(2 * rank // world.size, 2 * (rank + 1) // world.size))
    columns = d.IndexSet(3, range(3 * rank // world.size, 3 * (rank + 1) // world.size))
    rectangular = api.SparseMatrix(rows, columns, d.DynamicSparsityPattern(2, 3))
    assert rectangular.shape == (2, 3)
    assert rectangular.local_shape == (len(rows), len(columns))
    x.reinit(columns)
    y.reinit(rows)
    rectangular.vmult(y, x)
    np.testing.assert_array_equal(y.local_values(), np.zeros(len(rows)))
    rectangular.close()

    sparse_owned = d.IndexSet(1, [0] if rank == 0 else [])
    x.reinit(sparse_owned)
    assert x.size == 1 and x.local_size == (rank == 0)
    np.testing.assert_array_equal(x.local_values(), [0.] if rank == 0 else [])
    if rank == world.size - 1:
        x.add(0, 3.)
    x.compress(op.add)
    assert x.l2_norm() == 3.
    y.close()
    matrix.close()
    x.close()
    expect_error(RuntimeError, "closed", x.local_values)
    api.finalize()
    assert not MPI.Is_finalized()
    expect_error(RuntimeError, "already been finalized", api.initialize)
    assert "petsc4py.PETSc" not in sys.modules


def main():
    import_order, reference_path = sys.argv[1:]
    if import_order == "dealii-first":
        import dealii as d

        assert "mpi4py.MPI" not in sys.modules
        import mpi4py

        mpi4py.rc.initialize = False
        mpi4py.rc.finalize = False
        from mpi4py import MPI

        assert not MPI.Is_initialized()
        expect_error(RuntimeError, "initialized and active", d.PETScWrappers.MPI.initialize,
                     comm=MPI.COMM_WORLD)
        MPI.Init()
    else:
        from mpi4py import MPI
        import dealii as d

    world = MPI.COMM_WORLD
    try:
        exercise(d, MPI, world, np.loadtxt(reference_path, ndmin=2))
        print(f"MPI rank {world.rank}/{world.size}: PETSc matches the native reference", flush=True)
        if import_order == "dealii-first":
            MPI.Finalize()
    except BaseException:
        traceback.print_exc()
        if not MPI.Is_finalized():
            world.Abort(1)
        raise


if __name__ == "__main__":
    main()
