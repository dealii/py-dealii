"""Transfer fields through public adaptation, layout and constraint APIs."""

import gc
import weakref

import numpy as np
import pytest
import ufl

import dealii as d


ATOL = 1e-13


def square(degree=1, refined=False):
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(
        mesh, [2, 1], (0., 0.), (1., 1.), colorize=True,
    )
    if refined:
        mesh.refine_global(1)
    return mesh, d.FunctionSpace(mesh, "Q", degree)


def polynomial(degree, points):
    x, y = points.T
    linear = 1 + 2*x - 3*y
    return linear if degree == 1 else linear + x*x + x*y + 2*y*y


def support_points(space):
    return d.DoFTools.map_dofs_to_support_points(space.dof_handler)


def mark(mesh, change):
    for cell in mesh.active_cells():
        x, y = cell.center
        if change == "coarsen" or (change == "mixed" and x < .5):
            cell.set_coarsen_flag()
        elif change == "refine" or (x > .75 and y < .5):
            cell.set_refine_flag()


def rebuild(space, element=None):
    element = space.finite_element if element is None else element
    handler = space.dof_handler
    handler.distribute_dofs(element)
    return d.FunctionSpace(space.triangulation, element, handler)


def prepare(mesh, source):
    transfer = d.SolutionTransfer(source)
    mesh.prepare_coarsening_and_refinement()
    transfer.prepare()
    return transfer


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("change,count", [("refine", 8), ("coarsen", 2), ("mixed", 8)])
def test_transfer_preserves_representable_fields(degree, change, count):
    mesh, old = square(degree, refined=change != "refine")
    field = d.Function(old)
    mark(mesh, change)
    transfer = d.Dimensions(2).SolutionTransfer(field)
    mesh.prepare_coarsening_and_refinement()
    field.assign(polynomial(degree, support_points(old)))
    transfer.prepare()
    field.assign(np.zeros(old.n_dofs))

    mesh.execute_coarsening_and_refinement()
    assert mesh.n_active_cells() == count
    new = rebuild(old)
    result = transfer.interpolate(new)
    assert result is not field and result.function_space is new
    np.testing.assert_allclose(
        result.snapshot()[1], polynomial(degree, support_points(new)), atol=ATOL, rtol=0,
    )
    with pytest.raises(ValueError, match="stale"):
        field.snapshot()
    with pytest.raises(ValueError, match="stale"):
        old.n_dofs
    with pytest.raises(ValueError, match="consumed"):
        transfer.interpolate(new)


@pytest.mark.parametrize("degree", [1, 2])
def test_mixed_transfer_restores_coordinate_bc_and_hanging_continuity(degree):
    mesh, old = square(degree, refined=True)
    source = d.Function(old).assign(polynomial(degree, support_points(old)))
    x, _ = ufl.SpatialCoordinate(mesh)
    mark(mesh, "mixed")
    transfer = prepare(mesh, source)
    mesh.execute_coarsening_and_refinement()
    new = rebuild(old)

    with pytest.raises(ValueError, match="stale"):
        transfer.interpolate(new, bcs=[d.DirichletBC(old, 7 + x, 2)])
    with pytest.raises(ValueError, match="unknown Dirichlet boundary ID"):
        transfer.interpolate(new, bcs=[d.DirichletBC(new, 7 + x, 42)])
    result = transfer.interpolate(new, bcs=[d.DirichletBC(new, 7 + x, 2)])
    coordinates = support_points(new)
    values = result.snapshot()[1]
    bottom = coordinates[:, 1] == 0.
    np.testing.assert_allclose(values[bottom], 7 + coordinates[bottom, 0], atol=ATOL, rtol=0)

    # Compare values on the fine side with the coarse cell's trace at its
    # hanging points. The changed boundary endpoint affects this trace.
    x, y = coordinates.T
    coarse = next(cell for cell in new.active_cells() if cell.center[0] < .5)
    coarse_edge = coarse.dof_indices[x[coarse.dof_indices] == .5]
    assert len(coarse_edge) == degree + 1
    # Q2 has distinct coarse and fine DoFs at the coarse edge midpoint.
    hanging = (x == .5) & ~np.isin(np.arange(new.n_dofs), coarse_edge)
    assert hanging.sum() == 2*degree - 1
    trace = np.polynomial.Polynomial.fit(y[coarse_edge], values[coarse_edge], degree)
    np.testing.assert_allclose(values[hanging], trace(y[hanging]), atol=ATOL, rtol=0)
    assert np.max(np.abs(values[hanging] - polynomial(degree, coordinates[hanging]))) > 1


def test_wrong_order_and_wrong_destination_can_be_corrected():
    mesh, old = square()
    source = d.Function(old)
    transfer = d.SolutionTransfer(source)
    with pytest.raises(ValueError, match="Prepare SolutionTransfer"):
        transfer.interpolate(old)
    with pytest.raises(ValueError, match="Prepare current triangulation flags"):
        transfer.prepare()
    mesh.prepare_coarsening_and_refinement()
    with source.edit():
        with pytest.raises(RuntimeError, match="being edited"):
            transfer.prepare()
    transfer.prepare()
    with pytest.raises(ValueError, match="only be prepared once"):
        transfer.prepare()
    with pytest.raises(ValueError, match="matching executed adaptation"):
        transfer.interpolate(old)
    mesh.execute_coarsening_and_refinement()
    with pytest.raises(ValueError, match="exactly once"):
        transfer.interpolate(old)

    _, unrelated = square()
    with pytest.raises(ValueError, match="original triangulation"):
        transfer.interpolate(unrelated)
    new = rebuild(old)
    # Same mesh, element and DoF count still do not identify the native layout.
    replacement = d.DoFHandler(mesh)
    replacement.distribute_dofs(old.finite_element)
    other = d.FunctionSpace(mesh, old.finite_element, replacement)
    assert other.n_dofs == new.n_dofs
    with pytest.raises(ValueError, match="original DoF handler"):
        transfer.interpolate(other)
    np.testing.assert_array_equal(transfer.interpolate(new).snapshot()[1], np.zeros(new.n_dofs))


@pytest.mark.parametrize(
    "change,message",
    [("mark", "matching executed adaptation"),
     ("global", "matching executed adaptation"),
     ("twice", "matching executed adaptation"),
     ("element", "original finite element"),
     ("redistribute", "exactly once")],
)
def test_skipped_or_changed_generations(change, message):
    mesh, old = square()
    transfer = prepare(mesh, d.Function(old))
    if change == "mark":
        next(iter(mesh.active_cells())).set_refine_flag()
        mesh.prepare_coarsening_and_refinement()
    if change == "global":
        mesh.refine_global(1)
    else:
        mesh.execute_coarsening_and_refinement()
    if change == "twice":
        mesh.execute_coarsening_and_refinement()
    if change == "redistribute":
        rebuild(old)
    new = rebuild(old, d.FE_Q(1) if change == "element" else None)
    with pytest.raises(ValueError, match=message):
        transfer.interpolate(new)


def test_source_redistribution_and_unsupported_elements():
    mesh, old = square()
    transfer = d.SolutionTransfer(d.Function(old))
    rebuild(old)
    mesh.prepare_coarsening_and_refinement()
    with pytest.raises(ValueError, match="stale"):
        transfer.prepare()
    with pytest.raises(ValueError, match="scalar FE_Q"):
        d.SolutionTransfer(d.Function(d.VectorFunctionSpace(mesh, "Q", 1)))


def test_lifetimes_and_cancellation_during_repeated_cycles():
    mesh, old = square()
    source = d.Function(old).assign(np.full(old.n_dofs, 2.))
    second = d.Function(old).assign(np.full(old.n_dofs, 3.))
    source_ref = weakref.ref(source)
    mark(mesh, "refine")
    first_transfer = d.SolutionTransfer(source)
    del source
    gc.collect()
    assert source_ref() is not None
    second_transfer = prepare(mesh, second)
    del second, old
    first_transfer.prepare()
    gc.collect()
    assert source_ref() is None

    # An abandoned prepared transfer must leave no callback on the next change.
    mesh.execute_coarsening_and_refinement()
    previous = second_transfer
    del second_transfer, first_transfer
    gc.collect()
    mesh.execute_coarsening_and_refinement()
    del previous
    gc.collect()

    old = d.FunctionSpace(mesh, "Q", 1)
    for cycle in range(3):
        fields = [d.Function(old).assign(np.full(old.n_dofs, v)) for v in (2., 3., 4.)]
        mark(mesh, "coarsen" if cycle % 2 == 0 else "refine")
        cancelled, first, second = [prepare(mesh, field) for field in fields]
        del cancelled
        gc.collect()
        mesh.execute_coarsening_and_refinement()
        old = rebuild(old)
        # Independent transfers can be consumed in reverse preparation order.
        for transfer, expected in ((second, 4.), (first, 3.)):
            np.testing.assert_allclose(
                transfer.interpolate(old).snapshot()[1], expected, atol=ATOL, rtol=0,
            )
