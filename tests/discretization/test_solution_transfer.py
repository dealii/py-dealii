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


@pytest.mark.parametrize("change,count", [("refine", 8), ("coarsen", 2), ("mixed", 8)])
def test_adapt_transfers_two_time_levels_with_one_mesh_transition(monkeypatch, change, count):
    mesh, old = square(2, refined=change != "refine")
    points = support_points(old)
    previous = d.Function(old).assign(polynomial(2, points))
    current = d.Function(old).assign(4. - 2. * polynomial(2, points))
    old_cell = next(iter(old.active_cells()))
    handler = old.dof_handler
    counts = dict(prepare=0, execute=0, distribute=0)

    def track(owner, method, event):
        original = getattr(owner, method)

        def counted(*args, **kwargs):
            counts[event] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(owner, method, counted)

    track(mesh, "prepare_coarsening_and_refinement", "prepare")
    track(mesh, "execute_coarsening_and_refinement", "execute")
    track(handler, "distribute_dofs", "distribute")
    mark(mesh, change)
    previous_new, current_new = d.Dimensions(2).adapt(previous, current)

    assert counts == dict(prepare=1, execute=1, distribute=1)
    assert mesh.n_active_cells() == count
    destination = previous_new.function_space
    assert destination is current_new.function_space
    assert destination.triangulation is mesh
    assert destination.dof_handler is handler
    expected = polynomial(2, support_points(destination))
    np.testing.assert_allclose(previous_new.snapshot()[1], expected, atol=ATOL, rtol=0.)
    np.testing.assert_allclose(current_new.snapshot()[1], 4. - 2. * expected, atol=ATOL, rtol=0.)
    with pytest.raises(ValueError, match="stale"):
        previous.snapshot()
    with pytest.raises(ValueError, match="stale|changed"):
        old_cell.dof_indices

    reference_mesh, reference_old = square(2, refined=change != "refine")
    reference = d.Function(reference_old).assign(polynomial(2, support_points(reference_old)))
    mark(reference_mesh, change)
    transfer = prepare(reference_mesh, reference)
    reference_mesh.execute_coarsening_and_refinement()
    reference_new = transfer.interpolate(rebuild(reference_old))
    np.testing.assert_allclose(previous_new.snapshot()[1], reference_new.snapshot()[1],
                               atol=ATOL, rtol=0.)


def test_adapt_without_flags_returns_independent_fields_without_redistributing():
    mesh, space = square()
    source = d.Function(space).assign(polynomial(1, support_points(space)))
    generations = mesh.generation, space.dof_handler.layout_generation
    values = source.snapshot()[1]
    copy = d.adapt(source)
    assert isinstance(copy, d.Function)
    assert copy is not source and copy.function_space is space
    assert generations == (mesh.generation, space.dof_handler.layout_generation)
    np.testing.assert_array_equal(copy.snapshot()[1], values)
    copy.assign(np.zeros_like(values))
    np.testing.assert_array_equal(source.snapshot()[1], values)


def test_adapt_preflight_rejects_bad_inputs_before_mesh_execution():
    mesh, space = square()
    _, foreign = square()
    source = d.Function(space)
    mark(mesh, "refine")
    generations = mesh.generation, space.dof_handler.layout_generation
    with pytest.raises(TypeError, match="one or more"):
        d.adapt()
    with pytest.raises(TypeError, match="one or more"):
        d.adapt(mesh, source)
    with pytest.raises(ValueError, match="same triangulation"):
        d.adapt(source, d.Function(foreign))
    with pytest.raises(TypeError, match="conditions on the destination space"):
        d.adapt(source, bcs=[d.DirichletBC(space, 2., 2)])
    second = d.Function(space)
    with second.edit():
        with pytest.raises(RuntimeError, match="being edited"):
            d.adapt(source, second)
    assert (mesh.generation, space.dof_handler.layout_generation) == generations
    assert all(cell.refine_flag for cell in mesh.active_cells())
    d.adapt(source)
    with pytest.raises(ValueError, match="stale"):
        d.adapt(source)


def test_adapt_destination_boundary_factory_and_post_execution_failure():
    mesh, space = square(refined=True)
    field = d.Function(space).assign(polynomial(1, support_points(space)))
    x, _ = ufl.SpatialCoordinate(mesh)
    mark(mesh, "mixed")
    adapted = d.adapt(field, bcs=lambda new: [d.DirichletBC(new, 7. + x, 2)])
    coordinates = support_points(adapted.function_space)
    bottom = coordinates[:, 1] == 0.
    np.testing.assert_allclose(adapted.snapshot()[1][bottom], 7. + coordinates[bottom, 0],
                               atol=ATOL, rtol=0.)

    destination = adapted.function_space
    mark(mesh, "refine")
    before = mesh.generation

    def invalid_boundary(_):
        raise ValueError("destination boundary failed")

    with pytest.raises(RuntimeError, match="executed the mesh change") as failure:
        d.adapt(adapted, bcs=invalid_boundary)
    assert isinstance(failure.value.__cause__, ValueError)
    assert mesh.generation == before + 1
    with pytest.raises(ValueError, match="stale"):
        adapted.snapshot()
    recovered = d.FunctionSpace(mesh, destination.finite_element, destination.dof_handler)
    mark(mesh, "refine")
    assert d.adapt(d.Function(recovered)).function_space.triangulation is mesh


def test_adapt_can_retry_after_a_transfer_preparation_exception(monkeypatch):
    mesh, space = square()
    other = d.FunctionSpace(mesh, "Q", 2)
    first, second = d.Function(space), d.Function(other)
    mark(mesh, "refine")
    before = mesh.generation
    original = d.SolutionTransfer._prepare_many_values

    def prepare_one(transfer, values):
        if transfer._source is second:
            raise RuntimeError("second preparation failed")
        original(transfer, values)

    with monkeypatch.context() as patch:
        patch.setattr(d.SolutionTransfer, "_prepare_many_values", prepare_one)
        with pytest.raises(RuntimeError, match="second preparation failed"):
            d.adapt(first, second)
    assert mesh.generation == before
    first_new, second_new = d.adapt(first, second)
    assert first_new.function_space.dof_handler is space.dof_handler
    assert second_new.function_space.dof_handler is other.dof_handler
    assert mesh.generation == before + 1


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
        d.SolutionTransfer(d.Function(d.FunctionSpace(mesh, "DG", 1)))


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


def _sample_adapt_field(space, scale, shift):
    points = support_points(space)
    values = scale * polynomial(space.finite_element.degree, points) + shift
    if not space.ufl_element().reference_value_shape:
        return values
    result = np.empty(space.n_dofs)
    for cell in space.active_cells():
        indices = cell.dof_indices
        components = np.arange(len(indices)) % space.finite_element.n_components
        result[indices] = (1. - 3. * components) * values[indices] + components
    return result


def _mixed_transfer_fields(refined):
    mesh, q1 = square(refined=refined)
    q2 = d.FunctionSpace(mesh, "Q", 2)
    displacement = d.VectorFunctionSpace(mesh, "Q", 2)
    other = d.FunctionSpace(mesh, "Q", 2)
    d.DoFRenumbering.Cuthill_McKee(other.dof_handler)
    other = d.FunctionSpace(mesh, other.finite_element, other.dof_handler)
    assert q2.n_dofs == other.n_dofs
    assert not np.array_equal(support_points(q2), support_points(other))
    parameters = ((2., 1.), (1., 3.), (-1., 2.), (0.5, 4.), (3., -2.))
    fields = tuple(
        d.Function(space).assign(_sample_adapt_field(space, *parameter))
        for space, parameter in zip((displacement, q2, q1, other, q2), parameters, strict=True)
    )
    return mesh, fields, parameters


@pytest.mark.parametrize("change", ["refine", "coarsen", "mixed"])
def test_adapt_batches_vector_and_independent_handler_fields(monkeypatch, change):
    mesh, sources, parameters = _mixed_transfer_fields(refined=change != "refine")
    handlers = [field.function_space.dof_handler for field in sources]
    revisions = [handler.layout_generation for handler in handlers]
    initial_generation = mesh.generation
    batches = []
    prepare_group = d.SolutionTransfer._prepare_many_values

    def track(transfer, values):
        batches.append((transfer._source.function_space.dof_handler, len(values)))
        prepare_group(transfer, values)

    monkeypatch.setattr(d.SolutionTransfer, "_prepare_many_values", track)
    mark(mesh, change)
    fields = d.adapt(*sources)

    assert batches == [(handlers[0], 1), (handlers[1], 2), (handlers[2], 1), (handlers[3], 1)]
    assert mesh.generation == initial_generation + 1
    assert [handler.layout_generation for handler in handlers] == [revision + 1 for revision in revisions]
    assert [field.function_space.dof_handler for field in fields] == handlers
    assert fields[1].function_space is fields[4].function_space

    ref_mesh, ref_sources, _ = _mixed_transfer_fields(refined=change != "refine")
    ref_transfers = [d.SolutionTransfer(field) for field in ref_sources]
    mark(ref_mesh, change)
    ref_mesh.prepare_coarsening_and_refinement()
    for transfer in ref_transfers:
        transfer.prepare()
    ref_mesh.execute_coarsening_and_refinement()
    ref_destinations = {}
    for field in ref_sources:
        space = field.function_space
        if space.dof_handler not in ref_destinations:
            ref_destinations[space.dof_handler] = rebuild(space)
    for field, transfer, ref_source, parameter in zip(
        fields, ref_transfers, ref_sources, parameters, strict=True
    ):
        reference = transfer.interpolate(ref_destinations[ref_source.function_space.dof_handler])
        values = field.snapshot()[1]
        np.testing.assert_allclose(values, reference.snapshot()[1], atol=ATOL, rtol=0.)
        np.testing.assert_allclose(
            values, _sample_adapt_field(field.function_space, *parameter), atol=ATOL, rtol=0.,
        )


def test_adapt_boundary_factories_per_field_and_component():
    mesh, temperature = square()
    displacement = d.VectorFunctionSpace(mesh, "Q", 2)
    positions = [d.Function(displacement), d.Function(temperature), d.Function(temperature)]
    mark(mesh, "refine")
    calls = []

    def x_component(space):
        calls.append(space)
        return [d.DirichletBC(space, (4., 9.), 2, components=(0,))]

    def prescribed_temperature(space):
        calls.append(space)
        return [d.DirichletBC(space, 3., 2)]

    u, hot, cold = d.adapt(*positions, bcs=(x_component, prescribed_temperature, None))
    assert calls == [u.function_space, hot.function_space]
    assert hot.function_space is cold.function_space
    np.testing.assert_allclose(u.at((.25, 0.)), [4., 0.], atol=ATOL, rtol=0.)
    assert hot.at((.25, 0.)) == pytest.approx(3., abs=ATOL)
    assert cold.at((.25, 0.)) == pytest.approx(0., abs=ATOL)


def test_adapt_preserves_single_component_vector_shape():
    mesh, _ = square()
    space = d.VectorFunctionSpace(mesh, "Q", 2, components=1)
    source = d.Function(space).assign(_sample_adapt_field(space, 1., 0.))
    mark(mesh, "refine")
    field = d.adapt(source)
    assert field.function_space.ufl_element().reference_value_shape == (1,)
    assert field.ufl_shape == (1,)
    np.testing.assert_allclose(
        field.snapshot()[1], _sample_adapt_field(field.function_space, 1., 0.),
        atol=ATOL, rtol=0.,
    )


def test_adapt_rejects_unsupported_second_handler_before_preparation():
    mesh, supported = square()
    unsupported = d.FunctionSpace(mesh, "DG", 1)
    mark(mesh, "refine")
    generation = mesh.generation
    revisions = [space.dof_handler.layout_generation for space in (supported, unsupported)]
    with pytest.raises(ValueError, match="continuous scalar or vector FE_Q"):
        d.adapt(d.Function(supported), d.Function(unsupported))
    assert mesh.generation == generation
    assert [space.dof_handler.layout_generation for space in (supported, unsupported)] == revisions
    assert all(cell.refine_flag for cell in mesh.active_cells())
