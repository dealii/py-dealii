import numpy as np
import pytest
import ufl

import dealii as d
from dealii.assembly import assemble_tangent
from dealii.binding import bind_form
from dealii.model.objects import _native


def test_renumbering_rebuilds_operators_in_the_new_order(tmp_path):
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(
        tria, [2, 3], (1., 2.), (3., 5.), colorize=True
    )
    space = d.FunctionSpace(tria, "Q", 2)
    dh = space.dof_handler
    element = space.finite_element
    size = space.n_dofs
    generation = dh.layout_generation
    geometry = tria.generation, tria.n_active_cells(), tria.boundary_ids()
    cells = list(tria.active_cells())
    centers = np.array([cell.center for cell in cells])
    dof_cells = list(space.active_cells())
    cell_indices_before = [cell.dof_indices for cell in dof_cells]
    cursor = iter(dh.active_cells())
    points_before = d.DoFTools.map_dofs_to_support_points(dh)
    options = dict(quadrature=d.QGauss(3), cache_dir=tmp_path)
    methods = ("matrix_free", "fe_values")

    def forms(V):
        x, y = ufl.SpatialCoordinate(V.ufl_domain())
        u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
        a = (ufl.inner(ufl.grad(u), ufl.grad(v)) + (1 + x) * u * v) * ufl.dx
        L = (x + 2 * y) * v * ufl.dx
        return a, L, [d.DirichletBC(V, 0.25 + 0.1 * y, 0)]

    other_space = d.FunctionSpace(tria, "Q", 2)
    other_generation = other_space.dof_handler.layout_generation
    other_matrix = d.assemble(forms(other_space)[0], **options)

    direction = d.Function(space)
    values = np.random.default_rng(42).normal(size=size)
    direction.assign(values)
    evaluator = d.FEValues(space, options["quadrature"])
    evaluator.reinit(dof_cells[0])
    samples = evaluator.get_function_values(direction)
    a, L, bcs = forms(space)
    bound = bind_form(a, cache_dir=tmp_path)
    prepared = bound.prepare()
    raw = d.assemble(bound, **options)
    system = d.assemble_system(a, L, bcs, **options)
    builder = d.SystemAssembler(space, bcs)
    finished_builder = d.SystemAssembler(space, bcs)
    local_size = cell_indices_before[0].size
    finished_builder.add(dof_cells[0], np.eye(local_size), np.ones(local_size))
    local_system = finished_builder.finalize()
    tangent = assemble_tangent(bound, system.constraints, **options)
    raw_product = raw.vmult(values.tolist())
    system_product = system.matrix.vmult(values.tolist())
    actions = [d.apply(a, direction, bcs, method=method, **options) for method in methods]

    permutation = d.Dimensions(2).DoFRenumbering.Cuthill_McKee(dh)
    assert dh.layout_generation == generation + 1
    assert dh.n_dofs() == size
    assert dh.finite_element is element
    assert (tria.generation, tria.n_active_cells(), tria.boundary_ids()) == geometry
    np.testing.assert_array_equal([cell.center for cell in cells], centers)
    points_after = d.DoFTools.map_dofs_to_support_points(dh)
    np.testing.assert_allclose(points_after[permutation], points_before, rtol=0, atol=1e-14)
    assert other_space.dof_handler.layout_generation == other_generation
    assert other_space.n_dofs == size
    np.testing.assert_array_equal(other_matrix.vmult(values.tolist()), raw_product)

    for read in (
        lambda: space.n_dofs,
        direction.snapshot,
        lambda: dof_cells[0].dof_indices,
        lambda: dof_cells[0].get_dof_values(direction),
        lambda: next(cursor),
        lambda: evaluator.JxW,
        builder.finalize,
        bound.prepare,
        prepared.validate_layout,
        lambda: system.constraints.is_constrained(0),
        lambda: raw.el(0, 0),
        lambda: tangent.shape,
        lambda: system.matrix.vmult(values.tolist()),
        lambda: local_system.matrix.vmult(values.tolist()),
    ):
        with pytest.raises(ValueError, match="stale"):
            read()
    for method in methods:
        with pytest.raises(ValueError, match="stale"):
            d.apply(a, direction, bcs, method=method, **options)

    new_space = d.FunctionSpace(tria, element, dh)
    new_direction = d.Function(new_space)
    reordered = np.empty_like(values)
    reordered[permutation] = values
    new_direction.assign(reordered)
    for cell, before in zip(new_space.active_cells(), cell_indices_before, strict=True):
        np.testing.assert_array_equal(cell.dof_indices, permutation[before])
        np.testing.assert_array_equal(cell.get_dof_values(new_direction), values[before])
    a, L, bcs = forms(new_space)
    new_raw = d.assemble(a, **options)
    new_system = d.assemble_system(a, L, bcs, **options)
    with pytest.raises(ValueError, match="stale"):
        d.solve(system, new_direction, backend="gmres")
    with pytest.raises(ValueError, match="matrix.*stale"):
        _native().solve_serial(
            system.matrix, new_system.rhs.tolist(), new_system.constraints, "gmres"
        )

    tol = dict(rtol=2e-13, atol=2e-13)
    new_evaluator = d.FEValues(new_space, options["quadrature"])
    new_evaluator.reinit(next(iter(new_space.active_cells())))
    np.testing.assert_allclose(new_evaluator.get_function_values(new_direction), samples, **tol)
    np.testing.assert_allclose(np.asarray(new_raw.vmult(reordered.tolist()))[permutation],
                               raw_product, **tol)
    np.testing.assert_allclose(new_system.rhs[permutation], system.rhs, **tol)
    np.testing.assert_allclose(
        np.asarray(new_system.matrix.vmult(reordered.tolist()))[permutation],
        system_product, **tol
    )
    for method, before in zip(methods, actions):
        after = d.apply(a, new_direction, bcs, method=method, **options)
        np.testing.assert_allclose(after[permutation], before, **tol)


def test_renumbering_rejects_an_invalid_handler_without_advancing_its_layout():
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [2, 3], (0., 0.), (1., 1.))
    dh = d.DoFHandler(tria)
    renumber = d.DoFRenumbering.Cuthill_McKee
    with pytest.raises(TypeError, match="DoFHandler"):
        renumber(tria)
    generation = dh.layout_generation
    with pytest.raises(ValueError, match="Distribute|distribute"):
        renumber(dh)
    assert dh.layout_generation == generation

    element = d.FE_Q(1)
    dh.distribute_dofs(element)
    tria.refine_global(1)
    generation, mesh_generation = dh.layout_generation, tria.generation
    with pytest.raises(ValueError, match="mesh changed"):
        renumber(dh)
    assert (dh.layout_generation, tria.generation) == (generation, mesh_generation)
    dh.distribute_dofs(element)
    assert renumber(dh).size == dh.n_dofs()


def test_renumbering_reports_unavailable_context():
    with pytest.raises(NotImplementedError, match=r"Cuthill_McKee.*\(2, 3\)"):
        d.Dimensions(2, 3).DoFRenumbering.Cuthill_McKee(None)
