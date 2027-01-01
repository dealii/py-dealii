"""Compare distinct coefficient layouts against direct native FEValues loops."""

import numpy as np
import pytest
import ufl

import dealii as d
from dealii.assembly import _native_kernel
from dealii.quadrature import _native_quadrature

pytest.importorskip("dealii._native")


def rectangle():
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [3, 2], (0., 0.), (3., 1.))
    tria.mark_boundary(lambda center: center[1] == 1., boundary_id=9)
    return tria


def cellwise(field, value):
    with field.edit() as data:
        for cell in field.function_space.active_cells():
            data[cell.dof_indices] = value(*cell.center)


def matrix_data(matrix):
    return np.array([[matrix.el(i, j) for j in range(matrix.shape[1])]
                     for i in range(matrix.shape[0])])


def matched_evaluators(fields, rule, *, exterior):
    constructor = d.FEFaceValues if exterior else d.FEValues
    return tuple((constructor(field.function_space, rule),
                  {cell.id: cell for cell in field.function_space.active_cells()})
                 for field in fields)


def field_samples(cell, fields, prepared, face=None):
    samples = []
    for field, (evaluator, cells) in zip(fields, prepared, strict=True):
        source = cells[cell.id]
        if face is None:
            evaluator.reinit(source)
        else:
            evaluator.reinit(source, face)
        samples.append(evaluator.get_function_values(field))
    return (*samples, prepared[-1][0].get_function_gradients(fields[-1])[:, 0])


def independent_tensors(space, fields, rule):
    volume = d.FEValues(space, rule)
    surface = d.FEFaceValues(space, rule)
    cell_evaluators = matched_evaluators(fields, rule, exterior=False)
    face_evaluators = matched_evaluators(fields, rule, exterior=True)
    mass = np.zeros((space.n_dofs, space.n_dofs))
    boundary = np.zeros_like(mass)
    load = np.zeros(space.n_dofs)
    boundary_load = np.zeros_like(load)
    for cell in space.active_cells():
        index = cell.dof_indices
        block = np.ix_(index, index)
        volume.reinit(cell)
        s, t, q, q_x = field_samples(cell, fields, cell_evaluators)
        weight = s + 0.3 * t + q + 0.2 * q_x
        phi, gradients, JxW = volume.shape_values, volume.shape_gradients, volume.JxW
        mass[block] += np.einsum("q,qi,qj->ij", JxW * weight, phi, phi)
        mass[block] += 0.1 * np.einsum("q,qia,qja->ij", JxW, gradients, gradients)
        load[index] += phi.T @ (JxW * (weight + 0.3))
        for number, face in enumerate(cell.faces()):
            if not face.at_boundary or face.boundary_id != 9:
                continue
            surface.reinit(cell, number)
            s, t, q, _ = field_samples(cell, fields, face_evaluators, number)
            phi, JxW = surface.shape_values, surface.JxW
            boundary[block] += np.einsum("q,qi,qj->ij", JxW * (0.25 * s + 0.1 * t + q), phi, phi)
            boundary_load[index] += phi.T @ (JxW * (s - 0.5 * t))
    return mass, boundary, load, boundary_load


def create_fields(tria):
    first, second = (d.Function(d.FunctionSpace(tria, "DG", 0)) for _ in range(2))
    cellwise(first, lambda x, y: 1.1 + 0.5 * x + 0.25 * y)
    cellwise(second, lambda x, y: 2.0 - 0.2 * x + 0.7 * y)
    fe = d.FE_Q(1)
    handler = d.DoFHandler(tria)
    handler.distribute_dofs(fe)
    permutation = d.DoFRenumbering.Cuthill_McKee(handler)
    assert np.any(permutation != np.arange(handler.n_dofs()))
    renumbered = d.Function(d.FunctionSpace(tria, fe, handler))
    x, y = d.DoFTools.map_dofs_to_support_points(handler).T
    renumbered.assign(1.0 + x / 7.0 - y / 4.0)
    return first, second, renumbered


def test_cell_and_marked_exterior_use_each_coefficients_native_numbering(tmp_path):
    mesh = rectangle()
    space = d.FunctionSpace(mesh, "Q", 1)
    s, t, q = fields = create_fields(mesh)
    assert len({field.function_space.dof_handler for field in fields}) == 3
    assert all(field.function_space.dof_handler is not space.dof_handler for field in fields)
    u, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    weight = s + 0.3 * t + q + 0.2 * q.dx(0)
    stiffness = (weight * u * v + 0.1 * ufl.inner(ufl.grad(u), ufl.grad(v))) * ufl.dx
    trace = (0.25 * s + 0.1 * t + q) * u * v * ufl.ds(9)
    linear = (weight + 0.3) * v * ufl.dx
    linear_trace = (s - 0.5 * t) * v * ufl.ds(9)
    rule = d.QGauss(3)
    options = dict(quadrature=rule, cache_dir=tmp_path)
    bound = d.Dimensions(2).bind_form(stiffness + trace, cache_dir=tmp_path)
    local = d.LocalAssembler(stiffness + trace, linear + linear_trace, **options)

    mass, boundary, load, boundary_load = independent_tensors(space, fields, rule)
    np.testing.assert_allclose(matrix_data(d.assemble(stiffness, **options)), mass, rtol=0., atol=3e-13)
    np.testing.assert_allclose(matrix_data(d.assemble(trace, **options)), boundary, rtol=0., atol=3e-13)
    np.testing.assert_allclose(matrix_data(d.assemble(bound, quadrature=rule)), mass + boundary,
                               rtol=0., atol=3e-13)
    np.testing.assert_allclose(d.assemble(linear_trace, **options), boundary_load, rtol=0., atol=3e-13)

    # The explicit constraints deliberately use the target layout, not either
    # coefficient layout. Compare the reduced result with dense lifting.
    constraints = d.AffineConstraints(space.dof_handler)
    constraints.add_constraint(0, [(1, 0.25)], inhomogeneity=0.4)
    constraints.close()
    free = np.arange(1, space.n_dofs)
    expansion = np.eye(space.n_dofs)[:, free]
    expansion[0, 0] = 0.25
    lift = np.zeros(space.n_dofs)
    lift[0] = 0.4
    matrix, rhs = mass + boundary, load + boundary_load
    reduced = expansion.T @ matrix @ expansion
    lifted = expansion.T @ (rhs - matrix @ lift)
    system = d.assemble_system(stiffness + trace, linear + linear_trace, constraints=constraints,
                               **options)
    np.testing.assert_allclose(matrix_data(system.matrix)[np.ix_(free, free)], reduced,
                               rtol=0., atol=4e-13)
    np.testing.assert_allclose(system.rhs[free], lifted, rtol=0., atol=4e-13)
    solution = d.Function(space)
    assert d.solve(system, solution).converged
    np.testing.assert_allclose(solution.snapshot()[1], expansion @ np.linalg.solve(reduced, lifted) + lift,
                               rtol=0., atol=3e-12)

    cellwise(s, lambda x, y: 3.0 - 0.3 * x + 0.4 * y)
    updated_mass, updated_boundary, updated_load, updated_boundary_load = independent_tensors(
        space, fields, rule,
    )
    updated = matrix_data(d.assemble(bound, quadrature=rule))
    np.testing.assert_allclose(updated, updated_mass + updated_boundary, rtol=0., atol=3e-13)
    assert np.max(np.abs(updated - matrix)) > 1e-2
    workstream = local.assemble_workstream(d.Dimensions(2).prepare_constraints(space))
    np.testing.assert_allclose(matrix_data(workstream.matrix), updated, rtol=0., atol=3e-13)
    np.testing.assert_allclose(workstream.rhs, updated_load + updated_boundary_load,
                               rtol=0., atol=3e-13)


def test_reject_stale_coefficients_unrelated_meshes_and_distinct_argument_layouts(tmp_path):
    mesh = rectangle()
    target = d.FunctionSpace(mesh, "Q", 1)
    coefficient = d.Function(d.FunctionSpace(mesh, "DG", 0))
    v = ufl.TestFunction(target)
    bound = d.Dimensions(2).bind_form(coefficient * v * ufl.dx, cache_dir=tmp_path)
    local = d.LocalAssembler(bound)
    cell = next(iter(target.active_cells()))
    local.cell(cell)
    kernel = _native_kernel(bound.prepare(), reference_space=target)
    handler = coefficient.function_space.dof_handler
    handler.distribute_dofs(coefficient.function_space.finite_element)
    with pytest.raises(ValueError, match="stale"):
        d.assemble(bound)
    with pytest.raises(ValueError, match="stale"):
        local.cell(cell)
    with pytest.raises(ValueError, match="stale DoF layout"):
        d._native.assemble_form(target.dof_handler._handle, mesh.get_default_mapping(),
                                _native_quadrature(d.QGauss(2)), kernel)

    foreign = rectangle()
    assert foreign.n_active_cells() == mesh.n_active_cells()
    field = d.Function(d.FunctionSpace(foreign, "DG", 0))
    with pytest.raises(ValueError, match="domain|triangulation"):
        d.assemble(field * v * ufl.dx(domain=mesh), cache_dir=tmp_path)

    other = d.FunctionSpace(mesh, "Q", 1)
    with pytest.raises(ValueError, match="same DoF handler"):
        d.assemble(ufl.TrialFunction(other) * v * ufl.dx, cache_dir=tmp_path)


def test_volume_supports_scalar_q_and_dgq_in_three_dimensions(tmp_path):
    api = d.Dimensions(3)
    mesh = api.Triangulation()
    api.GridGenerator.subdivided_hyper_rectangle(mesh, [2, 1, 1], (0., 0., 0.), (4., 1., 1.))
    space = api.FunctionSpace(mesh, "Q", 1)
    coefficient = api.Function(api.FunctionSpace(mesh, "DG", 0))
    with coefficient.edit() as values:
        for cell in coefficient.function_space.active_cells():
            values[cell.dof_indices] = 1. + cell.center[0]
    result = api.assemble(coefficient * ufl.TestFunction(space) * ufl.dx, cache_dir=tmp_path)
    assert result.sum() == pytest.approx(12., abs=1e-13, rel=0.)
