"""Compare vector-coordinate, callback and discrete boundary data paths."""

import numpy as np
import pytest
import ufl

import dealii as d


def rectangle():
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [2, 1], (-1., 0.), (1., 1.), colorize=True)
    return mesh


def interpolate_source(space, sampler):
    support = d.DoFTools.map_dofs_to_support_points(space.dof_handler)
    field = d.Function(space)
    with field.edit() as data:
        for cell in space.active_cells():
            indices = cell.dof_indices
            components = np.arange(len(indices)) % space.finite_element.n_components
            data[indices] = sampler(support[indices])[np.arange(len(indices)), components]
    return field


def test_step22_sign_trace_agrees_for_three_data_sources():
    mesh = rectangle()
    space = d.VectorFunctionSpace(mesh, "Q", 2)
    x = ufl.SpatialCoordinate(mesh)
    expression = ufl.as_vector((ufl.sign(x[0]), 0))

    def sampler(points):
        return np.column_stack((np.sign(points[:, 0]), np.zeros(len(points))))

    seen = []

    def callback(points):
        seen.append(points.copy())
        return sampler(points)

    source = interpolate_source(space, sampler)
    interpolate = d.VectorTools.interpolate_boundary_values
    expected = dict(interpolate(space.dof_handler, 3, expression))
    assert set(expected.values()) == {-1., 0., 1.}
    assert dict(interpolate(space.dof_handler, 3, callback)) == expected
    assert dict(interpolate(space.dof_handler, 3, source)) == expected
    assert len(seen) == 1 and seen[0].shape == (5, 2)
    assert 0. in seen[0][:, 0]
    assert all(seen[0][:, 1] == 1.)
    for value in (expression, callback, source):
        constraints = d.Dimensions(2).prepare_constraints(space, [d.DirichletBC(space, value, 3)])
        assert {index for index in range(space.n_dofs) if constraints.is_constrained(index)} == expected.keys()
        assert {index: constraints.inhomogeneity(index) for index in expected} == expected

    source.assign(2 * source.snapshot()[1])
    assert dict(interpolate(space.dof_handler, 3, source)) == {i: 2 * value for i, value in expected.items()}


def test_mapped_vector_sources_can_have_different_nodal_layouts():
    mesh = d.Triangulation()
    d.GridGenerator.hyper_ball(mesh)
    incoming = d.VectorFunctionSpace(mesh, "Q", 1)
    target = d.VectorFunctionSpace(mesh, "Q", 2)
    mapping = d.MappingQ1()

    def affine(points):
        x, y = points.T
        return np.column_stack((x - 3 * y, 4 * x + 2 * y + 1))

    source = interpolate_source(incoming, affine)
    x, y = ufl.SpatialCoordinate(mesh)
    expected = dict(d.VectorTools.interpolate_boundary_values(
        target.dof_handler, 0, ufl.as_vector((x - 3 * y, 4 * x + 2 * y + 1)), mapping=mapping,
    ))
    for data in (affine, source):
        actual = dict(d.VectorTools.interpolate_boundary_values(target.dof_handler, 0, data, mapping=mapping))
        assert actual.keys() == expected.keys()
        np.testing.assert_allclose(list(actual.values()), list(expected.values()), atol=5e-13, rtol=0.)


def test_empty_and_invalid_inputs_preserve_checked_layouts():
    mesh = rectangle()
    space = d.VectorFunctionSpace(mesh, "Q", 2)
    dh = space.dof_handler
    interpolate = d.VectorTools.interpolate_boundary_values

    def unexpected(points):
        pytest.fail("an empty boundary must not call the sampler")

    assert dict(interpolate(dh, 42, unexpected)) == {}
    with pytest.raises(ValueError, match="must have shape"):
        interpolate(dh, 3, lambda X: np.zeros(len(X)))
    with pytest.raises(ValueError, match="finite"):
        interpolate(dh, 3, lambda X: np.full((len(X), 2), np.inf))
    foreign = d.VectorFunctionSpace(rectangle(), "Q", 2)
    with pytest.raises(ValueError, match="same triangulation"):
        interpolate(dh, 3, d.Function(foreign))
    compatible = d.VectorFunctionSpace(mesh, "Q", 1)
    source = d.Function(compatible)
    d.DoFRenumbering.Cuthill_McKee(compatible.dof_handler)
    with pytest.raises(ValueError, match="renumbering"):
        interpolate(dh, 3, source)

    def changes_target(points):
        d.DoFRenumbering.Cuthill_McKee(dh)
        return np.zeros((len(points), 2))

    with pytest.raises(ValueError, match="layout changed during"):
        interpolate(dh, 3, changes_target)


def test_component_selection_applies_after_data_validation():
    mesh = rectangle()
    space = d.VectorFunctionSpace(mesh, "Q", 2)
    point = ufl.SpatialCoordinate(mesh)
    expression = ufl.as_vector((ufl.sign(point[0]), 3.))
    mask = d.ComponentMask([False, True])
    interpolate = d.VectorTools.interpolate_boundary_values
    full = dict(interpolate(space.dof_handler, 3, expression))
    selected = dict(interpolate(space.dof_handler, 3, expression, component_mask=mask))
    assert selected == {index: value for index, value in full.items() if value == 3.}
    assert len(selected) == 5
    bc = d.DirichletBC(space, expression, 3, components=(1,))
    constraints = d.Dimensions(2).prepare_constraints(space, [bc])
    assert {index for index in range(space.n_dofs) if constraints.is_constrained(index)} == selected.keys()
    with pytest.raises(ValueError, match="finite"):
        interpolate(space.dof_handler, 3,
                    lambda X: np.column_stack((np.full(len(X), np.nan), np.ones(len(X)))),
                    components=(1,))


def test_one_component_vector_data_preserves_the_component_axis():
    mesh = rectangle()
    space = d.VectorFunctionSpace(mesh, "Q", 2, components=1)
    point = ufl.SpatialCoordinate(mesh)
    expression = ufl.as_vector((point[0] + 2.,))
    sampler = lambda points: points[:, :1] + 2.
    source = interpolate_source(space, sampler)
    interpolate = d.VectorTools.interpolate_boundary_values
    expected = dict(interpolate(space.dof_handler, 3, expression, components=(0,)))
    assert len(expected) == 5
    assert dict(interpolate(space.dof_handler, 3, sampler)) == expected
    assert dict(interpolate(space.dof_handler, 3, source)) == expected
    bc = d.DirichletBC(space, expression, 3)
    constraints = d.Dimensions(2).prepare_constraints(space, [bc])
    assert {index: constraints.inhomogeneity(index) for index in expected} == expected


def test_callback_rejects_reentrant_vertex_motion():
    mesh = rectangle()
    space = d.VectorFunctionSpace(mesh, "Q", 2)
    dh = space.dof_handler
    layout_generation = dh.layout_generation
    geometry_stamp = mesh.geometry_generation

    def moves_mesh(points):
        with mesh.edit_vertices() as coordinates:
            coordinates += [1., 0.]
        return np.ones((len(points), 2))

    with pytest.raises(ValueError, match="geometry changed during"):
        d.VectorTools.interpolate_boundary_values(dh, 3, moves_mesh)
    assert dh.layout_generation == layout_generation
    assert mesh.geometry_generation == geometry_stamp + 1
    refreshed = d.VectorTools.interpolate_boundary_values(
        dh, 3, lambda points: np.column_stack((points[:, 0], np.zeros(len(points)))),
    )
    assert max(refreshed.values()) == 2.
