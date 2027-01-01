"""Check geometric edits and vertex-wise Q1 motion on the installed runtime."""

import numpy as np
import pytest

import dealii as d

pytest.importorskip("dealii._native")


def vertices(mesh):
    with mesh.edit_vertices() as coordinates:
        return coordinates.copy()


def rectangle(api):
    mesh = api.Triangulation()
    dim = api.dim
    api.GridGenerator.subdivided_hyper_rectangle(
        mesh, [2] + [1] * (dim - 1), [0.] * dim, [2.] + [1.] * (dim - 1),
    )
    return mesh


def displacement(positions):
    shifts = np.full_like(positions, .1)
    shifts[:, 0] += .2 * positions[:, 0] + .1 * positions[:, 1]
    return shifts


@pytest.mark.parametrize("dim", [2, 3])
def test_move_and_vertex_edit_are_equivalent_and_preserve_layout(dim):
    api = d.Dimensions(dim)
    mesh = rectangle(api)
    independent = rectangle(api)
    original = vertices(mesh)
    mesh_generation, geometry_generation = mesh.generation, mesh.geometry_generation

    space = api.VectorFunctionSpace(mesh, "Q", 1)
    du = api.Function(space)
    dh = space.dof_handler
    layout_generation = dh.layout_generation
    field_nodes = api.DoFTools.map_dofs_to_support_points(dh)
    field_values = displacement(field_nodes)
    with du.edit() as values:
        for cell in space.active_cells():
            for component in range(dim):
                indices = cell.dof_indices[component::dim]
                values[indices] = field_values[indices, component]
    saved = du.snapshot()[1]
    cell = next(iter(dh.active_cells()))
    indices = cell.dof_indices.copy()
    fe = api.FEValues(space, api.QGauss(2))
    fe.reinit(cell)
    old_points = np.array(fe.quadrature_points)
    old_measure = np.sum(fe.JxW)

    api.GridTools.move(mesh, du)
    with independent.edit_vertices() as coordinates:
        coordinates += displacement(coordinates)
    expected = original + displacement(original)
    np.testing.assert_allclose(vertices(mesh), expected, atol=1e-14)
    np.testing.assert_allclose(vertices(independent), expected, atol=1e-14)
    assert mesh.generation == mesh_generation
    assert mesh.geometry_generation == geometry_generation + 1
    assert dh.layout_generation == layout_generation
    np.testing.assert_array_equal(cell.dof_indices, indices)
    np.testing.assert_array_equal(du.snapshot()[1], saved)

    with pytest.raises(ValueError, match="reinit.*geometry"):
        _ = fe.quadrature_points
    fe.reinit(cell)
    np.testing.assert_allclose(fe.quadrature_points, old_points + displacement(old_points),
                               rtol=0., atol=2e-14)
    np.testing.assert_allclose(np.sum(fe.JxW), old_measure * 1.2, rtol=0., atol=2e-14)

    with pytest.raises(ValueError, match="different triangulation"):
        api.GridTools.move(independent, du)
    scalar = api.Function(api.FunctionSpace(mesh, "Q", 1))
    with pytest.raises(ValueError, match="vector FE_Q"):
        api.GridTools.move(mesh, scalar)


def test_failed_edits_roll_back_and_escaped_arrays_are_detached():
    mesh = rectangle(d.Dimensions(2))
    original = vertices(mesh)
    revision = mesh.geometry_generation
    with pytest.raises(RuntimeError, match="rollback"):
        with mesh.edit_vertices() as points:
            points += 10.
            raise RuntimeError("rollback")
    with pytest.raises(ValueError, match="invert|degenerate"):
        with mesh.edit_vertices() as points:
            points[:, 0] *= -1.
    with pytest.raises(ValueError, match="finite"):
        with mesh.edit_vertices() as points:
            points[0, 0] = np.inf
    with pytest.raises(ValueError, match="shape"):
        with mesh.edit_vertices() as points:
            points.shape = (-1,)
    assert mesh.geometry_generation == revision
    np.testing.assert_array_equal(vertices(mesh), original)

    with mesh.edit_vertices() as edited:
        with pytest.raises(RuntimeError, match="already being edited"):
            with mesh.edit_vertices():
                pass
        edited += 1.
    edited += 10.
    np.testing.assert_array_equal(vertices(mesh), original + 1.)
    assert mesh.geometry_generation == revision + 1


def test_geometry_edit_keeps_cell_data_and_invalidates_mapping_cache():
    mesh = rectangle(d.Dimensions(2))
    field = d.Function(d.FunctionSpace(mesh, "Q", 1))
    nodes = d.DoFTools.map_dofs_to_support_points(field.function_space.dof_handler)
    field.assign(nodes[:, 0])
    data = d.CellData(mesh, [3., 9.])
    cached = d.MappingQCache(2)
    mapping = d.MappingQ(2)
    cached.initialize(mapping, mesh)
    assert field.at((.4, .4), mapping=cached) == pytest.approx(.4)
    with mesh.edit_vertices() as points:
        points += [1., 0.]
    assert data[next(iter(mesh.active_cells()))] == pytest.approx(3.)
    with pytest.raises(ValueError, match="stale|changed"):
        field.at((1.4, .4), mapping=cached)
    assert field.at((1.4, .4)) == pytest.approx(.4)
    cached.initialize(mapping, mesh)
    assert field.at((1.4, .4), mapping=cached) == pytest.approx(.4)


def test_triangle_vertex_edit_checks_orientation():
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(
        mesh, [1, 1], (0., 0.), (1., 1.),
    )
    with mesh.edit_vertices() as points:
        points[:, 0] *= 2.
    assert sum(cell.measure for cell in mesh.active_cells()) == pytest.approx(2.)
    with pytest.raises(ValueError, match="invert|degenerate"):
        with mesh.edit_vertices() as points:
            points[:, 1] = 0.
    assert sum(cell.measure for cell in mesh.active_cells()) == pytest.approx(2.)
