"""Check arithmetic stress diagnostics and mapped cell means."""

import xml.etree.ElementTree as ET

import numpy as np
import pytest

import dealii as d

pytest.importorskip("dealii._native")


def stress_history(dim=2):
    api = d.Dimensions(dim)
    mesh = api.Triangulation()
    n_cells = [2] + [1] * (dim - 1)
    api.GridGenerator.subdivided_hyper_rectangle(mesh, n_cells, [0.] * dim, n_cells)
    points = [[.2, .4] + [.3] * (dim - 2), [.8, .6] + [.7] * (dim - 2)]
    rule = api.Quadrature(points, [.25, .75])
    history = api.QuadratureData(mesh, rule, shape=(dim, dim))
    stress = np.diag([3., 4.] + [0.] * (dim - 2))
    with history.edit() as values:
        values[0] = [stress, -stress]
        values[1] = [stress, 3 * stress]
    return history, stress


def test_tensor_means_cancel_and_remain_independent_of_later_updates():
    history, stress = stress_history()
    averages = history.cell_average()
    norms = history.cell_average_norm(method="arithmetic")
    assert averages.shape == (2, 2, 2)
    np.testing.assert_array_equal(averages, [np.zeros((2, 2)), 2 * stress])
    np.testing.assert_array_equal(norms, [0., 10.])
    assert isinstance(norms, d.CellData) and norms.triangulation is history.triangulation
    assert norms[history.cells[1]] == 10.
    with pytest.raises(ValueError):
        averages.setflags(write=True)
    with history.edit() as values:
        values[:] = 0.
        np.testing.assert_array_equal(history.cell_average(), averages)
    np.testing.assert_array_equal(history.cell_average(), np.zeros_like(averages))
    np.testing.assert_array_equal(averages, [np.zeros((2, 2)), 2 * stress])
    np.testing.assert_array_equal(norms, [0., 10.])

    history.triangulation.refine_global(1)
    with pytest.raises(ValueError, match="stale"):
        history.cell_average()
    with pytest.raises(ValueError, match="stale"):
        history.cell_average_norm()
    np.testing.assert_array_equal(averages, [np.zeros((2, 2)), 2 * stress])


def test_physical_mean_uses_current_nonaffine_geometry():
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)
    rule = d.Quadrature([[.4, .2], [.7, .8]], [.25, .75])
    history = d.QuadratureData(mesh, rule)
    history[history.cells[0]] = [2., 8.]
    np.testing.assert_array_equal(history.cell_average(), [5.])
    np.testing.assert_allclose(history.cell_average(method="physical"), [6.5], atol=1e-14, rtol=0.)
    old_stamp = mesh.geometry_generation
    with mesh.edit_vertices() as vertices:
        upper_right = (vertices == [1., 1.]).all(axis=1)
        assert upper_right.sum() == 1
        vertices[upper_right, 0] = 2.
    assert mesh.geometry_generation != old_stamp

    # x = xi * (1 + eta), y = eta, so det(J) = 1 + eta.
    expected = (.25 * 1.2 * 2. + .75 * 1.8 * 8.) / (.25 * 1.2 + .75 * 1.8)
    weighted = history.cell_average(method="physical", mapping=mesh.get_default_mapping())
    np.testing.assert_allclose(weighted, [expected], atol=1e-14, rtol=0.)
    np.testing.assert_array_equal(history.cell_average(method="arithmetic"), [5.])
    with pytest.raises(ValueError, match="method"):
        history.cell_average(method="weighted")
    with pytest.raises(ValueError, match="mapping"):
        history.cell_average(mapping=mesh.get_default_mapping())


def test_simplex_and_volume_use_their_own_reference_rules():
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(
        mesh, [1, 1], (0., 0.), (1., 1.),
    )
    simplex_rule = d.Quadrature([[.2, .1], [.3, .4]], [.25, .75])
    simplex = d.QuadratureData(mesh, simplex_rule)
    with simplex.edit() as values:
        values[:] = [2., 8.]
    np.testing.assert_allclose(simplex.cell_average(method="physical"), [6.5, 6.5], atol=1e-14)

    api = d.Dimensions(3)
    cube = api.Triangulation()
    api.GridGenerator.hyper_cube(cube)
    vector = api.QuadratureData(cube, api.QGauss(2), shape=(3,))
    with vector.edit() as values:
        values[:] = [2., 3., 6.]
    np.testing.assert_allclose(vector.cell_average(method="physical"), [[2., 3., 6.]], atol=1e-14)
    norms = vector.cell_average_norm()
    assert norms[vector.cells[0]] == pytest.approx(7.)
    np.testing.assert_allclose(norms ** 2, [49.], atol=1e-14)
    np.testing.assert_allclose(norms * norms, [49.], atol=1e-14)

    tensor_values = np.arange(9, dtype=np.float64).reshape(1, 3, 3)
    tensor = api.CellData(cube, tensor_values)
    assert tensor.value_shape == (3, 3)
    np.testing.assert_array_equal(tensor[vector.cells[0]], tensor_values[0])
    selected = tensor.component(1)
    assert selected.triangulation is cube and selected.value_shape == (3,)
    np.testing.assert_array_equal(np.asarray(selected), tensor_values[:, 1, :])
    scaled = tensor * norms
    assert isinstance(scaled, d.CellData) and scaled.value_shape == (3, 3)
    np.testing.assert_allclose(np.asarray(scaled), 7. * tensor_values, atol=1e-14)
    tensor[vector.cells[0]] = 2. * tensor_values[0]
    np.testing.assert_array_equal(np.asarray(tensor), 2. * tensor_values)


def test_empty_mesh_retains_component_shape():
    history = d.QuadratureData(d.Triangulation(), d.QGauss(2), shape=(2, 2))
    assert history.cell_average().shape == (0, 2, 2)
    assert history.cell_average(method="physical").shape == (0, 2, 2)
    assert len(history.cell_average_norm()) == 0


def stress_output(dim):
    api = d.Dimensions(dim)
    history, _ = stress_history(dim)
    mesh = history.triangulation
    means = history.cell_average_norm()
    displacement = api.Function(api.VectorFunctionSpace(mesh, "Q", 1))
    output = api.DataOut(displacement=displacement, stress_norm=means,
                         cell_id=api.CellData(mesh, [0., 1.]))
    output.build_patches(n_subdivisions=1)
    return output, [cell.center[0] for cell in history.cells]


@pytest.mark.parametrize("dim", [2, 3])
def test_stress_norm_vtu_keeps_cell_association(dim, tmp_path):
    output, _ = stress_output(dim)
    path = tmp_path / "stress.vtu"
    output.write_vtu(path)
    piece = ET.parse(path).find("./UnstructuredGrid/Piece")
    fields = {node.get("Name"): np.fromstring(node.text, sep=" ")
              for node in piece.findall("CellData/DataArray")}
    order = np.argsort(fields["cell_id"])
    np.testing.assert_array_equal(fields["cell_id"][order], [0., 1.])
    np.testing.assert_array_equal(fields["stress_norm"][order], [0., 10.])


@pytest.mark.parametrize("dim", [2, 3])
def test_stress_norm_pyvista_matches_vtu(dim, tmp_path):
    pyvista = pytest.importorskip("pyvista")
    output, centers = stress_output(dim)
    path = tmp_path / "stress.vtu"
    output.write_vtu(path)
    for grid in (output.to_pyvista(), pyvista.read(path)):
        order = np.argsort(grid.cell_data["cell_id"])
        np.testing.assert_array_equal(grid.cell_data["cell_id"][order], [0., 1.])
        np.testing.assert_array_equal(grid.cell_data["stress_norm"][order], [0., 10.])
        np.testing.assert_allclose(grid.cell_centers().points[order, 0], centers, atol=1e-14)
