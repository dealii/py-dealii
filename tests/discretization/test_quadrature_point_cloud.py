"""Physical, rank-local snapshots of quadrature data in VTK and PyVista."""

import subprocess
import sys

import dealii as d
import numpy as np
import pytest

pytest.importorskip("dealii._native")


def rectangle():
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [2, 1], (0., 0.), (2., 1.))
    return mesh


def vtk_arrays(cloud):
    from vtkmodules.util.numpy_support import vtk_to_numpy

    data = cloud.GetPointData()
    return vtk_to_numpy(cloud.GetPoints().GetData()), {
        data.GetArrayName(i): vtk_to_numpy(data.GetArray(i)) for i in range(data.GetNumberOfArrays())
    }


def test_quadrature_cloud_preserves_order_ids_and_nonsymmetric_tensors(tmp_path):
    pytest.importorskip("vtkmodules")
    pyvista = pytest.importorskip("pyvista")
    mesh = rectangle()
    reference_points = np.array([[.2, .7], [.8, .1], [.25, .6]])
    rule = d.Quadrature(reference_points, [.2, .3, .5])
    history = d.QuadratureData(mesh, rule, shape=(2, 2))
    with history.edit() as values:
        values[:] = np.arange(24.).reshape((2, 3, 2, 2)) + .5

    cloud = history.to_vtk("stress", mapping=d.MappingQ(2))
    assert cloud.GetNumberOfPoints() == cloud.GetNumberOfVerts() == 6
    assert cloud.GetPointData().GetTensors().GetName() == "stress"
    points, fields = vtk_arrays(cloud)
    expected_points = np.zeros((6, 3))
    expected_points[:, :2] = np.concatenate((reference_points, reference_points + [1., 0.]))
    np.testing.assert_allclose(points, expected_points, rtol=0., atol=1e-14)
    np.testing.assert_array_equal(fields["active_cell_index"], [0, 0, 0, 1, 1, 1])
    np.testing.assert_array_equal(fields["quadrature_index"], [0, 1, 2, 0, 1, 2])
    expected_tensor = np.zeros((6, 3, 3))
    expected_tensor[:, :2, :2] = history.values.reshape(6, 2, 2)
    np.testing.assert_array_equal(fields["stress"], expected_tensor.reshape(6, 9))

    plot = history.to_pyvista("stress")
    assert isinstance(plot, pyvista.PolyData)
    destination = tmp_path / "stress.vtp"
    plot.save(destination)
    restored = pyvista.read(destination)
    np.testing.assert_allclose(restored.points, points, rtol=0., atol=1e-14)
    for key, values in fields.items():
        np.testing.assert_array_equal(restored.point_data[key], values)


@pytest.mark.parametrize("kind", ["triangle", "hexahedron"])
def test_physical_samples_match_fevalues(kind):
    pytest.importorskip("vtkmodules")
    dim = 2 if kind == "triangle" else 3
    api = d.Dimensions(dim)
    mesh = api.Triangulation()
    if kind == "triangle":
        api.GridGenerator.subdivided_hyper_rectangle_with_simplices(mesh, [2, 1], (0., 0.), (2., 1.))
    else:
        api.GridGenerator.hyper_cube(mesh)
    rule = api.QGauss(2)
    samples = api.QuadratureData(mesh, rule, shape=(dim,))
    with samples.edit() as values:
        values[:] = np.arange(values.size).reshape(values.shape)
    mapping = mesh.get_default_mapping()
    element = api.FE_SimplexP(1) if kind == "triangle" else api.FE_Q(1)
    evaluator = api.FEValues(mapping, element, rule, flags=api.update_quadrature_points)
    expected_rows = []
    for cell in samples.cells:
        evaluator.reinit(cell)
        expected_rows.append(evaluator.quadrature_points)
    points, fields = vtk_arrays(samples.to_vtk("velocity"))
    np.testing.assert_allclose(points[:, :dim], np.concatenate(expected_rows), rtol=0., atol=1e-14)
    np.testing.assert_array_equal(fields["velocity"][:, :dim], samples.values.reshape(-1, dim))
    np.testing.assert_array_equal(points[:, dim:], 0.)
    np.testing.assert_array_equal(fields["velocity"][:, dim:], 0.)
    np.testing.assert_array_equal(fields["active_cell_index"], np.repeat(
        [cell.active_cell_index for cell in samples.cells], len(samples.reference_points)))
    if kind == "triangle":
        with pytest.raises(ValueError, match="reference cell"):
            samples.to_vtk(mapping=d.MappingQ(2))
    if kind == "hexahedron":
        stress = api.QuadratureData(mesh, rule, shape=(3, 3))
        with stress.edit() as values:
            values[:] = np.arange(values.size).reshape(values.shape)
        cloud = stress.to_vtk("stress")
        assert cloud.GetPointData().GetTensors().GetName() == "stress"
        np.testing.assert_array_equal(vtk_arrays(cloud)[1]["stress"], stress.values.reshape(-1, 9))


def test_curved_mapping_is_used_for_exported_points():
    pytest.importorskip("vtkmodules")
    mesh = d.Triangulation()
    d.GridGenerator.hyper_ball(mesh)
    samples = d.QuadratureData(mesh, d.QGauss(2))
    mapping = d.MappingQ(2)
    space = d.FunctionSpace(mesh, "Q", 1)
    evaluation = d.FEValues(space, samples.quadrature, mapping=mapping)
    cell_points = []
    for cell in sorted(space.active_cells(), key=lambda cell: cell.active_cell_index):
        evaluation.reinit(cell)
        cell_points.append(evaluation.quadrature_points)
    curved, _ = vtk_arrays(samples.to_vtk(mapping=mapping))
    linear, _ = vtk_arrays(samples.to_vtk())
    np.testing.assert_allclose(curved[:, :2], np.concatenate(cell_points), rtol=0., atol=1e-14)
    assert np.max(np.abs(curved - linear)) > 1e-3


def test_clouds_retain_geometry_and_values_across_motion_and_edits():
    pytest.importorskip("vtkmodules")
    mesh = rectangle()
    history = d.QuadratureData(mesh, d.QGauss(2))
    with history.edit() as values:
        values[:] = np.arange(values.size).reshape(values.shape)
    old = history.to_vtk()
    old_points, old_fields = vtk_arrays(old)
    original_points = old_points.copy()
    original_values = old_fields["samples"].copy()
    with mesh.edit_vertices() as vertices:
        vertices += [.25, -.5]
    with history.edit() as values:
        values[:] += 10.
        np.testing.assert_array_equal(vtk_arrays(history.to_vtk())[1]["samples"], original_values)
    new_points, new_fields = vtk_arrays(history.to_vtk())
    np.testing.assert_allclose(new_points, original_points + [.25, -.5, 0.], rtol=0., atol=1e-14)
    np.testing.assert_array_equal(new_fields["samples"], original_values + 10.)
    np.testing.assert_array_equal(old_points, original_points)
    np.testing.assert_array_equal(old_fields["samples"], original_values)
    mesh.refine_global(1)
    with pytest.raises(ValueError, match="stale"):
        history.to_vtk()
    np.testing.assert_array_equal(vtk_arrays(old)[0], original_points)


def test_empty_point_cloud_and_invalid_options():
    pytest.importorskip("vtkmodules")
    data = d.QuadratureData(d.Triangulation(), d.QGauss(2), shape=(2, 2))
    cloud = data.to_vtk()
    assert cloud.GetNumberOfPoints() == cloud.GetNumberOfVerts() == 0
    points, fields = vtk_arrays(cloud)
    assert points.shape == (0, 3)
    assert fields["samples"].shape == (0, 9)
    assert fields["active_cell_index"].shape == fields["quadrature_index"].shape == (0,)
    with pytest.raises(ValueError, match="distinct"):
        data.to_vtk("quadrature_index")
    with pytest.raises(TypeError, match="sample name"):
        data.to_vtk(1)
    with pytest.raises(TypeError, match="Mapping"):
        data.to_vtk(mapping=object())

    other = d.QuadratureData(rectangle(), d.QGauss(2), shape=(2, 3))
    with other.edit() as values:
        values[:] = np.arange(values.size).reshape(values.shape)
    cloud = other.to_vtk()
    assert cloud.GetPointData().GetTensors() is None
    np.testing.assert_array_equal(vtk_arrays(cloud)[1]["samples"], other.values.reshape(-1, 6))


def test_point_cloud_visualization_dependencies_are_lazy():
    script = """
import sys
class BlockVisualization:
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in ('vtk', 'vtkmodules', 'pyvista'):
            raise ModuleNotFoundError(name, name=name)
sys.meta_path.insert(0, BlockVisualization())
import dealii as d
history = d.QuadratureData(d.Triangulation(), d.QGauss(2))
assert history.values.shape == (0, 4)
for export, message in [(history.to_vtk, 'requires VTK'), (history.to_pyvista, 'requires PyVista')]:
    try:
        export()
    except ImportError as error:
        assert message in str(error)
    else:
        raise AssertionError('optional dependency was unexpectedly loaded')
"""
    subprocess.run([sys.executable, "-c", script], check=True)
