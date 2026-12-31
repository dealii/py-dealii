"""Exercise geometry-only evaluators without constructing a DoFHandler."""

import math

import dealii as d
import numpy as np
import pytest


@pytest.mark.parametrize("disk", [False, True])
def test_geometry_only_cell_and_face_evaluation(disk):
    scope = d.Dimensions(2)
    tria = scope.Triangulation()
    generate = scope.GridGenerator.hyper_ball if disk else scope.GridGenerator.hyper_cube
    generate(tria)
    rule = scope.QGauss(4)
    empty_element = scope.FE_Nothing()
    assert empty_element.n_dofs_per_cell() == 0
    assert empty_element.n_components == 1
    cells = (
        scope.FEValues(scope.MappingQ1(), rule),
        scope.FEValues(scope.MappingQ1(), empty_element, rule),
    )
    faces = (
        scope.FEFaceValues(scope.MappingQ1(), rule),
        scope.FEFaceValues(scope.MappingQ1(), scope.FE_Nothing(), rule),
    )
    area = perimeter = 0.
    for cell in tria.active_cells():
        for evaluator in cells:
            evaluator.reinit(cell)
        np.testing.assert_array_equal(cells[0].quadrature_points, cells[1].quadrature_points)
        np.testing.assert_array_equal(cells[0].JxW, cells[1].JxW)
        area += cells[0].JxW.sum()
        for f, face in enumerate(cell.faces()):
            if face.at_boundary:
                for evaluator in faces:
                    evaluator.reinit(cell, f)
                for name in ("quadrature_points", "JxW", "normal_vectors"):
                    np.testing.assert_array_equal(getattr(faces[0], name), getattr(faces[1], name))
                np.testing.assert_allclose(np.linalg.norm(faces[0].normal_vectors, axis=1),
                                           1., atol=1e-14)
                perimeter += faces[0].JxW.sum()
    assert area == pytest.approx(2 if disk else 1, abs=1e-13)
    assert perimeter == pytest.approx(4 * math.sqrt(2) if disk else 4, abs=1e-13)


def test_geometry_only_flags_and_stale_handle():
    tria = d.Triangulation()
    d.GridGenerator.hyper_cube(tria)
    cell = next(iter(tria.active_cells()))
    volume = d.FEValues(d.MappingQ1(), d.QGauss(2), flags=d.update_JxW_values)
    volume.reinit(cell)
    np.testing.assert_allclose(volume.JxW, 0.25, atol=1e-14)
    with pytest.raises(RuntimeError, match="update flag"):
        _ = volume.quadrature_points
    with pytest.raises(ValueError, match="FE_Nothing"):
        _ = volume.shape_values
    with pytest.raises(ValueError, match="FE_Nothing"):
        volume.shape_value(0, 0)
    field = d.Function(d.FunctionSpace(tria, "Q", 1))
    with pytest.raises(ValueError, match="FE_Nothing"):
        volume.get_function_values(field)
    face = d.FEFaceValues(d.MappingQ1(), d.QGauss(2), flags=d.update_JxW_values)
    with pytest.raises(IndexError, match="face index"):
        face.reinit(cell, 4)
    face.reinit(cell, 0)
    np.testing.assert_allclose(face.JxW, 0.5, atol=1e-14)
    with pytest.raises(RuntimeError, match="update flag"):
        _ = face.normal_vectors
    tria.refine_global(1)
    with pytest.raises(ValueError, match="stale|changed|triangulation"):
        volume.reinit(cell)
