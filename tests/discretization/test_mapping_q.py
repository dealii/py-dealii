"""Check explicit polynomial maps and geometry evaluation."""

import math

import dealii as d
import numpy as np
import pytest
import ufl


def samples(scope, tria, mapping):
    space = scope.FunctionSpace(tria, "Q", 1)
    rule = scope.QGauss(8)
    volume = scope.FEValues(space, rule, mapping=mapping)
    boundary = scope.FEFaceValues(space, rule, mapping=mapping)
    area = length = 0.
    radii = []
    for cell in space.active_cells():
        volume.reinit(cell)
        assert np.isfinite(volume.quadrature_points).all()
        assert (volume.JxW > 0).all()
        area += volume.JxW.sum()
        for face_no, face in enumerate(cell.faces()):
            if face.at_boundary:
                boundary.reinit(cell, face_no)
                points = boundary.quadrature_points
                normals = boundary.normal_vectors
                assert (boundary.JxW > 0).all()
                np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1., atol=1e-14)
                assert ((points - (0.5, 0.5)) * normals).sum(axis=1).min() > 0
                length += boundary.JxW.sum()
                radii.extend(np.linalg.norm(points, axis=1))
    return area, length, np.asarray(radii)


def test_mapping_q_accepts_integral_degrees_and_guards_unsupported_fields(tmp_path):
    scope = d.Dimensions(2, 2)
    tria = scope.Triangulation()
    scope.GridGenerator.hyper_cube(tria)
    baseline = samples(scope, tria, tria.get_default_mapping())
    for degree in (1, 2, 3, 4, 6):
        mapping = scope.MappingQ(np.int64(degree))
        assert mapping.degree == degree
        measured = samples(scope, tria, mapping)
        np.testing.assert_allclose(measured[:2], baseline[:2], rtol=0, atol=1e-13)
        np.testing.assert_allclose(measured[2], baseline[2], rtol=0, atol=1e-13)
    for invalid in (False, True, 2.5, "2", 0, -1, 2**64):
        with pytest.raises((TypeError, ValueError, OverflowError)):
            d.MappingQ(invalid)
    assert d.MappingQ1().degree == 1
    space = d.FunctionSpace(tria, "Q", 2)
    test = ufl.TestFunction(space)
    with pytest.raises(ValueError, match="scalar FE_Q field of degree one"):
        d.assemble(test * ufl.dx, mapping=d.MappingQ(2), cache_dir=tmp_path)
    with pytest.raises((ValueError, TypeError), match="dimensions|Mapping"):
        d.FEValues(space, d.QGauss(2), mapping=d.Dimensions(3).MappingQ(2))


def test_curved_disk_tracks_geometry_and_owns_mapping():
    tria = d.Triangulation()
    d.GridGenerator.hyper_ball(tria)
    first = samples(d, tria, d.MappingQ(1))
    high = samples(d, tria, d.MappingQ(6))
    for degree in (2, 3, 4, 6):
        area, length, radii = samples(d, tria, d.MappingQ(degree))
        assert abs(area - math.pi) < abs(first[0] - math.pi)
        assert abs(length - 2*math.pi) < abs(first[1] - 2*math.pi)
        assert np.max(abs(radii - 1)) < np.max(abs(first[2] - 1))
    space = d.FunctionSpace(tria, "Q", 1)
    cell = next(iter(space.active_cells()))
    evaluator = d.FEValues(space, d.QGauss(3), mapping=d.MappingQ(2))
    evaluator.reinit(cell)
    assert (evaluator.JxW > 0).all()
    tria.refine_global(1)
    with pytest.raises(ValueError, match="stale|changed|triangulation"):
        evaluator.reinit(cell)
    refined = samples(d, tria, d.MappingQ(6))
    assert abs(refined[0] - math.pi) < abs(high[0] - math.pi)


def test_mapping_q_rejects_simplex_cells():
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(
        tria, [1, 1], (0., 0.), (1., 1.)
    )
    space = d.FunctionSpace(tria, "P", 1)
    with pytest.raises(ValueError, match="reference cell"):
        d.FEValues(space, d.QGauss(2), mapping=d.MappingQ(2))
