"""Verify checked native MappingQCache geometry and ownership."""

from gc import collect
from weakref import ref

import dealii as d
import numpy as np
import pytest
import ufl


ATOL = 3e-14


def disk():
    mesh = d.Triangulation()
    d.GridGenerator.hyper_ball(mesh)
    mesh.refine_global(1)
    return mesh


def boundary_cell(mesh):
    return next(
        (cell, face_no)
        for cell in mesh.active_cells()
        for face_no, face in enumerate(cell.faces())
        if face.at_boundary
    )


def compare_values(cached, direct):
    np.testing.assert_allclose(cached.quadrature_points, direct.quadrature_points,
                               rtol=0, atol=ATOL)
    np.testing.assert_allclose(cached.JxW, direct.JxW, rtol=0, atol=ATOL)


@pytest.mark.parametrize("degree", [1, 3])
def test_mapping_q_cache_matches_repeated_cell_and_face_evaluation(degree):
    mesh = disk()
    scope = d.Dimensions(2)
    assert d.MappingQCache is scope.MappingQCache
    mapping = scope.MappingQ(degree)
    cache = scope.MappingQCache(np.int64(degree))
    assert isinstance(cache, scope.MappingQ)
    assert cache.degree == degree
    cache.initialize(mapping, mesh)
    space = scope.FunctionSpace(mesh, "Q", 1)
    rule = scope.QGauss(5)
    cached = scope.FEValues(space, rule, mapping=cache)
    direct = scope.FEValues(space, rule, mapping=mapping)
    faces = scope.FEFaceValues(space, rule, mapping=cache)
    direct_faces = scope.FEFaceValues(space, rule, mapping=mapping)
    for _ in range(2):
        for cell in space.active_cells():
            cached.reinit(cell)
            direct.reinit(cell)
            compare_values(cached, direct)
            for face_no, face in enumerate(cell.faces()):
                if face.at_boundary:
                    faces.reinit(cell, face_no)
                    direct_faces.reinit(cell, face_no)
                    compare_values(faces, direct_faces)
                    np.testing.assert_allclose(faces.normal_vectors, direct_faces.normal_vectors,
                                               rtol=0, atol=ATOL)


def test_mapping_q_cache_rejects_uninitialized_invalid_and_foreign_mapping():
    mesh = disk()
    element, rule = d.FE_Q(1), d.QGauss(3)
    cache = d.MappingQCache(3)
    with pytest.raises(ValueError, match="initialize MappingQCache"):
        d.FEValues(cache, element, rule)
    with pytest.raises(ValueError, match="same degree"):
        cache.initialize(d.MappingQ(2), mesh)
    with pytest.raises(ValueError, match="uncached"):
        cache.initialize(d.MappingQCache(3), mesh)
    with pytest.raises(TypeError, match="Triangulation"):
        cache.initialize(d.MappingQ(3), d.Dimensions(3).Triangulation())
    with pytest.raises(NotImplementedError, match="unavailable"):
        d.Dimensions(3).MappingQCache(3)
    triangle = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(
        triangle, [1, 1], (0., 0.), (1., 1.),
    )
    with pytest.raises(ValueError, match="reference cell"):
        cache.initialize(d.MappingQ(3), triangle)

    cache.initialize(d.MappingQ(3), mesh)
    foreign = disk()
    assert foreign.n_active_cells() == mesh.n_active_cells()
    evaluator = d.FEValues(cache, element, rule)
    with pytest.raises(ValueError, match="different triangulation"):
        evaluator.reinit(next(iter(foreign.active_cells())))
    space = d.FunctionSpace(foreign, "Q", 1)
    with pytest.raises(ValueError, match="different triangulation"):
        d.FEValues(space, rule, mapping=cache)
    evaluator.reinit(next(iter(mesh.active_cells())))
    assert (evaluator.JxW > 0).all()

    cache.initialize(d.MappingQ(3), foreign)
    with pytest.raises(ValueError, match="different triangulation"):
        _ = evaluator.JxW
    mesh.refine_global(1)
    evaluator.reinit(next(iter(foreign.active_cells())))
    assert (evaluator.JxW > 0).all()


def test_mapping_q_cache_manifold_changes_and_reinitialization():
    mesh = disk()
    mapping, cache = d.MappingQ(3), d.MappingQCache(3)
    cache.initialize(mapping, mesh)
    rule = d.QGauss(5)
    cached = d.FEFaceValues(cache, rule)
    direct = d.FEFaceValues(mapping, rule)
    cell, face_no = boundary_cell(mesh)
    cached.reinit(cell, face_no)
    saved_points = cached.quadrature_points
    topology = mesh.generation

    mesh.set_manifold(7, d.SphericalManifold((0.07, -0.05)))
    assert mesh.generation == topology
    with pytest.raises(ValueError, match="MappingQCache is stale"):
        cached.reinit(cell, face_no)
    with pytest.raises(ValueError, match="MappingQCache is stale"):
        _ = cached.quadrature_points
    cache.initialize(mapping, mesh)
    with pytest.raises(ValueError, match="reinit FEValues"):
        _ = cached.quadrature_points
    cached.reinit(cell, face_no)
    np.testing.assert_allclose(cached.quadrature_points, saved_points, rtol=0, atol=ATOL)

    mesh.set_all_manifold_ids_on_boundary(7)
    assert mesh.generation == topology
    with pytest.raises(ValueError, match="MappingQCache is stale"):
        cached.reinit(cell, face_no)
    cache.initialize(mapping, mesh)
    cached.reinit(cell, face_no)
    direct.reinit(cell, face_no)
    compare_values(cached, direct)
    assert np.max(np.abs(cached.quadrature_points - saved_points)) > 1e-5

    mesh.refine_global(1)
    new_cell, new_face = boundary_cell(mesh)
    with pytest.raises(ValueError, match="MappingQCache is stale"):
        cached.reinit(new_cell, new_face)
    cache.initialize(mapping, mesh)
    cached.reinit(new_cell, new_face)
    direct.reinit(new_cell, new_face)
    compare_values(cached, direct)


def test_mapping_q_cache_owns_temporary_inputs_and_full_assembly(tmp_path):
    mesh = disk()
    cache = d.MappingQCache(1)
    native_mesh = ref(mesh._handle)
    cache.initialize(d.MappingQ1(), mesh)
    space = d.FunctionSpace(mesh, "Q", 1)
    u, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    form = v * u * ufl.dx + v * u * ufl.ds
    expected = d.assemble(form, mapping=d.MappingQ1(), cache_dir=tmp_path)
    actual = d.assemble(form, mapping=cache, cache_dir=tmp_path)
    for row in range(space.n_dofs):
        for col in range(space.n_dofs):
            assert actual.el(row, col) == pytest.approx(expected.el(row, col), rel=0, abs=ATOL)
    del actual, expected, form, u, v, space, mesh
    collect()
    assert native_mesh() is not None
    del cache
    collect()
    assert native_mesh() is None
