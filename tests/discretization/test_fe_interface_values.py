"""Physical interface traversal, oriented traces and owning snapshots."""

import gc

import numpy as np
import pytest


d = pytest.importorskip("dealii")
pytest.importorskip("dealii._native")


def square(refinements=0, family="DG"):
    tria = d.Triangulation()
    d.GridGenerator.hyper_cube(tria)
    tria.refine_global(refinements)
    return d.FunctionSpace(tria, family, 1)


def patch(refine=True, family="DG"):
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, (2, 1), (0., 0.), (2., 1.))
    if refine:
        max(tria.active_cells(), key=lambda cell: cell.center[0]).set_refine_flag()
        tria.prepare_coarsening_and_refinement()
        tria.execute_coarsening_and_refinement()
    return d.FunctionSpace(tria, family, 1)


def descriptor(face):
    return (face.plus_cell.active_cell_index, face.plus_face, face.plus_subface,
            face.minus_cell.active_cell_index, face.minus_face, face.minus_subface)


def explicit(evaluator, face, *, reverse=False):
    plus = (face.plus_cell, face.plus_face, face.plus_subface)
    minus = (face.minus_cell, face.minus_face, face.minus_subface)
    evaluator.reinit(*(minus + plus if reverse else plus + minus))


def test_conforming_step12_count_and_restartability():
    space = square(3)
    interfaces = space.interior_faces()
    first = [descriptor(face) for face in interfaces]
    assert len(first) == len(set(first)) == 112
    assert all(plus < minus and ps is None and ms is None for plus, _, ps, minus, _, ms in first)
    assert [descriptor(face) for face in interfaces] == first
    assert [descriptor(face) for face in space.interior_faces()] == first


def test_hanging_coverage_side_alignment_and_reversal():
    space = patch()
    u = d.Function(space)
    with u.edit() as values:
        for cell in space.active_cells():
            values[cell.dof_indices] = 2. if cell.center[0] < 1. else 6.
    evaluator = d.FEInterfaceValues(space, d.QGauss(3), mapping=d.MappingQ1())
    interfaces = list(space.interior_faces())
    assert len(interfaces) == len({descriptor(face) for face in interfaces}) == 6
    assert len([face for face in interfaces if face.plus_subface is not None]) == 2

    length = hanging_length = 0.
    for face in interfaces:
        evaluator.reinit(face)
        plus, minus = evaluator.plus, evaluator.minus
        coordinates = plus.quadrature_points
        normal = plus.normal_vectors
        weights = plus.JxW
        length += weights.sum()
        np.testing.assert_allclose(coordinates, minus.quadrature_points, rtol=0, atol=1e-12)
        np.testing.assert_allclose(normal, -minus.normal_vectors, rtol=0, atol=1e-12)
        np.testing.assert_allclose(weights, minus.JxW, rtol=0, atol=1e-12)
        np.testing.assert_allclose(plus.get_function_gradients(u), 0., rtol=0, atol=1e-12)
        np.testing.assert_allclose(minus.get_function_gradients(u), 0., rtol=0, atol=1e-12)
        if face.plus_subface is not None:
            hanging_length += weights.sum()
            assert face.plus_cell.level < face.minus_cell.level
            np.testing.assert_allclose(evaluator.get_jump_in_function_values(u), -4.)
            np.testing.assert_allclose(evaluator.get_average_of_function_values(u), 4.)
            explicit(evaluator, face, reverse=True)
            np.testing.assert_allclose(evaluator.plus.quadrature_points, coordinates)
            np.testing.assert_allclose(evaluator.plus.normal_vectors, -normal)
            np.testing.assert_allclose(evaluator.get_jump_in_function_values(u), 4.)
            np.testing.assert_allclose(evaluator.get_average_of_function_values(u), 4.)
            with pytest.raises(ValueError, match="stale"):
                _ = plus.quadrature_points
        explicit(evaluator, face)
        np.testing.assert_allclose(evaluator.plus.JxW, weights)
    assert length == pytest.approx(3.)
    assert hanging_length == pytest.approx(1.)


@pytest.mark.parametrize("family, size", [("DG", 8), ("Q", 6)])
def test_joint_indices_and_shape_basis(family, size):
    space = patch(refine=False, family=family)
    face, = space.interior_faces()
    evaluator = d.FEInterfaceValues(space, d.QGauss(2))
    evaluator.reinit(face)
    indices = evaluator.interface_dof_indices
    local = evaluator.interface_dof_to_local_indices
    assert len(indices) == len(set(indices)) == len(local) == size
    assert indices.dtype == face.plus_cell.dof_indices.dtype
    assert not indices.flags.writeable
    plus = evaluator.plus.shape_values
    minus = evaluator.minus.shape_values
    jumps, averages = evaluator.jump_in_shape_values, evaluator.average_of_shape_values
    for i, (p, m) in enumerate(local):
        assert p is not None or m is not None
        a = plus[:, p] if p is not None else 0.
        b = minus[:, m] if m is not None else 0.
        np.testing.assert_allclose(jumps[:, i], a - b, rtol=0, atol=1e-12)
        np.testing.assert_allclose(averages[:, i], (a + b) / 2., rtol=0, atol=1e-12)
    if family == "Q":
        assert sum(p is not None and m is not None for p, m in local) == 2
        np.testing.assert_allclose(jumps, 0., atol=1e-12, rtol=0)


def test_checks_and_snapshot_lifetime():
    space = patch(refine=False)
    other = patch(refine=False)
    face, = space.interior_faces()
    foreign, = other.interior_faces()
    evaluator = d.FEInterfaceValues(space, d.QGauss(2), flags=d.update_values)
    with pytest.raises(RuntimeError, match="reinit"):
        _ = evaluator.plus
    with pytest.raises(ValueError, match="different DoF handler"):
        evaluator.reinit(foreign)
    evaluator.reinit(interface=face)
    side = evaluator.plus
    shapes = side.shape_values
    assert not shapes.flags.writeable
    with pytest.raises(RuntimeError, match="update flag"):
        _ = side.normal_vectors
    with pytest.raises(RuntimeError, match="update flag"):
        _ = evaluator.average_of_shape_gradients
    with pytest.raises(ValueError, match="subface"):
        evaluator.reinit(face.plus_cell, face.plus_face, 0,
                         face.minus_cell, face.minus_face, None)
    with pytest.raises(ValueError, match="different DoF handler"):
        evaluator.reinit(face.plus_cell, face.plus_face, None,
                         foreign.minus_cell, foreign.minus_face, None)
    with pytest.raises(ValueError, match="distinct active"):
        evaluator.reinit(face.plus_cell, face.plus_face, None,
                         face.plus_cell, face.plus_face, None)
    with pytest.raises(ValueError, match="face index"):
        evaluator.reinit(face.plus_cell, -1, None, face.minus_cell, face.minus_face, None)
    with pytest.raises(ValueError, match="update flags"):
        d.FEInterfaceValues(space, d.QGauss(2), flags=d.update_hessians)
    with pytest.raises(ValueError, match="dimension"):
        d.FEInterfaceValues(space, d.Quadrature([(0.5, 0.5)], [1.]))

    iterator = iter(space.interior_faces())
    d.DoFRenumbering.Cuthill_McKee(space.dof_handler)
    with pytest.raises(ValueError, match="stale"):
        next(iterator)
    with pytest.raises(ValueError, match="stale"):
        _ = face.plus_cell
    with pytest.raises(ValueError, match="stale"):
        _ = side.shape_values
    del space, evaluator, side, face, iterator
    gc.collect()
    np.testing.assert_allclose(shapes.sum(axis=1), 1.)


def test_three_dimensional_interface_plane():
    api = d.Dimensions(3)
    tria = api.Triangulation()
    api.GridGenerator.hyper_cube(tria)
    tria.refine_global(1)
    space = api.FunctionSpace(tria, "DG", 1)
    faces = list(space.interior_faces())
    assert len(faces) == 12
    evaluator = api.FEInterfaceValues(space, api.QGauss(2))
    for face in faces:
        evaluator.reinit(face)
        plus, minus = evaluator.plus, evaluator.minus
        assert plus.quadrature_points.shape == (4, 3)
        np.testing.assert_allclose(plus.quadrature_points, minus.quadrature_points,
                                   rtol=0, atol=1e-12)
        np.testing.assert_allclose(plus.normal_vectors, -minus.normal_vectors,
                                   rtol=0, atol=1e-12)
        assert plus.JxW.sum() == pytest.approx(.25)


def test_foreign_geometry_and_refined_layout():
    space = square(2)
    face = next(iter(space.interior_faces()))
    evaluator = d.FEInterfaceValues(space, d.QGauss(2))
    evaluator.reinit(face)
    non_neighbor = max(space.active_cells(), key=lambda cell: cell.active_cell_index)
    with pytest.raises(ValueError, match="same interface|exterior face"):
        evaluator.reinit(face.plus_cell, face.plus_face, None, non_neighbor, 0, None)

    side = evaluator.plus
    snapshot = side.JxW
    space.triangulation.refine_global(1)
    with pytest.raises(ValueError, match="mesh changed|stale"):
        _ = side.JxW
    assert snapshot.sum() == pytest.approx(.25)


def test_interface_and_side_keep_native_owners_alive():
    space = patch(refine=False)
    faces = space.interior_faces()
    evaluator = d.FEInterfaceValues(space, d.QGauss(2))
    del space
    gc.collect()
    face, = faces
    evaluator.reinit(face)
    side = evaluator.plus
    del evaluator, faces, face
    gc.collect()
    assert side.JxW.sum() == pytest.approx(1.)
