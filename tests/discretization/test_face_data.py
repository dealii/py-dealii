"""Detached values on unique active faces and their ragged cell-side incidences."""

import numpy as np
import pytest

import dealii as d

pytest.importorskip("dealii._native")


def patch():
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [2, 1], [0., 0.], [2., 1.], colorize=True)
    return mesh


def test_conforming_face_boundary_and_side_order():
    mesh = patch()
    left, right = tuple(mesh.active_cells())
    interface, = d.FunctionSpace(mesh, "Q", 1).interior_faces()
    left_no, right_no = interface.plus_face, interface.minus_face

    interiors = d.FaceData(mesh)
    assert len(interiors) == 1
    pieces = d.FaceData(mesh, include_boundary=True)
    assert len(pieces) == 7
    shared = pieces.pieces[0]
    assert shared.length == pytest.approx(1., abs=1e-14)
    assert shared.boundary_id is None
    assert pieces.pieces_for(left.face(left_no)) == (shared,)
    assert pieces.pieces_for(right, right_no) == (shared,)
    assert pieces.pieces_for(interface) == (shared,)
    pieces[right, right_no] = 3.0
    assert pieces[left, left_no] == pieces[interface] == pieces[shared.face] == 3.0

    sides = d.FaceData(mesh, include_boundary=True, association="side")
    assert len(sides) == 8
    offsets = sides.side_offsets
    np.testing.assert_array_equal(offsets, [0, 2, 3, 4, 5, 6, 7, 8])
    offsets[1] = -1
    assert sides.side_offsets[1] == 2
    plus, minus = sides.pieces[0].incidences
    assert (plus.cell_id, plus.local_face, plus.orientation) == (left.id, left_no, 1)
    assert (minus.cell_id, minus.local_face, minus.orientation) == (right.id, right_no, -1)
    sides[left, left_no] = 2.
    sides[right, right_no] = -2.
    np.testing.assert_array_equal(np.asarray(sides)[list(sides.indices(interface))], [2., -2.])
    with pytest.raises(ValueError, match="multiple rows"):
        _ = sides[interface]

    boundary = next(piece for piece in sides.pieces if piece.boundary_id == 0)
    assert len(boundary.incidences) == 1
    assert boundary.incidences[0].orientation == 1
    boundary.face.boundary_id = 17
    assert boundary.boundary_id == 17
    assert interiors.indices(boundary.face) == ()


def test_hanging_piece_lengths_unique_and_opposite_lookup():
    mesh = patch()
    max(mesh.active_cells(), key=lambda cell: cell.center[0]).set_refine_flag()
    mesh.prepare_coarsening_and_refinement()
    mesh.execute_coarsening_and_refinement()
    with mesh.edit_vertices() as points:
        midpoint = np.all(np.isclose(points, [1., .5]), axis=1)
        assert midpoint.sum() == 1
        points[midpoint, 1] = .25

    coarse = min(mesh.active_cells(), key=lambda cell: cell.center[0])
    local = next(i for i, face in enumerate(coarse.faces()) if face.n_children)
    data = d.FaceData(mesh)
    repeated = d.FaceData(mesh)
    assert len(data) == 6
    signatures = [piece.incidences for piece in data.pieces]
    assert signatures == [piece.incidences for piece in repeated.pieces]
    assert len(set(signatures)) == len(data)

    pieces = data.pieces_for(coarse, local)
    assert pieces == data.pieces_for(coarse.face(local))
    assert len(pieces) == 2
    lengths = [piece.length for piece in pieces]
    np.testing.assert_allclose(sorted(lengths), [.25, .75], rtol=0., atol=1e-14)
    assert sum(lengths) == pytest.approx(1., abs=1e-14)
    with pytest.raises(ValueError, match="multiple rows"):
        _ = data[coarse, local]

    by_id = {cell.id: cell for cell in mesh.active_cells()}
    space = d.FunctionSpace(mesh, "Q", 1)
    interface_indices = [data.indices(face) for face in space.interior_faces()]
    assert sorted(interface_indices) == [(i,) for i in range(len(data))]
    for piece in pieces:
        parent, fine = piece.incidences
        assert parent.cell_id == coarse.id
        assert parent.subface in (0, 1)
        assert fine.subface is None
        assert data.indices(coarse, local, subface=parent.subface) == (piece.index,)
        assert data.pieces_for(by_id[fine.cell_id], fine.local_face) == (piece,)
        data[coarse, local, parent.subface] = piece.length
        assert data[by_id[fine.cell_id], fine.local_face] == piece.length


def test_value_reductions_and_snapshots_validate_generation():
    mesh = patch()
    values = np.arange(8 * 2 * 3, dtype=float).reshape(8, 2, 3)
    sides = d.FaceData(mesh, values, include_boundary=True, association="side")
    expected = values.copy()
    values.fill(-1)
    np.testing.assert_array_equal(np.asarray(sides), expected)
    assert sides.value_shape == (2, 3)
    vector = sides.component(1)
    assert vector.association == "side"
    np.testing.assert_array_equal(np.asarray(vector), expected[:, 1])
    tensor_reduced = np.mean(sides, axis=2)
    assert isinstance(tensor_reduced, d.FaceData)
    assert tensor_reduced.pieces == sides.pieces
    np.testing.assert_array_equal(np.asarray(tensor_reduced), expected.mean(axis=2))
    np.testing.assert_array_equal(np.asarray(np.add.reduce(vector, axis=-1)), expected[:, 1].sum(axis=-1))
    np.testing.assert_array_equal(np.sum(sides, axis=0), expected.sum(axis=0))
    assert sides.min() == expected.min()
    assert sides.max() == expected.max()

    detached = np.asarray(sides)
    detached[0, 0, 0] = 123.
    row = sides[0]
    row.fill(-2.)
    np.testing.assert_array_equal(sides[0], expected[0])
    sides[0] = np.full((2, 3), -3.)
    assert detached[0, 0, 0] == 123.
    foreign = patch()
    foreign_cell = next(iter(foreign.active_cells()))
    with pytest.raises(ValueError, match="different triangulation"):
        sides.indices(foreign_cell, 0)
    with pytest.raises(ValueError, match="different triangulation"):
        sides.indices(foreign_cell.face(0))
    piece = sides.pieces[0]
    mesh.refine_global(1)
    for operation in (lambda: len(sides), lambda: np.asarray(sides), lambda: piece.length,
                      lambda: sides.side_offsets, lambda: vector[0]):
        with pytest.raises(ValueError, match="stale"):
            operation()
    assert detached[0, 0, 0] == 123.


def test_conforming_simplex_faces_and_empty_interiors():
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(mesh, [1, 1], [0., 0.], [1., 1.])
    data = d.FaceData(mesh, include_boundary=True)
    assert len(data) == 5
    assert sum(piece.boundary_id is None for piece in data.pieces) == 1
    assert sum(piece.length for piece in data.pieces if piece.boundary_id is not None) == pytest.approx(4.)

    single = d.Triangulation()
    d.GridGenerator.hyper_cube(single)
    assert np.asarray(d.FaceData(single)).shape == (0,)
    piece = d.FaceData(single, include_boundary=True).pieces[0]
    del single
    assert piece.length == pytest.approx(1., abs=1e-14)
