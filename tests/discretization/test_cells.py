"""Public geometric access on the native triangulation."""

import gc
from itertools import product
import math
import weakref

import pytest

import dealii as d


@pytest.fixture
def tria():
    pytest.importorskip("dealii._native")
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [2, 2], (0., 0.), (1., 1.), colorize=True)
    return tria


def test_colored_square_geometry_and_neighbors(tria):
    context = d.Dimensions(2)
    assert context.TriangulationCell is d.TriangulationCell
    assert context.TriangulationFace is d.TriangulationFace
    cells = list(tria.active_cells())
    assert len(cells) == tria.n_active_cells() == 4
    assert {cell.active_cell_index for cell in cells} == set(range(4))
    assert len({cell.id for cell in cells}) == 4
    assert {tuple(cell.center) for cell in cells} == {
        (0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)
    }
    assert [cell.id for cell in tria.cells()] == [cell.id for cell in cells]
    boundary_ids = []
    for cell in cells:
        assert isinstance(cell, d.TriangulationCell)
        assert cell.level == 0 and not cell.has_children and cell.children() == []
        assert cell.material_id == 3
        assert cell.measure == pytest.approx(0.25, rel=0, abs=1e-14)
        assert cell.diameter == pytest.approx(math.sqrt(0.5), rel=0, abs=1e-14)
        x, y = cell.center
        assert [tuple(p) for p in cell.vertices] == [
            (x - 0.25, y - 0.25), (x + 0.25, y - 0.25),
            (x - 0.25, y + 0.25), (x + 0.25, y + 0.25),
        ]
        faces = cell.faces()
        assert [tuple(face.center) for face in faces] == [
            (x - 0.25, y), (x + 0.25, y), (x, y - 0.25), (x, y + 0.25),
        ]
        for f, face in enumerate(faces):
            assert isinstance(face, d.TriangulationFace)
            assert face.center == cell.face(f).center
            assert not cell.neighbor_is_coarser(f)
            neighbor = cell.neighbor(f)
            if face.at_boundary:
                assert neighbor is None
                assert face.boundary_id == f
                boundary_ids.append(face.boundary_id)
            else:
                with pytest.raises(ValueError, match="interior face"):
                    _ = face.boundary_id
                assert neighbor.id != cell.id
                other_face = next(i for i, other in enumerate(neighbor.faces())
                                  if other.center == face.center)
                assert neighbor.neighbor(other_face).id == cell.id
    assert sorted(boundary_ids) == [0, 0, 1, 1, 2, 2, 3, 3]


def test_lazy_restartable_traversal_and_retained_handles(tria):
    cells = tria.active_cells()
    left, right = iter(cells), iter(cells)
    first = next(left)
    second = next(left)
    first_id, second_id = first.id, second.id
    assert first_id != second_id
    assert iter(right) is right and next(right).id == first_id
    ids = [cell.id for cell in cells]
    assert [(a.id, b.id) for a in cells for b in cells] == list(product(ids, repeat=2))
    assert len(list(left)) == 2 and list(left) == []
    face = first.face(0)
    owner = weakref.ref(tria._handle)
    del left, right, cells, tria
    gc.collect()
    assert first.id == first_id and second.id == second_id
    assert owner() is not None
    assert face.center[0] == 0.


def test_cell_and_face_survive_when_they_are_the_only_remaining_handles():
    pytest.importorskip("dealii._native")
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [1, 1], (0., 0.), (1., 1.))
    cell = next(iter(tria.active_cells()))
    face = cell.face(0)
    owner = weakref.ref(tria._handle)
    del tria
    gc.collect()
    assert owner() is not None and cell.measure == 1.
    del cell
    gc.collect()
    assert owner() is not None and face.at_boundary and face.boundary_id == 0
    del face
    gc.collect()
    assert owner() is None


def test_entire_grid_traversal_and_marks(tria):
    coarse_cells = list(tria.active_cells())
    coarse = coarse_cells[0]
    coarse_ids = {cell.id for cell in coarse_cells}
    generation = tria.generation
    with pytest.raises(ValueError, match="coarse cell"):
        coarse.set_coarsen_flag()
    coarse.set_refine_flag()
    assert coarse.refine_flag and not coarse.coarsen_flag
    assert tria.generation == generation
    coarse.clear_refine_flag()
    assert not coarse.refine_flag and tria.generation == generation

    tria.refine_global(1)
    all_cells = list(tria.cells())
    parents = [cell for cell in all_cells if cell.has_children]
    active = list(tria.active_cells())
    assert len(all_cells) == 20 and len(parents) == 4 and len(active) == 16
    assert {parent.id for parent in parents} == coarse_ids
    assert {child.id for parent in parents for child in parent.children()} == {
        cell.id for cell in active
    }
    for parent in parents:
        assert parent.level == 0
        for name in ("active_cell_index", "refine_flag", "coarsen_flag"):
            with pytest.raises(ValueError, match="active cell"):
                getattr(parent, name)
        for mutate in (parent.set_refine_flag, parent.clear_refine_flag,
                       parent.set_coarsen_flag, parent.clear_coarsen_flag):
            with pytest.raises(ValueError, match="active cell"):
                mutate()
    assert sorted(cell.active_cell_index for cell in active) == list(range(16))
    assert all(cell.level == 1 and not cell.has_children for cell in active)
    fine = active[0]
    generation = tria.generation
    fine.set_coarsen_flag()
    assert fine.coarsen_flag and not fine.refine_flag
    with pytest.raises(ValueError, match="flagged for coarsening"):
        fine.set_refine_flag()
    fine.clear_coarsen_flag()
    fine.set_refine_flag()
    with pytest.raises(ValueError, match="flagged for refinement"):
        fine.set_coarsen_flag()
    fine.clear_refine_flag()
    assert not fine.refine_flag and not fine.coarsen_flag and tria.generation == generation


def test_release_checks_for_indices_and_stale_handles(tria):
    cells = tria.active_cells()
    iterator = iter(cells)
    cell = next(iterator)
    face = cell.face(0)
    vertices = cell.vertices
    for get in (cell.face, cell.neighbor, cell.neighbor_is_coarser):
        for index in (-1, 4):
            with pytest.raises(IndexError, match="face index"):
                get(index)
    for f in range(4):
        with pytest.raises(ValueError, match="finer neighbor"):
            cell.neighbor_child_on_subface(f, 0)

    tria.refine_global(1)
    for read in (lambda: next(iterator), lambda: iter(cells), lambda: cell.id,
                 lambda: cell.center, lambda: cell.vertices, cell.faces,
                 lambda: cell.neighbor(0), cell.set_refine_flag,
                 lambda: face.center, lambda: face.at_boundary, lambda: face.boundary_id):
        with pytest.raises(ValueError, match="stale after a triangulation change"):
            read()
    assert [tuple(p) for p in vertices] == [(0., 0.), (0.5, 0.), (0., 0.5), (0.5, 0.5)]


def test_empty_grid_traversal():
    pytest.importorskip("dealii._native")
    empty = d.Triangulation()
    assert list(empty.cells()) == list(empty.active_cells()) == []


def test_triangle_geometry_uses_native_face_and_vertex_counts():
    pytest.importorskip("dealii._native")
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(
        tria, [1, 1], (0., 0.), (1., 1.), colorize=True
    )
    cells = list(tria.active_cells())
    assert len(cells) == 2
    assert {cell.active_cell_index for cell in cells} == {0, 1}
    generation = tria.generation
    cells[0].set_refine_flag()
    assert cells[0].refine_flag and not cells[1].refine_flag
    cells[0].clear_refine_flag()
    assert not cells[0].refine_flag and tria.generation == generation
    for cell, adjacent in (cells, reversed(cells)):
        assert cell.measure == pytest.approx(0.5, rel=0, abs=1e-14)
        assert len(cell.vertices) == len(cell.faces()) == 3
        expected_center = tuple(sum(axis) / 3 for axis in zip(*cell.vertices))
        assert tuple(cell.center) == pytest.approx(expected_center, rel=0, abs=1e-14)
        neighbors = [cell.neighbor(f) for f, face in enumerate(cell.faces())
                     if not face.at_boundary]
        assert [neighbor.id for neighbor in neighbors] == [adjacent.id]
        with pytest.raises(IndexError, match="face index"):
            cell.face(3)


def test_coarse_fine_neighbors_after_public_adaptation(tria):
    original_id = next(iter(tria.active_cells())).id
    next(iter(tria.active_cells())).set_refine_flag()
    tria.execute_coarsening_and_refinement()
    assert tria.n_active_cells() == 7
    interfaces = 0
    for coarse in tria.active_cells():
        for f, face in enumerate(coarse.faces()):
            neighbor = coarse.neighbor(f)
            if face.at_boundary or not neighbor.has_children or coarse.neighbor_is_coarser(f):
                continue
            interfaces += 1
            assert neighbor.id == original_id
            fine_neighbors = [coarse.neighbor_child_on_subface(f, subface) for subface in (0, 1)]
            assert len({fine.id for fine in fine_neighbors}) == 2
            for fine in fine_neighbors:
                assert fine.level == coarse.level + 1
                assert any(fine.neighbor_is_coarser(i) and fine.neighbor(i).id == coarse.id
                           for i, _ in enumerate(fine.faces()))
            for subface in (-1, 2):
                with pytest.raises(IndexError, match="subface index"):
                    coarse.neighbor_child_on_subface(f, subface)
    assert interfaces == 2
