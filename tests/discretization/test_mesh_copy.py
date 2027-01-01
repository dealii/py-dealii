"""Native mesh copies keep topology and labels in independent owners."""

import gc

import numpy as np
import pytest

import dealii as d
from dealii.dimensions import _in_dimensions

pytest.importorskip("dealii._native")


def layout(mesh):
    return [(cell.id, cell.level, cell.has_children, tuple(cell.center))
            for cell in mesh.cells()]


def boundary(mesh):
    return {(tuple(face.center), face.boundary_id)
            for cell in mesh.active_cells() for face in cell.faces() if face.at_boundary}


def test_copy_preserves_labels_and_owns_independent_layouts():
    api = d.Dimensions(2)
    source = api.Triangulation()
    api.GridGenerator.subdivided_hyper_rectangle(
        source, (2, 2), (-1., -1.), (1., 1.), colorize=True,
    )
    source.mark_boundary(lambda point: point[0] == -1., boundary_id=17)
    cell = next(iter(source.active_cells()))
    cell.set_refine_flag()
    generation = source.generation
    V = api.FunctionSpace(source, "Q", 1)
    u = api.Function(V)
    u.assign(np.arange(V.n_dofs, dtype=float))

    copy = api.Triangulation()
    copy.copy_triangulation(source)
    compact = _in_dimensions(source.copy, (3, 3))()
    assert (compact.dim, compact.spacedim) == (2, 2)
    assert copy.generation == compact.generation == 1
    assert source.generation == generation
    assert layout(copy) == layout(compact) == layout(source)
    assert boundary(copy) == boundary(compact) == boundary(source)
    assert copy.boundary_ids() == [1, 2, 3, 17]
    assert copy.ufl_domain() is not source.ufl_domain()
    assert compact.ufl_domain() is not copy.ufl_domain()

    flags = {c.id: c.refine_flag for c in source.active_cells()}
    assert {c.id: c.refine_flag for c in copy.active_cells()} == flags
    next(iter(copy.active_cells())).clear_refine_flag()
    assert cell.refine_flag

    W = api.FunctionSpace(copy, "Q", 1)
    assert W.dof_handler is not V.dof_handler
    assert W.n_dofs == V.n_dofs
    evaluation = api.FEValues(W, d.QGauss(2))
    with pytest.raises(ValueError, match="different triangulation"):
        evaluation.reinit(next(iter(V.active_cells())))

    copy.refine_global(1)
    assert source.n_active_cells() == 4
    assert copy.n_active_cells() == 16
    assert compact.n_active_cells() == 4
    np.testing.assert_array_equal(u.snapshot()[1], np.arange(V.n_dofs))


def test_locally_refined_copy_keeps_native_manifold_after_source_expires():
    source = d.Triangulation()
    d.GridGenerator.hyper_ball(source)
    source.set_all_manifold_ids_on_boundary(7)
    manifold = d.SphericalManifold((0., 0.))
    source.set_manifold(7, manifold)
    source.refine_global(1)
    next(iter(source.active_cells())).set_refine_flag()
    source.execute_coarsening_and_refinement()
    before = layout(source)
    assert any(has_children for _, _, has_children, _ in before)

    copy = source.copy()
    assert copy.n_levels() == source.n_levels()
    assert layout(copy) == before
    assert boundary(copy) == boundary(source)
    del source, manifold
    gc.collect()

    copy.refine_global(1)
    face_vertices = ((0, 2), (1, 3), (0, 1), (2, 3))
    vertices = {tuple(cell.vertices[v]) for cell in copy.active_cells()
                for f, face in enumerate(cell.faces()) if face.at_boundary
                for v in face_vertices[f]}
    assert vertices
    np.testing.assert_allclose(np.linalg.norm(list(vertices), axis=1), 1., rtol=0., atol=3e-12)
    W = d.FunctionSpace(copy, "Q", 1)
    assert W.n_dofs > 0


def test_reject_invalid_copy_without_mutating_destination():
    source, empty = d.Triangulation(), d.Triangulation()
    d.GridGenerator.hyper_cube(source)
    with pytest.raises(TypeError, match="Triangulation"):
        empty.copy_triangulation(object())
    with pytest.raises(ValueError, match="source triangulation must contain cells"):
        empty.copy_triangulation(d.Triangulation())
    with pytest.raises(ValueError, match="must be distinct"):
        source.copy_triangulation(source)

    destination = source.copy()
    before = layout(destination)
    generation = destination.generation
    with pytest.raises(ValueError, match="destination triangulation must be empty"):
        destination.copy_triangulation(source)
    assert layout(destination) == before
    assert destination.generation == generation

    triangles = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(
        triangles, (1, 1), (0., 0.), (1., 1.),
    )
    with pytest.raises(ValueError, match="quadrilateral source"):
        empty.copy_triangulation(triangles)
    assert empty.n_active_cells() == 0
    assert empty.generation == 0

    api = d.Dimensions(3)
    volume = api.Triangulation()
    api.GridGenerator.hyper_cube(volume)
    with pytest.raises(ValueError, match="expects dimensions"):
        empty.copy_triangulation(volume)
    with pytest.raises(NotImplementedError, match="copy_triangulation is unavailable"):
        volume.copy()
