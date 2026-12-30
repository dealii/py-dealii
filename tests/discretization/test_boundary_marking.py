"""Public boundary relabeling, transactional predicates and trace ownership."""

import numpy as np
import pytest
import ufl

import dealii as d


pytest.importorskip("dealii._native")


def square(*, colorize=False):
    tria = d.Dimensions(2).Triangulation()
    d.GridGenerator.hyper_cube(tria, -1., 1., colorize=colorize)
    return tria


def faces(tria, *, active=True):
    cells = tria.active_cells() if active else tria.cells()
    return [face for cell in cells for face in cell.faces() if face.at_boundary]


def markers(tria):
    return sorted((tuple(face.center), face.boundary_id) for face in faces(tria, active=False))


def test_selective_marking_leaves_the_coarse_marker_and_other_sides():
    tria = square(colorize=True)
    tria.refine_global(1)
    original = markers(tria)
    tria.mark_boundary(lambda x: False, boundary_id=17)
    assert markers(tria) == original

    def lower_left_child(x):
        return x[0] == -1. and x[1] < 0.

    tria.mark_boundary(lower_left_child, boundary_id=np.int64(17))
    assert markers(tria) == [
        (point, 17 if lower_left_child(point) else marker) for point, marker in original
    ]
    assert next(f for f in faces(tria, active=False) if tuple(f.center) == (-1., 0.)).boundary_id == 0
    assert tria.boundary_ids() == [0, 1, 2, 3, 17]

    for cell in tria.active_cells():
        cell.set_coarsen_flag()
    tria.execute_coarsening_and_refinement()
    assert tria.n_active_cells() == 1
    assert tria.boundary_ids() == [0, 1, 2, 3]
    assert next(f for f in faces(tria) if tuple(f.center) == (-1., 0.)).boundary_id == 0


@pytest.mark.parametrize("value,error", [
    (True, TypeError), (np.bool_(True), TypeError), (1., TypeError), ("1", TypeError),
    (-1, ValueError), (np.iinfo(np.uintc).max, ValueError), (2**80, ValueError),
])
def test_invalid_ids_raise_before_writing_or_calling_a_predicate(value, error):
    tria = square()
    face = faces(tria)[0]
    with pytest.raises(error, match="boundary_id"):
        face.set_boundary_id(value)
    with pytest.raises(error, match="boundary_id"):
        face.boundary_id = value
    with pytest.raises(error, match="boundary_id"):
        tria.mark_boundary(lambda point: pytest.fail("called with an invalid ID"),
                           boundary_id=value)
    assert face.boundary_id == 0


def test_empty_mesh_and_unavailable_dimension():
    empty = d.Triangulation()
    empty.mark_boundary(lambda point: pytest.fail("empty mesh has no faces"), boundary_id=6)
    assert empty.boundary_ids() == []
    with pytest.raises(TypeError, match="callable|Callable"):
        empty.mark_boundary(None, boundary_id=6)
    with pytest.raises(NotImplementedError, match=r"mark_boundary.*\(3, 3\)"):
        d.Dimensions(3).Triangulation().mark_boundary(lambda point: True, boundary_id=6)


def test_interior_and_stale_faces_cannot_be_relabelled():
    tria = square()
    tria.refine_global(1)
    cell = next(iter(tria.active_cells()))
    interior = next(face for face in cell.faces() if not face.at_boundary)
    with pytest.raises(ValueError, match="interior face"):
        interior.set_boundary_id(2)
    stale = faces(tria)[0]
    tria.refine_global(1)
    with pytest.raises(ValueError, match="stale after a triangulation change"):
        stale.boundary_id = 2
    assert tria.boundary_ids() == [0]


def test_predicate_failure_and_reentrant_boundary_writes_leave_markers_unchanged():
    tria = square(colorize=True)
    before = markers(tria)
    visits = 0

    def fail_after_selecting(point):
        nonlocal visits
        assert markers(tria) == before
        visits += 1
        if visits == 2:
            raise RuntimeError("selection failed")
        return True

    with pytest.raises(RuntimeError, match="selection failed"):
        tria.mark_boundary(fail_after_selecting, boundary_id=8)
    assert visits == 2 and markers(tria) == before

    first_face = faces(tria)[0]
    with pytest.raises(ValueError, match="while evaluating a boundary predicate"):
        tria.mark_boundary(lambda point: first_face.set_boundary_id(19), boundary_id=8)
    with pytest.raises(ValueError, match="while evaluating a boundary predicate"):
        tria.mark_boundary(lambda point: tria.mark_boundary(lambda other: True, boundary_id=19),
                           boundary_id=8)
    assert markers(tria) == before
    tria.mark_boundary(lambda point: True, boundary_id=8)
    assert tria.boundary_ids() == [8]


def test_topology_change_on_last_callback_discards_the_whole_selection():
    tria = square()
    visits = 0

    def refine_after_selecting(point):
        nonlocal visits
        visits += 1
        if visits == 4:
            tria.refine_global(1)
        return True

    with pytest.raises(ValueError, match="stale after a triangulation change"):
        tria.mark_boundary(refine_after_selecting, boundary_id=8)
    assert visits == 4 and tria.n_active_cells() == 4
    assert tria.boundary_ids() == [0]


def test_live_faces_fresh_traces_and_assembled_snapshots(tmp_path):
    tria = square()
    tria.refine_global(1)
    V = d.FunctionSpace(tria, "Q", 1)
    dh = V.dof_handler
    grid_generation, layout_generation = tria.generation, dh.layout_generation
    geometric = iter(tria.cells())
    dof_cell = next(iter(V.active_cells()))
    dof_indices = dof_cell.dof_indices.copy()
    old_face = next(face for face in faces(tria) if face.center[0] == -1.)
    points = d.DoFTools.map_dofs_to_support_points(dh)

    old_trace = d.VectorTools.interpolate_boundary_values(dh, 0, 3.)
    trial, test = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = (ufl.inner(ufl.grad(trial), ufl.grad(test)) + trial * test) * ufl.dx
    system = d.assemble_system(a, test * ufl.dx, [d.DirichletBC(V, 3., 0)], cache_dir=tmp_path)
    old_rhs = system.rhs.copy()
    old_product = system.matrix.vmult([1.] * V.n_dofs)

    tria.mark_boundary(lambda x: x[0] == -1., boundary_id=7)
    assert old_face.boundary_id == 7
    assert next(geometric).level == 0
    assert (tria.generation, dh.layout_generation) == (grid_generation, layout_generation)
    np.testing.assert_array_equal(dof_cell.dof_indices, dof_indices)
    np.testing.assert_array_equal(d.DoFTools.map_dofs_to_support_points(dh), points)

    trace = d.VectorTools.interpolate_boundary_values(dh, 7, 9.)
    expected = {i: 9. for i, x in enumerate(points) if x[0] == -1.}
    assert dict(trace) == expected
    assert dict(old_trace) == {i: 3. for i, x in enumerate(points) if np.any(np.abs(x) == 1.)}
    fresh = d.Dimensions(2).prepare_constraints(V, [d.DirichletBC(V, 9., 7)])
    assert {i: fresh.inhomogeneity(i) for i in range(V.n_dofs) if fresh.is_constrained(i)} == expected
    assert {i: system.constraints.inhomogeneity(i) for i in dict(old_trace)} == dict(old_trace)
    np.testing.assert_array_equal(system.rhs, old_rhs)
    np.testing.assert_array_equal(system.matrix.vmult([1.] * V.n_dofs), old_product)


def test_boundary_ids_and_manifold_ids_control_distinct_data():
    meshes = [square(colorize=True), square(colorize=True)]
    for tria in meshes:
        tria.set_manifold(37, d.SphericalManifold())
        tria.set_all_manifold_ids_on_boundary(37)
    meshes[0].mark_boundary(lambda point: True, boundary_id=9)
    for tria in meshes:
        tria.refine_global(1)
    assert meshes[0].boundary_ids() == [9]
    assert meshes[1].boundary_ids() == [0, 1, 2, 3]
    marked_vertices, control_vertices = [
        {tuple(vertex) for cell in tria.active_cells() for vertex in cell.vertices}
        for tria in meshes
    ]
    assert marked_vertices == control_vertices
    assert min(y for x, y in marked_vertices) == pytest.approx(-np.sqrt(2.))
