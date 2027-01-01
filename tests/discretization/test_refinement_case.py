"""Checked pending and executed refinement cases on native cells."""

import numpy as np
import pytest

import dealii as d

pytest.importorskip("dealii._native")


@pytest.mark.parametrize(("dim", "axes"), [(2, (0,)), (2, (1,)), (3, (2,)), (3, (0, 2)), (3, (1, 2))])
def test_directional_cut_and_fresh_parent(dim, axes):
    ctx = d.Dimensions(dim)
    cases = ctx.RefinementCase
    if dim == 2:
        assert cases is d.RefinementCase
    mesh = ctx.Triangulation()
    ctx.GridGenerator.hyper_cube(mesh)
    parent = next(iter(mesh.active_cells()))
    parent_id = parent.id
    space = ctx.FunctionSpace(mesh, "Q", 1)
    dof_cell = next(iter(space.active_cells()))

    assert not parent.refine_flag
    assert parent.refinement_case() == cases.no_refinement
    cut = cases.no_refinement
    for axis in axes:
        cut |= cases.cut_axis(np.int64(axis))
    dof_cell.set_refine_flag(cut)
    assert parent.refine_flag and parent.refine_flag_set() == cut
    assert parent.pending_refinement_case == cut
    assert parent.executed_refinement_case == cases.no_refinement
    parent.clear_refine_flag()
    assert dof_cell.refine_flag_set() == cases.no_refinement

    if len(axes) == 1:
        parent.set_refine_flag(axis=axes[0])
    else:
        parent.set_refine_flag(case=cut)
    mesh.prepare_coarsening_and_refinement()
    assert parent.refine_flag_set() == cut
    mesh.execute_coarsening_and_refinement()

    with pytest.raises(ValueError, match="stale"):
        parent.refinement_case()
    with pytest.raises(ValueError, match="stale"):
        dof_cell.refine_flag_set()
    parent = next(cell for cell in mesh.cells() if cell.level == 0 and cell.id == parent_id)
    assert parent.refinement_case() == cut
    assert parent.executed_refinement_case == cut
    with pytest.raises(ValueError, match="active"):
        parent.refine_flag_set()
    children = parent.children()
    assert len(children) == mesh.n_active_cells() == 2 ** len(axes)
    for axis in range(dim):
        expected = {0.25, 0.75} if axis in axes else {0.5}
        assert {child.center[axis] for child in children} == expected
        assert all(child.refinement_case() == cases.no_refinement for child in children)
    child = children[0]
    child.set_coarsen_flag()
    assert child.coarsen_flag and not child.refine_flag
    child.clear_coarsen_flag()
    assert not child.coarsen_flag
    for child in children:
        child.set_coarsen_flag()
    mesh.execute_coarsening_and_refinement()
    restored = next(iter(mesh.active_cells()))
    assert mesh.n_active_cells() == 1
    assert restored.id == parent_id
    assert restored.refinement_case() == cases.no_refinement


def test_dimension_validation_and_existing_isotropic_calls():
    cases = d.RefinementCase
    volume_cases = d.Dimensions(3).RefinementCase
    assert not hasattr(cases, "cut_z")
    assert cases.cut_x | cases.cut_y == cases.cut_xy == cases.isotropic_refinement
    assert volume_cases.cut_x | volume_cases.cut_z == volume_cases.cut_xz
    assert volume_cases.cut_y | volume_cases.cut_z == volume_cases.cut_yz
    assert volume_cases.cut_xyz == volume_cases.isotropic_refinement
    assert (volume_cases.cut_xy & volume_cases.cut_xz) == volume_cases.cut_x
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)
    cell = next(iter(mesh.active_cells()))
    for axis in (-1, 2, 1 << 100):
        with pytest.raises(ValueError, match="axis"):
            cases.cut_axis(axis)
        with pytest.raises(ValueError, match="axis"):
            cell.set_refine_flag(axis=axis)
    for axis in (True, 1.5, "x"):
        with pytest.raises(TypeError, match="integer"):
            cell.set_refine_flag(axis=axis)
    with pytest.raises(TypeError):
        cell.set_refine_flag(volume_cases.cut_x)
    with pytest.raises(TypeError):
        cell.set_refine_flag(cases.cut_x, axis=1)
    with pytest.raises(TypeError):
        cell.set_refine_flag(0)
    assert not cell.refine_flag
    cell.set_refine_flag()
    assert cell.refine_flag_set() == cases.isotropic_refinement
    cell.set_refine_flag(cases.no_refinement)
    assert not cell.refine_flag
    cell.set_refine_flag()
    mesh.execute_coarsening_and_refinement()
    assert mesh.n_active_cells() == 4

    child = next(iter(mesh.active_cells()))
    child.set_coarsen_flag()
    with pytest.raises(ValueError, match="flagged for coarsening"):
        child.set_refine_flag(axis=0)
    child.clear_coarsen_flag()
    child.set_refine_flag(axis=0)
    with pytest.raises(ValueError, match="flagged for refinement"):
        child.set_coarsen_flag()


def test_triangle_keeps_isotropic_refinement():
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(mesh, [1, 1], (0., 0.), (1., 1.))
    cell = next(iter(mesh.active_cells()))
    for args, kwargs in [((d.RefinementCase.cut_y,), {}), ((), {"axis": 0})]:
        with pytest.raises(ValueError, match="hypercube"):
            cell.set_refine_flag(*args, **kwargs)
    assert not cell.refine_flag
    cell.set_refine_flag()
    assert cell.refine_flag_set() == d.RefinementCase.isotropic_refinement
    mesh.execute_coarsening_and_refinement()
    assert len(next(cell for cell in mesh.cells() if cell.has_children).children()) == 4


def test_cut_axis_is_local_on_a_rotated_cell():
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)
    with mesh.edit_vertices() as points:
        points[:] = points @ np.array([[0., 1.], [-1., 0.]])
    cell = next(iter(mesh.active_cells()))
    cell.set_refine_flag(axis=0)
    mesh.execute_coarsening_and_refinement()
    parent = next(cell for cell in mesh.cells() if cell.level == 0)
    assert parent.refinement_case() == d.RefinementCase.cut_x
    assert {tuple(child.center) for child in parent.children()} == {(-0.5, 0.25), (-0.5, 0.75)}


def test_preparation_can_add_a_coarse_neighbor_cut():
    cases = d.RefinementCase
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [2, 1], (0., 0.), (2., 1.))
    left = next(cell for cell in mesh.active_cells() if cell.center[0] < 1)
    left.set_refine_flag(axis=1)
    mesh.execute_coarsening_and_refinement()

    bottom = next(cell for cell in mesh.active_cells() if tuple(cell.center) == (0.5, 0.25))
    coarse = next(cell for cell in mesh.active_cells() if cell.center[0] > 1)
    coarse_id = coarse.id
    bottom.set_refine_flag(axis=1)
    assert coarse.refine_flag_set() == cases.no_refinement
    assert mesh.prepare_coarsening_and_refinement()
    assert coarse.refine_flag_set() == cases.isotropic_refinement
    assert coarse.refinement_case() == cases.no_refinement
    mesh.execute_coarsening_and_refinement()

    parent = next(cell for cell in mesh.cells() if cell.id == coarse_id)
    assert parent.refinement_case() == cases.isotropic_refinement
    assert len(parent.children()) == 4
