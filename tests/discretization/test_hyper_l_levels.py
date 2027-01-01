"""Native hyper-L geometry and checked active levels."""

import numpy as np
import pytest

import dealii as d

pytest.importorskip("dealii._native")


def identifiers(cells):
    return [cell.id for cell in cells]


def test_coarse_and_globally_refined_l_shape():
    mesh = d.Triangulation()
    generation = mesh.generation
    d.GridGenerator.hyper_L(mesh, colorize=True)
    assert mesh.generation == generation + 1
    assert mesh.n_active_cells() == 3
    assert mesh.n_levels() == 1
    assert mesh.boundary_ids() == [0, 1, 2, 3, 4, 5]
    assert {tuple(cell.center) for cell in mesh.active_cells()} == {
        (-.5, -.5), (.5, -.5), (-.5, .5),
    }
    boundary = {tuple(face.center): face.boundary_id for cell in mesh.active_cells()
                for face in cell.faces() if face.at_boundary}
    assert boundary[(.5, 0.)] == 3
    assert boundary[(0., .5)] == 4
    assert sum(cell.measure for cell in mesh.active_cells()) == pytest.approx(3.)
    assert identifiers(mesh.active_cells_on_level(0)) == identifiers(mesh.active_cells())

    mesh.refine_global(2)
    assert mesh.n_active_cells() == 48
    assert len(list(mesh.active_cells_on_level(2))) == 48
    assert not list(mesh.active_cells_on_level(0))
    assert not list(mesh.active_cells_on_level(1))
    assert len(list(mesh.cells())) == 63
    assert d.FunctionSpace(mesh, "Q", 1).n_dofs == 65


def test_dimensions_bounds_and_empty_destination():
    api = d.Dimensions(2)
    mesh = api.Triangulation()
    for left, right in ((2., 2.), (3., 2.), (float("nan"), 1.), (1.e308, 1.5e308)):
        with pytest.raises(ValueError, match="finite bounds"):
            api.GridGenerator.hyper_L(mesh, left, right)
    with pytest.raises(TypeError, match="real number"):
        api.GridGenerator.hyper_L(mesh, False, 2.)
    assert mesh.generation == 0
    assert mesh.n_active_cells() == 0
    with pytest.raises(IndexError, match="level is out of range"):
        list(mesh.active_cells_on_level(0))

    api.GridGenerator.hyper_L(mesh, 2., 4.)
    assert {tuple(cell.center) for cell in mesh.active_cells()} == {
        (2.5, 2.5), (3.5, 2.5), (2.5, 3.5),
    }
    assert mesh.boundary_ids() == [0]
    generation = mesh.generation
    with pytest.raises(ValueError, match="must be empty"):
        api.GridGenerator.hyper_L(mesh)
    assert mesh.generation == generation
    for level in (-1, 1, 2**64):
        with pytest.raises(IndexError, match="level is out of range"):
            mesh.active_cells_on_level(level)
    for level in (True, 0.5):
        with pytest.raises(TypeError, match="level must be an integer"):
            mesh.active_cells_on_level(level)

    volume = d.Dimensions(3)
    with pytest.raises(NotImplementedError, match="hyper_L is unavailable"):
        volume.GridGenerator.hyper_L(volume.Triangulation())


def clear_outside_levels(mesh):
    for cell in mesh.active_cells_on_level(2):
        cell.clear_coarsen_flag()
    if mesh.n_levels() > 6:
        for cell in mesh.active_cells_on_level(6):
            cell.clear_refine_flag()


def test_adaptive_active_levels_and_flag_clearing():
    mesh = d.Triangulation()
    d.GridGenerator.hyper_L(mesh)
    mesh.refine_global(2)
    clear_outside_levels(mesh)  # Level 6 does not exist yet.
    for _ in range(4):
        corner = min(mesh.active_cells(), key=lambda cell: sum(cell.center))
        corner.set_refine_flag()
        mesh.execute_coarsening_and_refinement()
    assert mesh.n_levels() == 7

    active = list(mesh.active_cells())
    for level in range(mesh.n_levels()):
        expected = [cell.id for cell in active if cell.level == level]
        selected = mesh.active_cells_on_level(np.int64(level))
        assert identifiers(selected) == expected
        assert identifiers(selected) == expected
    assert any(cell.has_children and cell.level == 2 for cell in mesh.cells())

    # Concentrate the large indicators on fine cells and the small ones
    # on level 2. The level filters apply after native fractional marking.
    indicators = np.array([100. if cell.level == 6 else .01 if cell.level == 2 else 1.
                           for cell in active])
    d.GridRefinement.refine_and_coarsen_fixed_fraction(
        mesh, d.CellData(mesh, indicators), refine_fraction=.4, coarsen_fraction=.1,
    )
    before = {cell.id: (cell.refine_flag, cell.coarsen_flag) for cell in active}
    assert any(cell.level == 6 and cell.refine_flag for cell in active)
    assert any(cell.level == 2 and cell.coarsen_flag for cell in active)
    clear_outside_levels(mesh)
    for cell in active:
        marked, coarsen = before[cell.id]
        assert cell.refine_flag == (marked and cell.level != 6)
        assert cell.coarsen_flag == (coarsen and cell.level != 2)

    selected = mesh.active_cells_on_level(6)
    iterator = iter(selected)
    old = next(iterator)
    old.set_refine_flag()
    mesh.prepare_coarsening_and_refinement()
    mesh.execute_coarsening_and_refinement()
    with pytest.raises(ValueError, match="stale"):
        next(iterator)
    with pytest.raises(ValueError, match="stale"):
        list(selected)
    with pytest.raises(ValueError, match="stale"):
        _ = old.center


def test_volume_active_levels_keep_ordinary_handles():
    api = d.Dimensions(3)
    mesh = api.Triangulation()
    api.GridGenerator.hyper_cube(mesh)
    mesh.refine_global(1)
    assert not list(mesh.active_cells_on_level(0))
    cells = list(mesh.active_cells_on_level(1))
    assert len(cells) == 8
    assert all(isinstance(cell, api.TriangulationCell) and cell.level == 1 for cell in cells)
