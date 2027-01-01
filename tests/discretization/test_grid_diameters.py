"""Verify the native active-cell diameter reductions and their Python API."""

import math

import numpy as np
import pytest

import dealii as d

pytest.importorskip("dealii._native")


@pytest.mark.parametrize("dim, spacedim", ((1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3)))
def test_diameter_of_one_cell_in_each_dimension_pair(dim, spacedim):
    api = d.Dimensions(dim, spacedim)
    tria = api.Triangulation()
    if dim == spacedim:
        api.GridGenerator.hyper_cube(tria)
    elif dim == 1:
        api.GridGenerator.line_segment(tria, [0.] * spacedim, [1.] + [0.] * (spacedim - 1))
    else:
        api.GridGenerator.parallelogram(tria, (0., 0., 0.), (1., 0., 0.), (0., 1., 0.))
    expected = math.sqrt(dim)
    mapping = tria.get_default_mapping()
    assert api.GridTools.minimal_cell_diameter(tria, mapping=mapping) == pytest.approx(expected)
    assert api.GridTools.maximal_cell_diameter(tria, mapping=mapping) == pytest.approx(expected)
    assert tria.hmin == pytest.approx(expected)
    assert tria.hmax == pytest.approx(expected)
    with pytest.raises(AttributeError):
        tria.hmin = 1.


def test_diameters_follow_nonuniform_refinement_geometry_edits_and_coarsening():
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [2, 1], (0., 0.), (2., 1.))
    next(iter(tria.active_cells())).set_refine_flag()
    tria.prepare_coarsening_and_refinement()
    tria.execute_coarsening_and_refinement()
    expected = math.sqrt(2.)
    assert tria.n_active_cells() == 5
    assert tria.hmin == pytest.approx(expected / 2.)
    assert tria.hmax == pytest.approx(expected)
    cell_diameters = np.asarray(tria.cell_diameters())
    assert tria.hmin == pytest.approx(cell_diameters.min())
    assert tria.hmax == pytest.approx(cell_diameters.max())

    with tria.edit_vertices() as coordinates:
        coordinates[:] *= 2.
    assert tria.hmin == pytest.approx(expected)
    assert tria.hmax == pytest.approx(2. * expected)

    for cell in tria.active_cells():
        if cell.level > 0:
            cell.set_coarsen_flag()
    tria.prepare_coarsening_and_refinement()
    tria.execute_coarsening_and_refinement()
    assert tria.n_active_cells() == 2
    assert tria.hmin == pytest.approx(2. * expected)
    assert tria.hmax == pytest.approx(2. * expected)


def test_triangle_uses_its_default_mapping_and_rejects_incompatible_mappings():
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(
        tria, [1, 1], (0., 0.), (2., 1.),
    )
    expected = math.sqrt(5.)
    assert tria.hmin == pytest.approx(expected)
    assert tria.hmax == pytest.approx(expected)
    for diameter in (d.GridTools.minimal_cell_diameter, d.GridTools.maximal_cell_diameter):
        with pytest.raises(ValueError, match="mapping|Mapping"):
            diameter(tria, mapping=d.MappingQ(2))
        with pytest.raises(ValueError, match="dimensions"):
            diameter(tria, mapping=d.Dimensions(3, 3).MappingQ1())
        with pytest.raises(TypeError, match="Mapping"):
            diameter(tria, mapping=object())


def test_empty_triangulation_has_no_diameter():
    tria = d.Triangulation()
    for name in ("hmin", "hmax"):
        with pytest.raises(ValueError, match="active cells"):
            getattr(tria, name)
    for diameter in (d.GridTools.minimal_cell_diameter, d.GridTools.maximal_cell_diameter):
        with pytest.raises(TypeError, match="Triangulation"):
            diameter(object())


def test_step24_disk_diameter_and_time_increment():
    tria = d.Triangulation()
    d.GridGenerator.hyper_ball(tria, center=(0., 0.), radius=1.)
    tria.refine_global(7)
    assert tria.n_active_cells() == 81920
    native_cell_diameters = np.asarray(tria.cell_diameters())
    assert tria.hmin == pytest.approx(native_cell_diameters.min(), rel=1e-13)
    assert tria.hmax == pytest.approx(native_cell_diameters.max(), rel=1e-13)
    mapping = d.MappingQ(2)
    assert d.GridTools.minimal_cell_diameter(tria, mapping=mapping) == pytest.approx(tria.hmin, rel=1e-13)
    # Independent deal.II 9.8.0 Step-24 setup, before distributing DoFs.
    assert tria.hmin == pytest.approx(0.0064720869120795622, rel=1e-13)
    assert tria.hmax == pytest.approx(0.013920084250823283, rel=1e-13)
    time_increment = tria.hmin / (1.437 * math.sqrt(tria.dim))
    assert time_increment == pytest.approx(0.0031847296756855673, rel=1e-13)
