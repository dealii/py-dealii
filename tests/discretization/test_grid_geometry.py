"""Domain diameter and native triangulation smoothing are independent options."""

import numpy as np
import pytest

import dealii as d

pytest.importorskip("dealii._native")


def test_domain_diameter_uses_boundary_vertices_even_after_refinement():
    square = d.Triangulation()
    d.GridGenerator.hyper_cube(square)
    assert d.GridTools.diameter(square) == pytest.approx(np.sqrt(2.), rel=0., abs=1e-14)
    square.refine_global(2)
    assert d.GridTools.diameter(square) == pytest.approx(np.sqrt(2.), rel=0., abs=1e-14)

    plane = d.Dimensions(2)
    rectangle = plane.Triangulation()
    plane.GridGenerator.subdivided_hyper_rectangle(rectangle, [3, 5], (2., 4.), (5., 8.))
    assert plane.GridTools.diameter(rectangle) == pytest.approx(5., rel=0., abs=1e-14)

    space = d.Dimensions(3)
    box = space.Triangulation()
    space.GridGenerator.subdivided_hyper_rectangle(box, [2, 2, 2], (0., 0., 0.), (2., 3., 6.))
    assert space.GridTools.diameter(box) == pytest.approx(7., rel=0., abs=1e-14)
    with pytest.raises(ValueError, match="dimensions"):
        d.GridTools.diameter(box)
    with pytest.raises(ValueError, match="populated triangulation"):
        d.GridTools.diameter(d.Triangulation())


def test_native_smoothing_flags_precede_grid_creation():
    api = d.Dimensions(2)
    assert api.MeshSmoothing is d.MeshSmoothing
    assert d.Triangulation().smoothing == d.MeshSmoothing.none
    mesh = api.Triangulation(smoothing=d.MeshSmoothing.maximum_smoothing)
    assert mesh.smoothing == d.MeshSmoothing.maximum_smoothing
    api.GridGenerator.hyper_cube(mesh)
    mesh.refine_global(1)
    assert mesh.smoothing == d.MeshSmoothing.maximum_smoothing
    assert mesh.n_active_cells() == 4

    flags = (d.MeshSmoothing.limit_level_difference_at_vertices
             | d.MeshSmoothing.eliminate_unrefined_islands)
    volume = d.Dimensions(3)
    other = volume.Triangulation(smoothing=flags)
    assert other.smoothing == flags
    volume.GridGenerator.hyper_cube(other)
    assert other.smoothing == flags
    assert other.n_active_cells() == 1
    with pytest.raises(TypeError):
        d.Triangulation(smoothing="maximum_smoothing")
