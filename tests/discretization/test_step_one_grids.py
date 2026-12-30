"""Public square and annulus construction for the first two tutorials."""

import math

import numpy as np
import pytest
import ufl

import dealii as d


@pytest.fixture
def tria():
    pytest.importorskip("dealii._native")
    return d.Triangulation()


@pytest.mark.parametrize("bounds,colors,boundary_ids", [
    ((), False, [0]),
    ((-1, 1), True, [0, 1, 2, 3]),
])
def test_square_generation_and_refinement(tria, bounds, colors, boundary_ids):
    d.GridGenerator.hyper_cube(tria, *bounds, colorize=colors)
    assert tria.generation == 1 and tria.n_active_cells() == 1
    assert tria.boundary_ids() == boundary_ids
    domain = tria.ufl_domain()
    assert domain.ufl_cell() == ufl.quadrilateral
    assert (tria.get_default_mapping().dim, tria.get_default_mapping().spacedim) == (2, 2)
    tria.refine_global(4)
    assert tria.n_active_cells() == 256 and tria.generation == 2
    assert tria.boundary_ids() == boundary_ids and tria.ufl_domain() is domain


@pytest.mark.parametrize("count,colorize,boundary_ids", [
    (np.int64(10), False, [0]),
    (5, True, [0, 1]),
])
def test_translated_shell_accepts_numpy_and_releases_input(tria, count, colorize, boundary_ids):
    data = np.array([1., 9., 0., 9.], dtype=np.float32)
    center = data[::2]
    assert not center.flags.c_contiguous
    d.GridGenerator.hyper_shell(tria, center, 0.5, 1.0, count, colorize=colorize)
    data.fill(np.nan)
    del center, data
    assert tria.n_active_cells() == count
    assert tria.boundary_ids() == boundary_ids and tria.generation == 1
    domain = tria.ufl_domain()
    tria.refine_global(1)
    assert tria.n_active_cells() == count * 4
    assert tria.boundary_ids() == boundary_ids and tria.ufl_domain() is domain


def test_shell_automatic_count_uses_native_default(tria):
    d.GridGenerator.hyper_shell(tria, (1., 0.), 0.2, 0.5, colorize=True)
    assert tria.n_active_cells() == 8
    assert tria.boundary_ids() == [0, 1]


def test_new_generators_reject_populated_targets(tria):
    d.GridGenerator.hyper_shell(tria, [1., 0.], 0.5, 1.0, 5)
    domain = tria.ufl_domain()
    for generate in (lambda: d.GridGenerator.hyper_cube(tria),
                     lambda: d.GridGenerator.hyper_shell(tria, (0., 0.), 0.5, 1.)):
        with pytest.raises(ValueError, match="must be empty"):
            generate()
        assert tria.n_active_cells() == 5 and tria.generation == 1
        assert tria.ufl_domain() is domain


@pytest.mark.parametrize("bounds", [(1., 1.), (1., 0.), (0., np.inf), (np.nan, 1.)])
def test_invalid_bounds_leave_target_empty(tria, bounds):
    with pytest.raises(ValueError, match="finite bounds"):
        d.GridGenerator.hyper_cube(tria, *bounds)
    assert tria.n_active_cells() == 0 and tria.generation == 0
    d.GridGenerator.hyper_cube(tria)
    assert tria.n_active_cells() == 1


@pytest.mark.parametrize("center,inner,outer,count,error,diagnostic", [
    ([1.], 0.5, 1.0, 0, ValueError, "point of length"),
    ([1., 0., 0.], 0.5, 1.0, 0, ValueError, "point of length"),
    (np.zeros((1, 2)), 0.5, 1.0, 0, ValueError, "point of length"),
    ([1., np.nan], 0.5, 1.0, 0, ValueError, "finite center"),
    ([np.inf, 0.], 0.5, 1.0, 0, ValueError, "finite center"),
    ([1.j, 0.], 0.5, 1.0, 0, TypeError, "center coordinate"),
    (["1", "0"], 0.5, 1.0, 0, TypeError, "center coordinate"),
    ([1., 0.], 0., 1.0, 0, ValueError, "finite radii"),
    ([1., 0.], 1.0, 0.5, 0, ValueError, "finite radii"),
    ([1., 0.], 0.5, np.inf, 0, ValueError, "finite radii"),
    ([1., 0.], 0.5, 1.0, -1, ValueError, "n_cells"),
    ([1., 0.], 0.5, 1.0, 1, ValueError, "cell count"),
    ([1., 0.], 0.5, 1.0, 2, ValueError, "cell count"),
    ([1., 0.], 0.5, 1.0, 2**64, ValueError, "n_cells"),
    ([1., 0.], 0.5, 1.0, 5.0, TypeError, "n_cells"),
    ([1., 0.], 0.5, 1.0, True, TypeError, "n_cells"),
    ([1., 0.], 1.0, math.nextafter(1.0, 2.0), 0, ValueError, "cell count"),
])
def test_invalid_shell_leaves_target_empty(tria, center, inner, outer, count, error, diagnostic):
    with pytest.raises(error, match=diagnostic):
        d.GridGenerator.hyper_shell(tria, center, inner, outer, count)
    assert tria.n_active_cells() == 0 and tria.generation == 0
    d.GridGenerator.hyper_shell(tria, [1., 0.], 0.5, 1.0, 5)
    assert tria.n_active_cells() == 5


def test_default_dimensions_context_and_unavailable_pairs(tria):
    context = d.Dimensions(2)
    assert context.GridGenerator.hyper_cube is d.GridGenerator.hyper_cube
    assert context.GridGenerator.hyper_shell is d.GridGenerator.hyper_shell
    context.GridGenerator.hyper_shell(tria, np.array([1., 0.]), 0.5, 1.0, 5)
    assert tria.n_active_cells() == 5

    surface = d.Dimensions(2, 3)
    with pytest.raises(ValueError, match=r"GridGenerator.hyper_shell expects dimensions \(2, 3\)"):
        surface.GridGenerator.hyper_shell(tria, [1., 0., 0.], 0.5, 1.0, 5)
    with pytest.raises(ValueError, match=r"GridGenerator.hyper_cube expects dimensions \(2, 3\)"):
        surface.GridGenerator.hyper_cube(tria)


def test_generator_checks_target_dimensions_before_population(tria):
    class EmbeddedTriangulation(d.Triangulation):
        spacedim = 3

    embedded = EmbeddedTriangulation()
    with pytest.raises(ValueError, match=r"GridGenerator.hyper_shell expects dimensions \(2, 2\)"):
        d.GridGenerator.hyper_shell(embedded, [1., 0., 0.], 0.5, 1.0, 5)
    with pytest.raises(ValueError, match=r"GridGenerator.hyper_cube expects dimensions \(2, 2\)"):
        d.GridGenerator.hyper_cube(embedded)
    surface = d.Dimensions(2, 3)
    with pytest.raises(NotImplementedError, match="GridGenerator.hyper_shell"):
        surface.GridGenerator.hyper_shell(embedded, [1., 0., 0.], 0.5, 1.0, 5)
    with pytest.raises(NotImplementedError, match="GridGenerator.hyper_cube"):
        surface.GridGenerator.hyper_cube(embedded)
    assert embedded.n_active_cells() == 0 and embedded.generation == 0
