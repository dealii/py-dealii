"""Fixed physical probe location, ordering and evaluation snapshots."""

import gc

import numpy as np
import pytest
import ufl

import dealii as d
native = pytest.importorskip("dealii._native")


def space(*, vector=False):
    tria = d.Triangulation()
    d.GridGenerator.hyper_cube(tria)
    tria.refine_global(1)
    create = d.VectorFunctionSpace if vector else d.FunctionSpace
    return create(tria, "Q", 1)


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0., atol=3e-12)


@pytest.mark.parametrize("vector", [False, True])
def test_probe_order_duplicate_points_and_edits(monkeypatch, vector):
    V = space(vector=vector)
    p = d.Function(V)
    p.assign(np.arange(V.n_dofs, dtype=float))
    points = np.array([[.75, .2], [1., 1.], [.5, .5], [.1, .4], [.75, .2], [.5, .0]])
    original = points.copy()
    locate = native._locate_point_plan
    calls = []

    def spy(layout, mapping, coordinates):
        calls.append(coordinates.copy())
        return locate(layout, mapping, coordinates)

    monkeypatch.setattr(native, "_locate_point_plan", spy)
    probes = d.Dimensions(2).PointEvaluation(V, points, mapping=d.MappingQ1())
    points[:] = 100.
    del points
    gc.collect()

    first = probes.evaluate(p)
    close(first, p.at(original))
    close(first[1], d.VectorTools.point_value(p, original[1]))
    close(first[0], first[4])
    assert first.shape == ((len(original), 2) if vector else (len(original),))

    with p.edit() as values:
        values[:] *= 2.
    second = probes.evaluate(p)
    close(second, p.at(original))
    close(second, 2. * first)
    assert not np.shares_memory(first, second)
    p.assign(np.full(V.n_dofs, 3.))
    close(probes.evaluate(p), 3.)
    close(first, second / 2.)

    if hasattr(p, "swap"):
        source = d.Function(V)
        source.assign(np.full(V.n_dofs, 4.))
        p.swap(source)
        close(probes.evaluate(p), 4.)
        close(probes.evaluate(source), 3.)

    np.testing.assert_array_equal(probes.found, True)
    assert len(calls) == 1
    assert len(calls[0]) == len(original) - 1


@pytest.mark.parametrize("vector", [False, True])
def test_missing_points_and_empty_batches_keep_shape(vector):
    V = space(vector=vector)
    field = d.Function(V)
    field.assign(np.ones(V.n_dofs))
    probes = d.PointEvaluation(V, [(0., 0.), (2., .5), (.7, .2), (2., .5)])
    np.testing.assert_array_equal(probes.found, [True, False, True, False])
    mask = probes.found
    assert not mask.flags.writeable
    mask.setflags(write=True)
    mask[:] = True
    np.testing.assert_array_equal(probes.found, [True, False, True, False])
    with pytest.raises(ValueError, match="point at index 1 is outside"):
        probes.evaluate(field)
    with pytest.raises(ValueError, match="missing must be"):
        probes.evaluate(field, missing="drop")
    result = probes.evaluate(field, missing="nan")
    close(result[[0, 2]], 1.)
    assert np.isnan(result[[1, 3]]).all()

    empty = d.PointEvaluation(V, np.empty((0, 2)))
    assert empty.found.shape == (0,)
    assert empty.evaluate(field).shape == ((0, 2) if vector else (0,))
    with pytest.raises(ValueError, match="shape"):
        d.PointEvaluation(V, [0., 0.])
    with pytest.raises(ValueError, match="finite"):
        d.PointEvaluation(V, [(np.nan, 0.)])
    other = d.Function(d.FunctionSpace(V.triangulation, "Q", 1))
    with pytest.raises(ValueError, match="same DoF layout"):
        probes.evaluate(other, missing="nan")


@pytest.mark.parametrize("change", ["topology", "geometry", "numbering", "mapping"])
def test_stale_plan_requires_rebuild(change):
    V = space()
    tria = V.triangulation
    field = d.Function(V)
    mapping = d.MappingQCache(1)
    mapping.initialize(d.MappingQ1(), tria)
    probes = d.PointEvaluation(V, [(0.25, 0.25)], mapping=mapping)
    close(probes.evaluate(field), 0.)

    if change == "topology":
        tria.refine_global(1)
    elif change == "geometry":
        with tria.edit_vertices() as points:
            points[:, 0] += .4
    elif change == "numbering":
        d.DoFRenumbering.Cuthill_McKee(V.dof_handler)
    else:
        mapping.initialize(d.MappingQ1(), tria)

    with pytest.raises(ValueError, match="Rebuild PointEvaluation"):
        probes.evaluate(field, missing="nan")


def test_detector_ring_matches_physical_queries_in_every_frame(monkeypatch):
    tria = d.Triangulation()
    d.GridGenerator.hyper_ball(tria)
    tria.refine_global(2)
    V = d.FunctionSpace(tria, "Q", 1)
    p = d.Function(V)
    x = ufl.SpatialCoordinate(V.ufl_domain())
    p.interpolate(x[0] - 2. * x[1])
    angles = -2. * np.pi * np.arange(160) / 160
    points = .5 * np.column_stack((np.cos(angles), np.sin(angles)))
    locate = native._locate_point_plan
    calls = []

    def spy(layout, mapping, coordinates):
        calls.append(len(coordinates))
        return locate(layout, mapping, coordinates)

    monkeypatch.setattr(native, "_locate_point_plan", spy)
    probes = d.PointEvaluation(V, points)
    np.testing.assert_array_equal(probes.found, True)
    close(points[0], [.5, 0.])
    assert points[1, 1] < 0. < points[-1, 1]
    expected = points[:, 0] - 2. * points[:, 1]
    signals = []
    for frame in range(3):
        values = probes.evaluate(p)
        signals.append(values)
        close(values, p.at(points))
        close(values, expected + frame)
        with p.edit() as field:
            field[:] += 1.
    close(np.stack(signals), expected[None, :] + np.arange(3)[:, None])
    assert calls == [160]
