"""Test the installed support-point API and the snapshot's lifetime."""

import gc
import weakref

import numpy as np
import pytest


d = pytest.importorskip("dealii")
pytest.importorskip("dealii._native")


def rectangle(*, simplices=False, subdivisions=(2, 3)):
    tria = d.Triangulation()
    if simplices:
        generate = d.GridGenerator.subdivided_hyper_rectangle_with_simplices
    else:
        generate = d.GridGenerator.subdivided_hyper_rectangle
    generate(tria, subdivisions, (1, -3), (5, 3))
    return tria


def test_default_and_explicit_mapping(monkeypatch):
    tria = rectangle()
    dh = d.DoFHandler(tria)
    dh.distribute_dofs(d.FE_Q(2))
    mapping = d.MappingQ1()
    calls = []

    def default_mapping():
        calls.append(tria)
        return mapping

    monkeypatch.setattr(tria, "get_default_mapping", default_mapping)
    points = d.DoFTools.map_dofs_to_support_points(dh)
    explicit = d.Dimensions(2).DoFTools.map_dofs_to_support_points(dh, mapping=mapping)
    assert calls == [tria]
    assert points.shape == explicit.shape == (35, 2)
    assert points.dtype == np.float64
    assert not points.flags.writeable
    assert not np.shares_memory(points, explicit)
    np.testing.assert_array_equal(points, explicit)
    assert np.any(np.all(points == (2, -3), axis=1))  # Edge midpoint.
    assert np.any(np.all(points == (2, -2), axis=1))  # Cell interior.
    with pytest.raises(ValueError, match="read-only"):
        points[0, 0] = 0


def test_repeated_coordinates_and_detached_lifetime():
    tria = rectangle()
    dh = d.DoFHandler(tria)
    element = d.FESystem(d.FE_Q(2), 2)
    dh.distribute_dofs(element)
    owner_refs = [weakref.ref(owner) for owner in (tria, dh, element)]
    del tria, element
    gc.collect()
    points = d.DoFTools.map_dofs_to_support_points(dh)
    assert points.shape == (70, 2)
    unique, counts = np.unique(points, axis=0, return_counts=True)
    assert len(unique) == 35
    np.testing.assert_array_equal(counts, 2)

    expected = points.copy()
    dh.distribute_dofs(d.FE_Q(1))
    assert d.DoFTools.map_dofs_to_support_points(dh).shape == (12, 2)
    del dh
    gc.collect()
    assert all(ref() is None for ref in owner_refs)
    np.testing.assert_array_equal(points, expected)


def test_invalid_layouts_and_mappings():
    empty = d.Triangulation()
    locate = d.DoFTools.map_dofs_to_support_points
    with pytest.raises(ValueError, match="empty"):
        locate(d.DoFHandler(empty))
    with pytest.raises(TypeError, match="DoFHandler"):
        locate(empty)

    tria = rectangle()
    dh = d.DoFHandler(tria)
    with pytest.raises(ValueError, match="distribute"):
        locate(dh)
    dh.distribute_dofs(d.FE_Q(1))
    with pytest.raises(TypeError, match="Mapping"):
        locate(dh, mapping=object())
    with pytest.raises(ValueError, match=r"expects dimensions \(2, 3\)"):
        d.Dimensions(2, 3).DoFTools.map_dofs_to_support_points(dh)

    # A same-size mesh is not the native owner of this layout.
    foreign = rectangle()
    with pytest.raises(ValueError, match="different triangulation"):
        d._native._map_dofs_to_support_points(dh._handle, foreign._handle, d.MappingQ1())

    tria.refine_global(1)
    with pytest.raises(ValueError, match="mesh changed"):
        locate(dh)
    dh.distribute_dofs(d.FE_Q(1))
    assert locate(dh).shape == (35, 2)

    triangle = rectangle(simplices=True)
    triangle_dh = d.DoFHandler(triangle)
    triangle_dh.distribute_dofs(d.FE_SimplexP(2))
    np.testing.assert_array_equal(
        locate(triangle_dh), locate(triangle_dh, mapping=triangle.get_default_mapping())
    )
    with pytest.raises(ValueError, match="mapping does not match"):
        locate(triangle_dh, mapping=d.MappingQ1())


def test_support_points_follow_cuthill_mckee_permutation():
    renumbering = getattr(d, "DoFRenumbering", None)
    if renumbering is None:
        pytest.skip("DoFRenumbering is tracked in issue #82")
    tria = rectangle()
    dh = d.DoFHandler(tria)
    dh.distribute_dofs(d.FE_Q(2))
    before = d.DoFTools.map_dofs_to_support_points(dh)
    permutation = renumbering.Cuthill_McKee(dh)
    after = d.DoFTools.map_dofs_to_support_points(dh)
    np.testing.assert_allclose(after[permutation], before, rtol=0, atol=1e-13)
