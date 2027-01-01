"""Exercise the installed boundary-index API and snapshot provenance."""

import gc
import weakref

import numpy as np
import pytest


d = pytest.importorskip("dealii")
pytest.importorskip("dealii._native")


def layout(degree=1):
    tria = d.Triangulation()
    d.GridGenerator.hyper_cube(tria, colorize=True)
    tria.refine_global(1)
    dh = d.DoFHandler(tria)
    dh.distribute_dofs(d.FE_Q(degree))
    return dh


@pytest.mark.parametrize("degree", [1, 2])
def test_corner_is_unique_and_can_index_numpy(degree):
    dh = layout(degree)
    extract = d.DoFTools.extract_boundary_dofs
    indices = extract(dh)
    assert isinstance(indices, d.IndexSet)
    assert indices.size == dh.n_dofs()
    assert len(indices) == 8 * degree
    left = extract(dh, boundary_ids=[0])
    bottom = extract(dh, boundary_ids=[np.uint32(2)])
    union = extract(dh, boundary_ids=[2, 0, 0])
    assert len(set(left) & set(bottom)) == 1
    assert list(union) == sorted(set(left) | set(bottom))
    assert union[-1] == union.nth_index_in_set(-1)
    assert union[np.int64(0)] == next(iter(union))
    assert union[0] in union
    assert -1 not in union
    assert 10**40 not in union
    assert "0" not in union
    assert list(union[::-2]) == list(union)[::-2]
    values = np.arange(dh.n_dofs())
    np.testing.assert_array_equal(values[union[1:]], list(union)[1:])
    for position in (-len(union) - 1, len(union), 10**40):
        with pytest.raises(IndexError, match="position"):
            union[position]
    for selection in ([], iter(()), [42]):
        empty = extract(dh, boundary_ids=selection)
        assert not empty
        assert empty.size == indices.size
        assert np.asarray(empty).shape == (0,)
        with pytest.raises(IndexError):
            empty[0]
    assert list(extract(dh, boundary_ids=None)) == list(indices)


def test_native_integer_width_and_independent_arrays():
    dtype = np.asarray(d.IndexSet()).dtype
    assert dtype.kind == "u"
    high = np.iinfo(dtype).max - 1
    indices = d.IndexSet(high + 1, [high, 1, high])
    assert indices.size == high + 1
    assert list(indices) == [1, high]
    assert indices[-1] == high
    array = np.asarray(indices)
    assert array.dtype == dtype
    array[:] = 0
    assert not np.shares_memory(array, np.asarray(indices))
    assert list(indices) == [1, high]
    assert np.asarray(indices, dtype=np.float64).dtype == np.float64
    with pytest.raises(ValueError, match="independent copy"):
        indices.__array__(copy=False)
    with pytest.raises(ValueError, match="ambient index space"):
        d.IndexSet(3, [3])


def test_generation_checks_and_detached_lifetime():
    dh = layout(2)
    foreign = layout(2)
    extract = d.DoFTools.extract_boundary_dofs
    indices = extract(dh)
    original = list(indices)
    indices.validate_for(dh)
    with pytest.raises(ValueError, match="different DoF layout"):
        indices.validate_for(foreign)
    d.IndexSet(dh.n_dofs()).validate_for(dh)
    with pytest.raises(ValueError, match="ambient size"):
        d.IndexSet().validate_for(dh)

    permutation = d.DoFRenumbering.Cuthill_McKee(dh)
    assert np.asarray(indices).dtype == permutation.dtype
    with pytest.raises(ValueError, match="stale"):
        indices.validate_for(dh)
    assert list(indices) == original
    renumbered = extract(dh)
    assert list(renumbered) == sorted(permutation[i] for i in original)
    dh.triangulation.refine_global(1)
    with pytest.raises(ValueError, match="stale"):
        renumbered.validate_for(dh)
    with pytest.raises(ValueError, match="mesh changed"):
        extract(dh, boundary_ids=[])
    dh.distribute_dofs(d.FE_Q(2))
    assert extract(dh).size > indices.size

    owner = weakref.ref(dh)
    del dh
    gc.collect()
    assert owner() is None
    assert list(indices) == original
    active_iterator = iter(indices)
    del indices
    assert list(active_iterator) == original


@pytest.mark.parametrize("bad_id,error", [
    (-1, ValueError), (np.iinfo(np.uintc).max, ValueError), (10**40, ValueError),
    (True, TypeError), (0.25, TypeError), ("0", TypeError),
])
def test_invalid_boundary_ids(bad_id, error):
    with pytest.raises(error, match="boundary"):
        d.DoFTools.extract_boundary_dofs(layout(), boundary_ids=[bad_id])


def test_undistributed_and_wrong_type_rejected():
    dh = d.DoFHandler(layout().triangulation)
    with pytest.raises(ValueError, match="distribute"):
        d.DoFTools.extract_boundary_dofs(dh)
    with pytest.raises(TypeError, match="DoFHandler"):
        d.DoFTools.extract_boundary_dofs(dh.triangulation)


@pytest.mark.parametrize("dim,spacedim", [(1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3)])
def test_dimension_contexts(dim, spacedim):
    context = d.Dimensions(dim, spacedim)
    tria = context.Triangulation()
    if dim == 1 and spacedim > 1:
        context.GridGenerator.line_segment(tria, [0.] * spacedim, [1.] + [0.] * (spacedim - 1))
    elif dim == spacedim:
        context.GridGenerator.hyper_cube(tria)
    else:
        context.GridGenerator.hyper_sphere(tria)
    dh = context.DoFHandler(tria)
    dh.distribute_dofs(context.FE_Q(1))
    indices = context.DoFTools.extract_boundary_dofs(dh)
    assert context.IndexSet is d.IndexSet
    assert indices.size == dh.n_dofs()
    assert len(indices) == (0 if (dim, spacedim) == (2, 3) else 2**dim)
    indices.validate_for(dh)
