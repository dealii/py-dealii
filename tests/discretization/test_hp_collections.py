"""Verify Python sequence semantics and native hp collection ownership."""

import gc

import pytest

import dealii as d

pytest.importorskip("dealii._native")


def test_finite_element_indices_and_hierarchy_are_ordered():
    hp = d.Dimensions(2).hp
    collection = hp.FECollection([d.FE_Q(degree) for degree in range(2, 8)])
    assert [element.degree for element in collection] == list(range(2, 8))
    assert [collection.next_in_hierarchy(i) for i in range(len(collection))] == [1, 2, 3, 4, 5, 5]
    assert [collection.previous_in_hierarchy(i) for i in range(len(collection))] == [0, 0, 1, 2, 3, 4]
    assert collection[-1].degree == 7

    collection = d.hp.FECollection([d.FE_Nothing(), d.FE_Q(2), d.FE_DGQ(0), d.FE_DGQ(2)])
    assert [type(element) for element in collection] == [d.FE_Nothing, d.FE_Q, d.FE_DGQ, d.FE_DGQ]
    assert collection[1].degree == collection[3].degree == 2
    assert collection.next_in_hierarchy(1) == collection.previous_in_hierarchy(3) == 2
    previous = collection[1]
    iterator = iter(collection)
    collection.push_back(d.FE_Q(2))
    gc.collect()
    assert [type(element) for element in iterator] == [d.FE_Nothing, d.FE_Q, d.FE_DGQ, d.FE_DGQ]
    assert len(collection) == 5 and isinstance(collection[-1], d.FE_Q)
    assert previous.degree == 2 and previous is not collection[-1]
    del collection
    assert previous.n_dofs_per_cell() == 9


def test_empty_bounds_and_invalid_components_are_transactional():
    collection = d.hp.FECollection()
    assert list(collection) == []
    with pytest.raises(IndexError):
        collection[0]
    with pytest.raises(IndexError):
        collection.next_in_hierarchy(0)
    collection.append(d.FE_Q(2))
    with pytest.raises(IndexError):
        collection[-2]
    with pytest.raises(IndexError):
        collection.previous_in_hierarchy(1)
    with pytest.raises((TypeError, ValueError)):
        collection.append(d.Dimensions(3).FE_Q(2))
    with pytest.raises(ValueError, match="same number of components"):
        collection.push_back(d.FESystem(d.FE_Q(2), 2))
    with pytest.raises((TypeError, ValueError)):
        d.hp.FECollection([d.FE_Q(2), None])
    assert len(collection) == 1


def test_mapping_entries_remain_available_after_append_and_deletion():
    collection = d.hp.MappingCollection()
    collection.append(d.MappingQ1())
    iterator = iter(collection)
    linear = collection[0]
    collection.push_back(d.MappingQ(3))
    with pytest.raises((TypeError, ValueError)):
        collection.append(d.Dimensions(3).MappingQ1())
    assert len(collection) == 2 and collection[-1].degree == 3
    assert isinstance(next(iterator), d.MappingQ1)
    with pytest.raises(StopIteration):
        next(iterator)
    del collection
    gc.collect()
    assert isinstance(linear, d.MappingQ1)


def test_quadrature_collections_preserve_prescriptions_and_validate_explicit_dimensions():
    rules = d.hp.QCollection(d.QGauss(order) for order in range(3, 9))
    snapshot = iter(rules)
    rules.append(d.QIterated(d.QGauss(2), 3))
    assert list(snapshot) == [d.QGauss(order) for order in range(3, 9)]
    assert rules[-1] == d.QIterated(d.QGauss(2), 3)
    rules = d.hp.QCollection()
    rules.push_back(d.Quadrature([[.5, .5]], [1.]))
    with pytest.raises(ValueError, match="share a cell or face dimension"):
        rules.append(d.Quadrature([[.5]], [1.]))
    with pytest.raises(TypeError, match="quadrature prescription"):
        rules.append(2)
    assert list(rules) == [d.Quadrature([[.5, .5]], [1.])]
    with pytest.raises(IndexError):
        rules[1]
