import gc
import weakref

import numpy as np
import pytest

import dealii as d


def distributed(element):
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [1, 1], (0., 0.), (1., 1.))
    handler = d.DoFHandler(mesh)
    handler.distribute_dofs(element)
    return mesh, handler


def components(element):
    return [element.system_to_component_index(i) for i in range(element.n_dofs_per_cell())]


def test_power_preserves_homogeneous_layout_and_values():
    q = d.FE_Q(2)
    ref = weakref.ref(q)
    via_constructor = d.FESystem(base_element=q, multiplicity=np.int64(2))
    via_power = q ** 2
    del q
    gc.collect()
    assert ref() is None

    shapes, dofs = [], []
    for element in (via_constructor, via_power):
        assert element.base_elements == ((2, 2),)
        assert not element.is_mixed
        assert (element.degree, element.n_components, element.n_dofs_per_cell()) == (2, 2, 18)
        mesh, handler = distributed(element)
        space = d.FunctionSpace(mesh, element, handler)
        assert space.ufl_element().reference_value_shape == (2,)
        cell = next(iter(space.active_cells()))
        dofs.append(cell.dof_indices)
        values = d.FEValues(space, d.QGauss(2))
        values.reinit(cell)
        shapes.append([[values.shape_value(i, 0, c) for c in range(2)] for i in range(18)])
    assert components(via_power) == components(via_constructor)
    np.testing.assert_array_equal(*dofs)
    np.testing.assert_array_equal(*shapes)


@pytest.mark.parametrize("pairs,width", [((2, 2, 1, 1), 22), ((2, 1, 1, 1), 13)])
def test_mixed_system_keeps_degree_and_component_order(pairs, width):
    p, pm, q, qm = pairs
    element = d.FESystem(d.FE_Q(p), pm, d.FE_Q(q), qm)
    assert element.base_elements == ((p, pm), (q, qm))
    assert element.is_mixed and element.degree == 2
    mesh, handler = distributed(element)
    assert handler.finite_element is element
    assert handler.n_dofs() == element.n_dofs_per_cell() == width
    local_components = components(element)
    assert [
        sorted(i for c, i in local_components if c == component)
        for component in range(element.n_components)
    ] == [list(range(9))] * pm + [list(range(4))] * qm

    mixed = d.FunctionSpace(mesh, element, handler)
    assert mixed.dof_handler is handler
    assert (mixed.sub(0).n_dofs, mixed.sub(1).n_dofs) == (9 * pm, 4 * qm)
    for evaluator in (d.FEValues, d.FEFaceValues, d.FESubfaceValues):
        with pytest.raises(ValueError, match="mixed FESystem"):
            evaluator(d.MappingQ1(), element, d.QGauss(2))


@pytest.mark.parametrize("pair", [(1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3)])
def test_dimension_contexts(pair):
    scope = d.Dimensions(*pair)
    q = scope.FE_Q(1)
    powered = q ** 2
    mixed = scope.FESystem(q, 1, scope.FE_Q(2), 1, scope.FE_Q(1), 1)
    assert (powered.dim, powered.spacedim) == (mixed.dim, mixed.spacedim) == pair
    assert mixed.base_elements == ((1, 1), (2, 1), (1, 1))
    assert mixed.n_dofs_per_cell() == 2 * 2 ** pair[0] + 3 ** pair[0]
    conflicting = d.Dimensions(3 if pair == (2, 2) else 2).FE_Q(1)
    with pytest.raises(ValueError, match="dimensions"):
        scope.FESystem(conflicting, 1)
    with pytest.raises(ValueError, match="dimensions"):
        scope.FESystem(q, 1, conflicting, 1)


@pytest.mark.parametrize("bad,error", [(False, TypeError), (True, TypeError), (1.0, TypeError),
                                       (0, ValueError), (-1, ValueError), (2**32, ValueError)])
def test_multiplicity_validation(bad, error):
    q = d.FE_Q(1)
    with pytest.raises(error, match="multiplicity"):
        d.FESystem(q, bad)
    with pytest.raises(error, match="multiplicity"):
        d.FESystem(q, 1, q, bad)
    with pytest.raises(error, match="multiplicity"):
        q ** bad


def test_rejects_missing_pairs_and_unsupported_bases():
    q = d.FE_Q(1)
    with pytest.raises(TypeError, match="pairs"):
        d.FESystem(q, 1, q)
    with pytest.raises(TypeError, match="native FE_Q"):
        d.FESystem(d.FE_SimplexP(1), 2)
    with pytest.raises(ValueError, match="representable local DoF count"):
        d.FESystem(q, 2**30)
    with pytest.raises(IndexError):
        (q ** 2).system_to_component_index(8)
