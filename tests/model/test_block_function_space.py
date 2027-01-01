"""Check the identity and independent generations of explicitly grouped fields."""

import gc
import weakref

import pytest
import ufl

import dealii as d


def mesh(api, endpoints=(0., 1.)):
    tria = api.Triangulation()
    api.GridGenerator.hyper_cube(tria, *endpoints)
    return tria


@pytest.mark.parametrize("dim", [2, 3])
def test_same_grid_blocks_retain_identity_and_numbering(dim):
    api = d.Dimensions(dim)
    tria = mesh(api)
    v = api.FunctionSpace(tria, "Q", 2)
    q = api.FunctionSpace(tria, "Q", 1)
    original = [v, q]
    group = api.BlockFunctionSpace(iter(original))
    original.reverse()
    assert len(group) == 2 and (group.dim, group.spacedim) == (dim, dim)
    assert group[0] is v and group[-1] is q
    assert group.spaces[0] is v and group.spaces[1] is q
    assert group[::-1][0] is q and list(group)[1] is q
    assert group.dof_handlers == (v.dof_handler, q.dof_handler)
    assert all(domain is tria.ufl_domain() for domain in group.domains)
    assert group.block_sizes == (3**dim, 2**dim)
    assert group.block_offsets == (0, 3**dim, 3**dim + 2**dim)
    assert group.n_dofs == 3**dim + 2**dim
    assert ufl.TrialFunction(group[0]).ufl_function_space() is v
    with pytest.raises((TypeError, ValueError), match="FunctionSpace|function space|UFL"):
        ufl.TrialFunction(group)
    with pytest.raises(ValueError, match="FunctionSpace"):
        api.Function(group)


def test_separate_domains_and_independent_invalidation():
    left, right = mesh(d), mesh(d, (2., 4.))
    v, q = (d.FunctionSpace(tria, "Q", 1) for tria in (left, right))
    group = d.BlockFunctionSpace([v, q])
    assert group.domains[0] is left.ufl_domain()
    assert group.domains[1] is right.ufl_domain()
    assert group.domains[0] is not group.domains[1]
    d.DoFRenumbering.Cuthill_McKee(v.dof_handler)
    assert group[1] is q and len(group[1:]) == 1
    with pytest.raises(ValueError, match="renumbering"):
        _ = group[0]
    with pytest.raises(ValueError, match="renumbering"):
        _ = group.block_offsets
    right.refine_global(1)
    with pytest.raises(ValueError, match="triangulation change"):
        _ = group[1]


def test_reject_invalid_groups_and_keep_original_owners_alive():
    api = d.Dimensions(2)
    tria = mesh(api)
    field = api.FunctionSpace(tria, "Q", 1)
    group = api.BlockFunctionSpace([field])
    owner = weakref.ref(field)
    del field, tria
    gc.collect()
    assert group[0] is owner()
    assert group.block_offsets == (0, 4)
    with pytest.raises(ValueError, match="at least one"):
        api.BlockFunctionSpace([])
    with pytest.raises(TypeError, match="FunctionSpace objects"):
        api.BlockFunctionSpace([object()])
    with pytest.raises(ValueError, match="independent DoF handlers"):
        api.BlockFunctionSpace([group[0], group[0]])
    with pytest.raises(ValueError, match="scalar"):
        api.BlockFunctionSpace([api.VectorFunctionSpace(group[0].triangulation, "Q", 1)])
    volume = d.Dimensions(3)
    with pytest.raises(ValueError, match="expects dimensions"):
        api.BlockFunctionSpace([volume.FunctionSpace(mesh(volume), "Q", 1)])
