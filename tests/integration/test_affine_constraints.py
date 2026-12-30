"""Verify explicit and automatically prepared affine rows on the same layout."""

import gc

import numpy as np
import pytest
import ufl

import dealii as d

pytest.importorskip("dealii._native")


ATOL = 2e-14


def square(*, refine=False):
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(
        tria, [2, 2], (0., 0.), (1., 1.), colorize=True,
    )
    if refine:
        next(iter(tria.active_cells())).set_refine_flag()
        tria.execute_coarsening_and_refinement()
    return tria


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("bottom", [False, True])
def test_closed_rows_and_polynomial_reconstruction(degree, bottom):
    s = d.Dimensions(2)
    tria = square(refine=True)
    space = s.FunctionSpace(tria, "Q", degree)
    dh = space.dof_handler
    constraints = s.AffineConstraints()
    assert type(constraints) is d.AffineConstraints
    value = 3.5
    bcs = []
    if bottom:
        # Install boundary data first and let native close() eliminate its masters.
        assert s.VectorTools.interpolate_boundary_values(dh, 2, value, constraints) is None
        bcs = [d.DirichletBC(space, value, 2)]
    s.DoFTools.make_hanging_node_constraints(dh, constraints)
    constraints.close()
    constraints.close()

    automatic = s.prepare_constraints(space, bcs)
    system = d.SystemAssembler(space, bcs).finalize()
    assert isinstance(system.constraints, d.AffineConstraints)
    saved = []
    for i in range(dh.n_dofs()):
        row = constraints.entries(i)
        assert row == automatic.entries(i) == system.constraints.entries(i)
        assert constraints.inhomogeneity(i) == automatic.inhomogeneity(i)
        assert constraints.inhomogeneity(i) == system.constraints.inhomogeneity(i)
        saved.append(row)
        assert constraints.is_constrained(i) == (row is not None)
    for closed in (constraints, automatic, system.constraints):
        closed.close()
        with pytest.raises(ValueError, match="closed"):
            s.DoFTools.make_hanging_node_constraints(dh, closed)
        with pytest.raises(ValueError, match="closed"):
            s.VectorTools.interpolate_boundary_values(dh, 2, value, closed)

    points = s.DoFTools.map_dofs_to_support_points(dh)
    x, y = points.T
    coarse = next(cell for cell in dh.active_cells() if tuple(cell.center) == (0.75, 0.25))
    coarse_dofs = coarse.dof_indices
    all_dofs = np.arange(dh.n_dofs())

    def at(height, indices):
        (i,) = indices[(x[indices] == 0.5) & (y[indices] == height)]
        return i

    if degree == 1:
        masters = [at(height, coarse_dofs) for height in (0., 0.5)]
        hanging_rows = [(at(0.25, all_dofs), (0.5, 0.5))]
        polynomial = value + y * (x + 1.)
    else:
        # The coarse midpoint and the fine vertex share a physical coordinate.
        masters = [at(height, coarse_dofs) for height in (0., 0.25, 0.5)]
        hanging_rows = [
            (at(0.125, all_dofs), (3/8, 3/4, -1/8)),
            (at(0.375, all_dofs), (-1/8, 3/4, 3/8)),
        ]
        polynomial = value + y * (x**2 + 1.) + y**2

    for dependent, weights in hanging_rows:
        entries = constraints.entries(np.int64(dependent))
        assert isinstance(entries, tuple) and all(isinstance(pair, tuple) for pair in entries)
        with pytest.raises(TypeError):
            entries[0][1] = 0.
        assert constraints.entries(dependent) == saved[dependent]
        assert constraints.entries(dependent) is not entries
        actual = dict(entries)
        prescribed = int(bottom)
        assert set(actual) == set(masters[prescribed:])
        for master, weight in zip(masters[prescribed:], weights[prescribed:], strict=True):
            assert actual[master] == pytest.approx(weight, abs=ATOL, rel=0.)
        offset = value * weights[0] if bottom else 0.
        assert constraints.inhomogeneity(dependent) == pytest.approx(offset, abs=ATOL, rel=0.)
    assert constraints.entries(masters[0]) == (() if bottom else None)

    initial = np.where([row is None for row in saved], polynomial, -900.)
    np.testing.assert_allclose(constraints.distribute(initial), polynomial, atol=ATOL, rtol=0.)
    assert -900. in initial
    u = d.Function(space).assign(initial)
    revision, old = u.snapshot()
    assert system.constraints.distribute(u) is None
    assert u.snapshot()[0] == revision + 1
    np.testing.assert_allclose(u.snapshot()[1], polynomial, atol=ATOL, rtol=0.)
    np.testing.assert_array_equal(initial, old)
    homogeneous = constraints.homogeneous()
    assert [homogeneous.entries(i) for i in range(dh.n_dofs())] == saved
    assert all(homogeneous.inhomogeneity(i) == 0. for i in range(dh.n_dofs()))


def test_mapped_interpolation_and_transactional_boundary_conflicts(monkeypatch):
    tria = square()
    space = d.FunctionSpace(tria, "Q", 2)
    dh = space.dof_handler
    mapping = d.MappingQ1()
    x, y = ufl.SpatialCoordinate(tria)
    interpolate = d.VectorTools.interpolate_boundary_values
    constraints = d.AffineConstraints()

    def unexpected_default(_):
        pytest.fail("the mapping override must be used")

    with monkeypatch.context() as patch:
        patch.setattr(d.Triangulation, "get_default_mapping", unexpected_default)
        expected = interpolate(dh, 3, 4 + x, mapping=mapping)
        interpolate(dh, 3, 4 + x, constraints, mapping=mapping)
    with pytest.raises(TypeError):
        expected[next(iter(expected))] = 0.
    # One corner conflicts. No new prescriptions from this side should survive.
    side = interpolate(dh, 0, 7.)
    assert min(side.keys() - expected.keys()) < min(side.keys() & expected.keys())
    with pytest.raises(ValueError, match="conflicting Dirichlet"):
        interpolate(dh, 0, 7., constraints)
    with pytest.raises(ValueError, match="finite"):
        interpolate(dh, 1, 1 / y, constraints)
    # Agree at the shared corner and retain independent values on the rest of the side.
    points = d.DoFTools.map_dofs_to_support_points(dh)
    source = d.Function(space).assign(3. + points[:, 1])
    interpolate(dh, 0, source, constraints)
    source.assign(np.full(dh.n_dofs(), -1.))
    constraints.close()
    actual = {i: constraints.inhomogeneity(i) for i in range(dh.n_dofs())
              if constraints.is_constrained(i)}
    assert actual == dict(expected) | dict(interpolate(dh, 0, 3 + y))


def test_layout_ownership_zero_rows_and_operation_order():
    tria = square()
    space, other = (d.FunctionSpace(tria, "Q", 1) for _ in range(2))
    dh = space.dof_handler
    constraints = d.AffineConstraints()
    for use in (constraints.close, lambda: constraints.entries(0), constraints.homogeneous):
        with pytest.raises(ValueError, match="populate"):
            use()
    with pytest.raises(ValueError, match="unknown Dirichlet"):
        d.VectorTools.interpolate_boundary_values(other.dof_handler, 99, 1., constraints)
    with pytest.raises(ValueError, match="distribute the degrees of freedom"):
        d.DoFTools.make_hanging_node_constraints(d.DoFHandler(tria), constraints)
    d.DoFTools.make_hanging_node_constraints(dh, constraints)
    d.DoFTools.make_hanging_node_constraints(dh, constraints)
    u = d.Function(space).assign(np.arange(space.n_dofs))
    system = d.SystemAssembler(space).finalize()
    unbound = d.AssembledSystem(system.matrix, system.rhs, d.AffineConstraints())
    with pytest.raises(ValueError, match="populate"):
        d.solve(unbound, u)
    with pytest.raises(ValueError, match="close"):
        constraints.distribute(u)
    with pytest.raises(ValueError, match="close"):
        constraints.entries(0)
    assert u.snapshot()[0] == 1
    with pytest.raises(ValueError, match="another DoF handler"):
        d.VectorTools.interpolate_boundary_values(other.dof_handler, 0, 1., constraints)
    constraints.close()
    assert all(constraints.entries(i) is None for i in range(space.n_dofs))
    unrelated = d.Function(other).assign(np.full(other.n_dofs, 7.))
    with pytest.raises(ValueError, match="another DoF handler"):
        constraints.distribute(unrelated)
    assert unrelated.snapshot()[0] == 1
    np.testing.assert_array_equal(unrelated.snapshot()[1], 7.)
    with pytest.raises(RuntimeError, match="already being edited"), u.edit() as draft:
        draft.fill(-50.)
        constraints.distribute(u)
    assert u.snapshot()[0] == 1
    np.testing.assert_array_equal(u.snapshot()[1], np.arange(space.n_dofs))
    with pytest.raises(ValueError, match="length"):
        constraints.distribute([1.])
    for method in (constraints.entries, constraints.is_constrained, constraints.inhomogeneity):
        for index in (-1, space.n_dofs, 2**100):
            with pytest.raises(IndexError, match="out of range"):
                method(index)
        with pytest.raises(TypeError, match="integer"):
            method(1.5)

    n = dh.n_dofs()
    del dh, space, tria, u, other, unrelated, system, unbound
    gc.collect()
    assert constraints.distribute(range(n)) == list(range(n))


@pytest.mark.parametrize("change", ["mesh", "redistribute", "renumber"])
def test_stale_open_and_closed_layouts(change):
    tria = square(refine=True)
    space = d.FunctionSpace(tria, "Q", 2)
    dh = space.dof_handler
    open_rows, closed_rows = d.AffineConstraints(), d.AffineConstraints()
    for constraints in (open_rows, closed_rows):
        d.DoFTools.make_hanging_node_constraints(dh, constraints)
    closed_rows.close()
    retained = next(row for i in range(dh.n_dofs()) if (row := closed_rows.entries(i)))
    weights = dict(retained)
    if change == "mesh":
        tria.refine_global(1)
        with pytest.raises(ValueError, match="mesh changed"):
            closed_rows.entries(0)
    if change == "renumber":
        d.DoFRenumbering.Cuthill_McKee(dh)
    else:
        dh.distribute_dofs(space.finite_element)
    rebuilt = d.FunctionSpace(tria, space.finite_element, dh)
    u = d.Function(rebuilt)
    for use in (
        open_rows.close, closed_rows.close, lambda: closed_rows.entries(0),
        lambda: closed_rows.distribute(u),
        lambda: d.VectorTools.interpolate_boundary_values(dh, 0, 1., open_rows),
    ):
        with pytest.raises(ValueError, match="stale DoF layout"):
            use()
    assert dict(retained) == weights
    assert u.snapshot()[0] == 0
