"""Check caller-owned affine rows on the installed runtime."""

import numpy as np
import pytest

import dealii as d

pytest.importorskip("dealii._native")


def make_space(*, adaptive=False):
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [4, 4], (0., 0.), (1., 1.))
    if adaptive:
        next(iter(tria.active_cells())).set_refine_flag()
        tria.execute_coarsening_and_refinement()
    return d.FunctionSpace(tria, "Q", 1)


def make_pattern(dh):
    pattern = d.DynamicSparsityPattern(dh.n_dofs(), dh.n_dofs())
    d.DoFTools.make_sparsity_pattern(dh, pattern)
    return pattern


def dense(matrix):
    rows, cols = matrix.shape
    return np.array([[matrix.el(i, j) for j in range(cols)] for i in range(rows)])


def test_boundary_sum_and_joint_condensation():
    space = make_space()
    dh = space.dof_handler
    size = dh.n_dofs()
    boundary = sorted(d.VectorTools.interpolate_boundary_values(dh, 0, 0.).keys())
    pivot, *masters = boundary
    constraints = d.AffineConstraints(dh=dh)
    constraints.add_constraint(np.int64(pivot), masters, weights=-1., inhomogeneity=2.)
    constraints.close()
    assert len(masters) == 15
    assert constraints.entries(pivot) == tuple((i, -1.) for i in masters)

    pattern = make_pattern(dh)
    raw_structure = d.SparsityPattern()
    raw_structure.copy_from(pattern)
    constraints.condense(pattern)
    assert any(pattern.exists(i, j) and not raw_structure.exists(i, j)
               for i in masters for j in masters)
    structure = d.SparsityPattern()
    structure.copy_from(pattern)
    matrix = d.SparseMatrix(structure)
    rhs = np.linspace(0.5, 2., size)
    rng = np.random.default_rng(378)
    for cell in dh.active_cells():
        ids = cell.dof_indices
        block = rng.normal(size=(len(ids), len(ids)))
        matrix.add(ids, ids, block)

    original = dense(matrix)
    free = np.delete(np.arange(size), pivot)
    extension = np.eye(size)
    extension[pivot, masters] = -1.
    extension = extension[:, free]
    lifting = np.zeros(size)
    lifting[pivot] = 2.
    expected_rhs = extension.T @ (rhs - original @ lifting)
    constraints.condense(matrix, rhs)
    np.testing.assert_allclose(dense(matrix)[np.ix_(free, free)],
                               extension.T @ original @ extension, atol=3e-13, rtol=0.)
    np.testing.assert_allclose(rhs[free], expected_rhs, atol=3e-13, rtol=0.)

    algebraic = np.linspace(-1., 1., size)
    physical = extension @ algebraic[free] + lifting
    np.testing.assert_allclose(constraints.distribute(algebraic), physical,
                               atol=2e-14, rtol=0.)
    assert np.sum(physical[boundary]) == pytest.approx(2., abs=2e-14)
    homogeneous = constraints.homogeneous()
    assert homogeneous.entries(pivot) == constraints.entries(pivot)
    assert homogeneous.inhomogeneity(pivot) == 0.
    np.testing.assert_allclose(homogeneous.distribute(algebraic), physical - lifting,
                               atol=2e-14, rtol=0.)

    foreign = make_space()
    with pytest.raises(ValueError, match="same DoF handler"):
        constraints.condense(make_pattern(foreign.dof_handler))
    with pytest.raises(ValueError, match="another DoF handler"):
        constraints.distribute(d.Function(foreign))


@pytest.mark.parametrize("hanging_first", [False, True])
def test_mixed_constraints_and_conflict_atomicity(hanging_first):
    dh = make_space(adaptive=True).dof_handler
    baseline = d.AffineConstraints()
    d.DoFTools.make_hanging_node_constraints(dh, baseline)
    baseline.close()
    fixed = set(d.VectorTools.interpolate_boundary_values(dh, 0, 1.5).keys())
    hanging = {i for i in range(dh.n_dofs()) if baseline.is_constrained(i)}
    fixed_master = min(fixed - hanging)
    hanging_master = min(hanging)
    reserved = fixed | hanging | {i for i, _ in baseline.entries(hanging_master)}
    pivot = next(i for i in range(dh.n_dofs()) if i not in reserved)

    constraints = d.AffineConstraints(dh)
    if hanging_first:
        d.DoFTools.make_hanging_node_constraints(dh, constraints)
        d.VectorTools.interpolate_boundary_values(dh, 0, 1.5, constraints)
    constraints.add_constraint(pivot, [fixed_master, hanging_master], [2., 3.],
                               inhomogeneity=0.25)
    if not hanging_first:
        d.DoFTools.make_hanging_node_constraints(dh, constraints)
        d.VectorTools.interpolate_boundary_values(dh, 0, 1.5, constraints)
    for i in [hanging_master, fixed_master, pivot]:
        with pytest.raises(ValueError, match="already exists"):
            constraints.add_constraint(i, [], inhomogeneity=5.)
    constraints.close()

    values = constraints.distribute(np.linspace(0., 1., dh.n_dofs()))
    assert values[fixed_master] == 1.5
    assert values[pivot] == pytest.approx(0.25 + 2. * values[fixed_master] +
                                         3. * values[hanging_master])
    expected = 0.25 + 2. * 1.5
    expected += sum(3. * weight * 1.5 for i, weight in baseline.entries(hanging_master)
                    if i in fixed)
    assert constraints.inhomogeneity(pivot) == pytest.approx(expected)
    assert all(not constraints.is_constrained(i) for i, _ in constraints.entries(pivot))

    for index, populate in (
        (fixed_master, lambda c: d.VectorTools.interpolate_boundary_values(dh, 0, 1.5, c)),
        (hanging_master, lambda c: d.DoFTools.make_hanging_node_constraints(dh, c)),
    ):
        conflict = d.AffineConstraints(dh)
        conflict.add_constraint(index, [], inhomogeneity=5.)
        with pytest.raises(ValueError, match="conflicts"):
            populate(conflict)
        conflict.close()
        assert conflict.inhomogeneity(index) == 5.
        assert sum(conflict.is_constrained(i) for i in range(dh.n_dofs())) == 1


def test_cycles_across_hanging_and_custom_rows_are_rejected():
    dh = make_space(adaptive=True).dof_handler
    baseline = d.AffineConstraints(dh)
    d.DoFTools.make_hanging_node_constraints(dh, baseline)
    baseline.close()
    slave, entries = next((i, row) for i in range(dh.n_dofs()) if (row := baseline.entries(i)))
    master = entries[0][0]

    hanging_first = d.AffineConstraints(dh)
    d.DoFTools.make_hanging_node_constraints(dh, hanging_first)
    with pytest.raises(ValueError, match="cycle"):
        hanging_first.add_constraint(master, [(slave, 1.)])
    hanging_first.close()
    assert hanging_first.entries(master) is None
    assert hanging_first.entries(slave) == entries

    custom_first = d.AffineConstraints(dh)
    custom_first.add_constraint(master, [(slave, 1.)])
    with pytest.raises(ValueError, match="cycle"):
        d.DoFTools.make_hanging_node_constraints(dh, custom_first)
    custom_first.close()
    assert custom_first.entries(master) == ((slave, 1.),)
    assert custom_first.entries(slave) is None


def test_rejected_rows_leave_object_open_and_unchanged():
    dh = make_space().dof_handler
    rows = d.AffineConstraints(dh)
    rows.add_constraint(0, [(1, 0.5)])
    rows.add_constraint(1, np.array([2], dtype=np.uint64), np.array([0.75]))
    for error, match, args in (
        (ValueError, "cycle", (2, [(0, 1.)])),
        (ValueError, "duplicate", (2, [(3, 0.), (3, 1.)])),
        (ValueError, "itself", (2, [(2, 0.)])),
        (IndexError, "range", (2, [(3, 1.), (-1, 1.)])),
        (IndexError, "range", (dh.n_dofs(), [])),
        (IndexError, "range", (2, [(np.iinfo(np.uint64).max, 1.)])),
        (TypeError, "integer", (2, [(True, 1.)])),
        (TypeError, "integer", (2, [(3.5, 1.)])),
        (TypeError, "real", (2, [(3, np.complex64(1))])),
        (TypeError, "real", (2, [(3, "1")])),
        (ValueError, "finite", (2, [(3, np.nan)])),
        (ValueError, "finite", (2, [3], np.inf)),
        (ValueError, "finite", (2, [], None, np.inf)),
        (ValueError, "length", (2, [3, 4], [1.])),
        (ValueError, "pair", (2, [(3, 1., 4)])),
    ):
        with pytest.raises(error, match=match):
            rows.add_constraint(*args)
    rows.add_constraint(2, [3], np.float64(2.), inhomogeneity=1.)
    rows.close()
    assert rows.entries(0) == ((3, 0.75),)
    assert rows.inhomogeneity(0) == 0.375
    assert sum(rows.is_constrained(i) for i in range(dh.n_dofs())) == 3
    with pytest.raises(ValueError, match="closed"):
        rows.add_constraint(3, [])


@pytest.mark.parametrize("change", ["refine", "redistribute", "renumber"])
def test_empty_explicit_layout_is_still_validated(change):
    space = make_space()
    dh = space.dof_handler
    opened = d.AffineConstraints(dh)
    closed = d.AffineConstraints(dh)
    closed.close()
    assert not closed.is_constrained(0)
    assert closed.distribute([1.] * dh.n_dofs()) == [1.] * dh.n_dofs()
    if change == "refine":
        space.triangulation.refine_global(1)
    elif change == "redistribute":
        dh.distribute_dofs(dh.finite_element)
    else:
        d.DoFRenumbering.Cuthill_McKee(dh)
    for use in (opened.close, closed.close, lambda: opened.add_constraint(0, []),
                lambda: closed.entries(0)):
        with pytest.raises(ValueError, match="stale|mesh changed"):
            use()


def test_explicit_constructor_keeps_owner_without_adding_hanging_rows():
    dh = make_space(adaptive=True).dof_handler
    bound = d.AffineConstraints(dh)
    size = dh.n_dofs()
    del dh
    bound.close()
    assert all(bound.entries(i) is None for i in range(size))
    with pytest.raises(ValueError, match="populate"):
        d.AffineConstraints().add_constraint(0, [])
    with pytest.raises(TypeError, match="DoFHandler"):
        d.AffineConstraints("invalid")
