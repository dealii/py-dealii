"""Check caller-owned global equations through native affine constraint closure."""

import numpy as np
import pytest

import dealii as d

pytest.importorskip("dealii._native")


def layout(*, counts=(1, 1), adaptive=False):
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, counts, (0., 0.), (1., 1.))
    if adaptive:
        next(iter(tria.active_cells())).set_refine_flag()
        tria.execute_coarsening_and_refinement()
    return d.FunctionSpace(tria, "Q", 1).dof_handler


def queue(constraints, weights, target, *, sparse=False, pivot=None):
    if sparse:
        indices, = np.nonzero(weights)
        constraints.add_constraint(indices=indices, weights=weights[indices],
                                   value=target, pivot=pivot)
    else:
        constraints.add_constraint(weights, value=target, pivot=pivot)


def verify_elimination(dh, constraints, equations, targets):
    size = equations.shape[1]
    pivots = [i for i in range(size) if constraints.is_constrained(i)]
    free = [i for i in range(size) if i not in pivots]
    pivot_block = equations[:, pivots]
    extension = np.eye(size)[:, free]
    extension[pivots] = np.linalg.solve(pivot_block, -equations[:, free])
    lift = np.zeros(size)
    lift[pivots] = np.linalg.solve(pivot_block, targets)
    seed = np.linspace(-1., 1., size)
    solution = constraints.distribute(seed)
    np.testing.assert_allclose(solution, extension @ seed[free] + lift, rtol=0, atol=4e-14)
    np.testing.assert_allclose(equations @ solution, targets, rtol=0, atol=4e-14)

    # The single-cell test layout already has the full sparsity pattern needed
    # for the independently constructed full and reduced matrices.
    dynamic = d.DynamicSparsityPattern(size, size)
    d.DoFTools.make_sparsity_pattern(dh, dynamic)
    structure = d.SparsityPattern()
    structure.copy_from(dynamic)
    matrix = d.SparseMatrix(structure)
    base = np.arange(1., size + 1.)
    full = np.diag(base) + np.outer(base, base)
    numeric_rhs = np.sqrt(base)
    rhs = numeric_rhs.copy()
    matrix.add(np.arange(size), np.arange(size), full)
    constraints.condense(matrix, rhs)
    reduced = np.array([[matrix.el(i, j) for j in free] for i in free])
    expected_matrix = extension.T @ full @ extension
    expected_rhs = extension.T @ (numeric_rhs - full @ lift)
    np.testing.assert_allclose(reduced, expected_matrix, rtol=0, atol=3e-13)
    np.testing.assert_allclose(rhs[free], expected_rhs, rtol=0, atol=3e-13)

    space = d.FunctionSpace(dh.triangulation, dh.finite_element, dh)
    field = d.Function(space)
    assert d.solve(d.AssembledSystem(matrix, rhs, constraints), field).converged
    exact = extension @ np.linalg.solve(expected_matrix, expected_rhs) + lift
    np.testing.assert_allclose(field.snapshot()[1], exact, rtol=0, atol=3e-13)
    return pivots


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("requested", [(None, None), (None, 0), (1, 2)])
def test_equations_and_condensation_match_independent_reduction(sparse, requested):
    dh = layout()
    equations = np.array([[4., 1., 0., -1.], [4., 0., 2., -1.]])
    targets = np.array([0., 2.])
    constraints = d.AffineConstraints(dh)
    for weights, target, pivot in zip(equations, targets, requested, strict=True):
        queue(constraints, weights, target, sparse=sparse, pivot=pivot)
    constraints.close()
    pivots = verify_elimination(dh, constraints, equations, targets)
    assert pivots == ([1, 2] if requested == (1, 2) else [0, 2])


def test_requested_pivots_allow_row_swap_and_auto_ties_break_by_index():
    dh = layout()
    equations = np.array([[0., 2., 0., 1.], [3., 0., 1., 0.]])
    targets = np.array([2., 3.])
    constraints = d.AffineConstraints(dh)
    for i, (weights, target) in enumerate(zip(equations, targets, strict=True)):
        queue(constraints, weights, target, pivot=i)
    constraints.close()
    assert verify_elimination(dh, constraints, equations, targets) == [0, 1]

    tied = d.AffineConstraints(dh)
    tied.add_constraint(indices=[3, 1], weights=[-4., 4.], value=0.)
    tied.close()
    assert tied.entries(1) == ((3, 1.),)
    assert tied.entries(3) is None


@pytest.mark.parametrize("equation_first", [False, True])
def test_existing_hanging_dirichlet_and_explicit_rows_enter_the_equation(equation_first):
    dh = layout(counts=(4, 4), adaptive=True)
    hanging = d.AffineConstraints(dh)
    d.DoFTools.make_hanging_node_constraints(dh, hanging)
    hanging.close()
    dependent, entries = next((i, row) for i in range(dh.n_dofs()) if (row := hanging.entries(i)))
    boundary = d.VectorTools.interpolate_boundary_values(dh, 0, 1.5)
    fixed = next(i for i in boundary if not hanging.is_constrained(i))
    masters = {i for i, _ in entries}
    pivot, custom, free = [
        i for i in range(dh.n_dofs())
        if i not in boundary and i not in masters and not hanging.is_constrained(i)
    ][:3]

    constraints = d.AffineConstraints(dh)

    def ordinary():
        d.DoFTools.make_hanging_node_constraints(dh, constraints)
        d.VectorTools.interpolate_boundary_values(dh, 0, 1.5, constraints)
        constraints.add_constraint(custom, [(free, -2.)], inhomogeneity=3.)

    if not equation_first:
        ordinary()
    constraints.add_constraint(indices=[pivot, dependent, fixed, custom],
                               weights=[2., -1., 3., 0.5], value=-1., pivot=pivot)
    if equation_first:
        ordinary()
    constraints.close()
    values = constraints.distribute(np.linspace(-1., 1., dh.n_dofs()))
    assert values[fixed] == 1.5
    assert values[custom] == pytest.approx(3. - 2. * values[free])
    assert values[dependent] == pytest.approx(sum(w * values[i] for i, w in entries))
    assert 2. * values[pivot] - values[dependent] + 3. * values[fixed] + 0.5 * values[custom]         == pytest.approx(-1., abs=5e-14)


def test_pending_arrays_are_owned_and_sparse_inputs_need_only_local_entries():
    dh = layout(counts=(48, 48))
    dense = np.zeros(2 * dh.n_dofs())[::2]
    dense[:2] = [1., -2.]
    indices = np.array([40, 1000], dtype=np.uint64)
    weights = np.array([3., 1.])
    constraints = d.AffineConstraints(dh)
    constraints.add_constraint(dense, value=4.)
    constraints.add_constraint(indices=indices, weights=weights, value=-5.)
    dense.fill(np.nan)
    weights[:] = 0.
    indices[:] = 0
    constraints.close()
    actual = constraints.distribute(np.full(dh.n_dofs(), 2.))
    assert actual[0] - 2. * actual[1] == pytest.approx(4.)
    assert 3. * actual[40] + actual[1000] == pytest.approx(-5.)


def test_invalid_equation_arguments_do_not_change_open_constraints():
    dh = layout()
    c = d.AffineConstraints(dh)
    invalid = (
        (ValueError, "layout size", (np.ones(3),), {"value": 0.}),
        (ValueError, "one-dimensional", (np.ones((4, 1)),), {"value": 0.}),
        (TypeError, "NumPy vector", ([1., 2., 3., 4.],), {"value": 0.}),
        (ValueError, "equal lengths", (), {"indices": [1], "weights": [2., 3.], "value": 0.}),
        (ValueError, "one-dimensional", (),
         {"indices": np.empty((0, 2), dtype=int), "weights": [], "value": 0.}),
        (ValueError, "duplicate", (), {"indices": [1, 1], "weights": [2., 0.], "value": 0.}),
        (IndexError, "range", (), {"indices": [2**64], "weights": [2.], "value": 0.}),
        (TypeError, "integer", (), {"indices": [np.bool_(True)], "weights": [2.], "value": 0.}),
        (TypeError, "integer", (), {"indices": [1.5], "weights": [2.], "value": 0.}),
        (TypeError, "real", (), {"indices": [1], "weights": [1. + 2.j], "value": 0.}),
        (ValueError, "finite", (np.array([np.nan, 0., 0., 0.]),), {"value": 0.}),
        (ValueError, "finite", (np.ones(4),), {"value": np.inf}),
        (IndexError, "range", (np.ones(4),), {"value": 0., "pivot": -1}),
        (TypeError, "integer", (np.ones(4),), {"value": 0., "pivot": True}),
        (TypeError, "incompatible", (np.ones(4),), {"value": 0., "indices": [1]}),
        (TypeError, "incompatible", (0, [(1, 2.)]), {"value": 0., "pivot": 1}),
    )
    for error, match, args, kwargs in invalid:
        with pytest.raises(error, match=match):
            c.add_constraint(*args, **kwargs)
    c.add_constraint(indices=[1], weights=[2.5], value=1.)
    c.close()
    assert c.inhomogeneity(1) == 0.4
    assert sum(c.is_constrained(i) for i in range(dh.n_dofs())) == 1
    with pytest.raises(ValueError, match="closed"):
        c.add_constraint(np.ones(4), value=0.)


@pytest.mark.parametrize("targets, message", [((2., 4.), "redundant"), ((2., 3.), "inconsistent")])
def test_failed_close_does_not_commit_a_partial_elimination(targets, message):
    c = d.AffineConstraints(layout())
    weights = np.array([1., 0., 0., 0.])
    c.add_constraint(weights, value=targets[0])
    c.add_constraint(2 * weights, value=targets[1])
    for _ in range(2):
        with pytest.raises(ValueError, match=message):
            c.close()
    with pytest.raises(ValueError, match="close"):
        c.entries(0)
    # This DoF was selected for the first elimination. A partially committed
    # closure would report a duplicate instead of allowing an explicit row.
    c.add_constraint(0, [], inhomogeneity=2.)
    with pytest.raises(ValueError, match=message):
        c.close()


def test_zero_rows_unsafe_duplicate_and_dependent_pivots():
    dh = layout()
    for target, message in ((0., "redundant"), (1., "inconsistent")):
        c = d.AffineConstraints(dh)
        c.add_constraint(np.zeros(4), value=target)
        with pytest.raises(ValueError, match=message):
            c.close()

    c = d.AffineConstraints(dh)
    c.add_constraint(np.array([1e-18, 1., 0., 0.]), value=2., pivot=0)
    with pytest.raises(ValueError, match="unsafe"):
        c.close()

    c = d.AffineConstraints(dh)
    c.add_constraint(np.array([1., 1., 0., 0.]), value=2., pivot=0)
    c.add_constraint(np.array([1., 0., 1., 0.]), value=1., pivot=0)
    with pytest.raises(ValueError, match="more than once"):
        c.close()

    c = d.AffineConstraints(dh)
    c.add_constraint(np.array([1., 1., 0., 0.]), value=2., pivot=0)
    c.add_constraint(0, [(2, 1.)])
    with pytest.raises(ValueError, match="independent DoF"):
        c.close()

    c = d.AffineConstraints(dh)
    c.add_constraint(np.array([0., 1e-100, 0., 0.]), value=2e-100, pivot=1)
    c.close()
    assert c.inhomogeneity(1) == pytest.approx(2.)


def test_stale_pending_equation_rejected_after_redistribution():
    dh = layout()
    c = d.AffineConstraints(dh)
    c.add_constraint(np.ones(4), value=1.)
    dh.distribute_dofs(dh.finite_element)
    with pytest.raises(ValueError, match="stale"):
        c.close()


def test_legacy_affine_overloads_preserved_with_pending_equations():
    c = d.AffineConstraints(layout())
    c.add_constraint(0, [(3, 2.)], inhomogeneity=0.25)
    c.add_constraint(1, np.array([3]), np.array([-1.]), inhomogeneity=1.)
    c.add_constraint(2, [3], weights=3., inhomogeneity=-1.)
    c.add_constraint(indices=[3], weights=[2.], value=4.)
    c.close()
    np.testing.assert_array_equal(c.distribute(np.zeros(4)), [4.25, -1., 5., 2.])


@pytest.mark.parametrize("closed_receiver", [False, True])
@pytest.mark.parametrize("closed_donor", [False, True])
def test_merge_keeps_equations_on_both_sides(closed_receiver, closed_donor):
    dh = layout()
    receiver = d.AffineConstraints(dh)
    donor = d.AffineConstraints(dh)
    receiver.add_constraint(indices=[0, 1], weights=[3., 1.], value=2.)
    donor.add_constraint(indices=[0, 2], weights=[3., -2.], value=4.,
                         pivot=2 if closed_donor else None)
    if closed_donor:
        donor.close()
    if closed_receiver:
        receiver.close()
    receiver.merge(donor)
    if not closed_donor:
        with pytest.raises(ValueError, match="close"):
            donor.entries(0)
        donor.add_constraint(3, [], inhomogeneity=12.)
    if not closed_receiver:
        with pytest.raises(ValueError, match="close"):
            receiver.entries(0)
        receiver.close()
    solution = receiver.distribute([1., 2., 3., 4.])
    assert 3. * solution[0] + solution[1] == pytest.approx(2.)
    assert 3. * solution[0] - 2. * solution[2] == pytest.approx(4.)
    assert receiver.entries(3) is None
    donor.close()
    source = donor.distribute([1., 2., 3., 4.])
    assert 3. * source[0] - 2. * source[2] == pytest.approx(4.)
    assert source[3] == (4. if closed_donor else 12.)


def test_closed_receiver_merge_failure_leaves_equations_and_rows_unchanged():
    dh = layout()
    receiver = d.AffineConstraints(dh)
    receiver.add_constraint(indices=[0], weights=[1.], value=1.)
    receiver.close()
    donor = d.AffineConstraints(dh)
    donor.add_constraint(2, [], inhomogeneity=3.)
    donor.add_constraint(indices=[1], weights=[1.], value=2.)
    donor.add_constraint(indices=[1], weights=[1.], value=3.)
    before = receiver.distribute(np.zeros(4))
    with pytest.raises(ValueError, match="inconsistent"):
        receiver.merge(donor)
    assert receiver.entries(1) is None
    assert receiver.entries(2) is None
    np.testing.assert_array_equal(receiver.distribute(np.zeros(4)), before)
    with pytest.raises(ValueError, match="inconsistent"):
        donor.close()

    replacement = d.AffineConstraints(dh)
    replacement.add_constraint(indices=[1], weights=[1.], value=2.)
    receiver.merge(replacement)
    np.testing.assert_array_equal(receiver.distribute(np.zeros(4)), [1., 2., 0., 0.])


def test_open_merge_conflict_keeps_both_pending_vectors_separate():
    dh = layout()
    receiver = d.AffineConstraints(dh)
    donor = d.AffineConstraints(dh)
    receiver.add_constraint(indices=[0], weights=[1.], value=1.)
    donor.add_constraint(indices=[1], weights=[1.], value=2.)
    receiver.add_constraint(3, [], inhomogeneity=3.)
    donor.add_constraint(3, [], inhomogeneity=4.)
    with pytest.raises(ValueError, match="same DoF"):
        receiver.merge(donor)
    receiver.close()
    donor.close()
    np.testing.assert_array_equal(receiver.distribute(np.zeros(4)), [1., 0., 0., 3.])
    np.testing.assert_array_equal(donor.distribute(np.zeros(4)), [0., 2., 0., 4.])


def test_deferred_merge_inconsistency_does_not_close_or_change_either_operand():
    dh = layout()
    receiver = d.AffineConstraints(dh)
    donor = d.AffineConstraints(dh)
    receiver.add_constraint(indices=[0], weights=[1.], value=1.)
    donor.add_constraint(indices=[0], weights=[1.], value=2.)
    receiver.merge(donor)
    with pytest.raises(ValueError, match="inconsistent"):
        receiver.close()
    receiver.add_constraint(1, [], inhomogeneity=5.)
    with pytest.raises(ValueError, match="inconsistent"):
        receiver.close()
    donor.close()
    np.testing.assert_array_equal(donor.distribute(np.zeros(4)), [2., 0., 0., 0.])
