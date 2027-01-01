"""Preserve native constraint composition and assembled-system ownership."""

import numpy as np
import pytest
import ufl

import dealii as d


def space():
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [2, 2], (0., 0.), (1., 1.), colorize=True)
    return d.FunctionSpace(mesh, "Q", 1)


def rows(dh, definitions=(), *, closed=False):
    result = d.AffineConstraints(dh)
    for index, entries, offset in definitions:
        result.add_constraint(index, entries, inhomogeneity=offset)
    if closed:
        result.close()
    return result


@pytest.mark.parametrize("left_closed,right_closed", [(False, False), (False, True),
                                                       (True, False), (True, True)])
def test_merge_keeps_receiver_state_and_source(left_closed, right_closed):
    dh = space().dof_handler
    left = rows(dh, [(0, [(1, 2.)], 1.)], closed=left_closed)
    right = rows(dh, [(1, [(2, 3.)], 4.)], closed=right_closed)
    left.merge(right)
    if not left_closed:
        with pytest.raises(ValueError, match="close"):
            left.entries(0)
        left.add_constraint(3, [(2, -1.)], inhomogeneity=2.)
        left.close()
        assert left.entries(3) == ((2, -1.),)
    else:
        with pytest.raises(ValueError, match="closed"):
            left.add_constraint(3, [(2, -1.)])
    assert left.entries(0) == ((2, 6.),)
    assert left.inhomogeneity(0) == 9.
    assert left.entries(1) == ((2, 3.),)
    if not right_closed:
        with pytest.raises(ValueError, match="close"):
            right.entries(1)
        right.add_constraint(2, [(4, .5)])
        right.close()
        assert right.entries(1) == ((4, 1.5),)
    else:
        assert right.entries(1) == ((2, 3.),)
    assert right.inhomogeneity(1) == 4.
    assert not right.is_constrained(0)


def test_native_conflict_policies_and_failure_atomicity():
    dh = space().dof_handler
    policy = d.MergeConflictBehavior
    assert policy is d.Dimensions(2).MergeConflictBehavior
    right = rows(dh, [(0, [(2, -2.)], 4.)], closed=True)
    default = rows(dh, [(0, [(1, 3.)], 2.), (1, [(3, 1.)], 1.)], closed=True)
    with pytest.raises(ValueError, match="same DoF on both sides"):
        default.merge(right)
    assert default.entries(0) == ((3, 3.),)
    assert default.inhomogeneity(0) == 5.
    with pytest.raises(ValueError, match="same DoF on both sides"):
        default.merge(default)
    default.merge(right, policy.left_object_wins)
    assert default.entries(0) == ((3, 3.),)
    default.merge(right, policy.right_object_wins, allow_different_local_lines=True)
    assert default.entries(0) == right.entries(0) == ((2, -2.),)
    assert default.inhomogeneity(0) == right.inhomogeneity(0) == 4.


def test_merge_rejects_cycles_wrong_layout_and_stale_owner():
    V = space()
    dh = V.dof_handler
    left = rows(dh, [(0, [(1, 1.)], 2.)], closed=True)
    with pytest.raises(ValueError, match="cycle"):
        left.merge(rows(dh, [(1, [(0, 1.)], 0.)]))
    assert left.entries(0) == ((1, 1.),)
    assert left.inhomogeneity(0) == 2.
    with pytest.raises(ValueError, match="different DoF handlers"):
        left.merge(rows(space().dof_handler), allow_different_local_lines=True)
    V.triangulation.refine_global(1)
    with pytest.raises(ValueError, match="stale|changed"):
        left.merge(left)


def test_merge_hanging_and_boundary_values_matches_direct_population():
    V = space()
    mesh = V.triangulation
    next(iter(mesh.active_cells())).set_refine_flag()
    mesh.execute_coarsening_and_refinement()
    dh = d.FunctionSpace(mesh, "Q", 1).dof_handler
    left, right, reference = (rows(dh) for _ in range(3))
    d.DoFTools.make_hanging_node_constraints(dh, left)
    d.DoFTools.make_hanging_node_constraints(dh, reference)
    d.VectorTools.interpolate_boundary_values(dh, 2, 1.25, right)
    d.VectorTools.interpolate_boundary_values(dh, 2, 1.25, reference)
    left.merge(right)
    left.close()
    reference.close()
    for i in range(dh.n_dofs()):
        assert left.entries(i) == reference.entries(i)
        assert left.inhomogeneity(i) == reference.inhomogeneity(i)


def test_assembled_system_owns_immutable_reconstruction(tmp_path):
    V = space()
    dh = V.dof_handler
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a, L = p * v * ufl.dx, v * ufl.dx
    constraints = rows(dh, [(0, [(1, 2.)], 1.)], closed=True)
    ordinary = d.DoFTools.make_sparsity_pattern(dh, constraints=constraints,
                                             keep_constrained_dofs=False)
    A, b = d.SparseMatrix(ordinary), np.zeros(V.n_dofs)
    local = d.LocalAssembler(a, L, cache_dir=tmp_path)
    for cell in dh.active_cells():
        constraints.distribute_local_to_global(*local.assemble(cell), cell.dof_indices, A, b)
    system = d.AssembledSystem(A, b, constraints)
    extra = rows(dh, [(0, [(2, 3.)], 4.)], closed=True)
    policy = d.MergeConflictBehavior.right_object_wins
    with pytest.raises(ValueError, match="constraint snapshot"):
        system.constraints.merge(extra, policy)
    constraints.merge(extra, policy)
    assert constraints.entries(0) == ((2, 3.),)
    assert system.constraints.entries(0) == ((1, 2.),)

    target = d.Function(V)
    assert d.solve(system, target).converged
    reconstructed = target.snapshot()[1]
    expected = d.Function(V)
    control = d.SolverControl(1000, 1e-12)
    assert d.SolverGMRES(control).solve(A, expected, b).converged
    system.constraints.distribute(expected)
    np.testing.assert_allclose(reconstructed, expected.snapshot()[1], rtol=0, atol=1e-10)
    assert reconstructed[0] == pytest.approx(2 * reconstructed[1] + 1.)
