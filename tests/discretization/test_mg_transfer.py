"""Exercise the installed serial multigrid transfer and vector ownership."""

import gc
import weakref

import numpy as np
import pytest

import dealii as d

pytest.importorskip("dealii._native")


def layout(*, local=False):
    mesh = d.Triangulation()
    d.GridGenerator.hyper_ball(mesh)
    mesh.refine_global(1 if local else 2)
    if local:
        next(iter(mesh.active_cells())).set_refine_flag()
        mesh.execute_coarsening_and_refinement()
    space = d.FunctionSpace(mesh, "Q", 1)
    dh = space.dof_handler
    dh.distribute_mg_dofs()
    constraints = d.MGConstrainedDoFs()
    constraints.initialize(dh)
    constraints.make_zero_boundary_constraints(dh, {0})
    return space, constraints


@pytest.mark.parametrize("local", [False, True])
def test_prebuilt_transfer_overwrites_adds_and_copies(local):
    space, constraints = layout(local=local)
    dh = space.dof_handler
    transfer = d.Dimensions(2).MGTransferPrebuilt(constraints)
    transfer.build(dh)
    levels = d.MGLevelVectors(dh)
    assert len(levels) == dh.triangulation.n_levels()
    top = len(levels) - 1
    assert all(not np.any(levels[level]) for level in range(len(levels)))
    rng = np.random.default_rng(433)
    coarse = rng.random(dh.n_dofs(top - 1))
    fine = rng.random(dh.n_dofs(top))
    levels[top - 1] = coarse
    levels[top] = 100. + fine
    transfer.prolongate(top, levels, levels)
    prolonged = levels[top]
    np.testing.assert_equal(levels[top - 1], coarse)
    assert np.max(np.abs(prolonged)) < 100
    levels[top] = fine
    transfer.restrict_and_add(top, levels, levels)
    # A nonzero destination retains its initial values plus the transpose action.
    np.testing.assert_allclose((levels[top - 1] - coarse) @ coarse, fine @ prolonged,
                               atol=2e-13, rtol=0.)
    field = d.Function(space)
    field.assign(1. + np.arange(dh.n_dofs()) / 16.)
    transfer.copy_to_mg(levels, field)
    if local:
        assert dh.n_dofs(top) < dh.n_dofs()
        assert np.any(levels[top - 1])
    else:
        assert not np.any(levels[top - 1])
    expected = np.empty(dh.n_dofs())
    transfer.copy_from_mg(expected, levels)
    output = d.Function(space)
    transfer.copy_from_mg(output, levels)
    np.testing.assert_equal(output.snapshot()[1], expected)
    assert np.any(expected)
    copy = levels[top]
    copy.fill(100.)
    assert not np.any(levels[top] == 100.)


def test_constraints_snapshot_and_vector_owners():
    space, constraints = layout(local=True)
    dh = space.dof_handler
    transfer = d.MGTransferPrebuilt(constraints)
    transfer.build(dh)
    top = dh.triangulation.n_levels() - 1
    first = d.MGLevelVectors(dh)
    first[top - 1] = np.arange(dh.n_dofs(top - 1))
    second = d.MGLevelVectors(dh)
    transfer.prolongate(top, second, first)
    before = second[top]
    constraints.clear()
    with pytest.raises(ValueError, match="initialize"):
        transfer.build(dh)
    retained_handler = weakref.ref(dh)
    retained_constraints = weakref.ref(constraints)
    del space, dh, constraints
    gc.collect()
    assert retained_handler() is not None and retained_constraints() is not None
    transfer.prolongate(top, second, first)
    np.testing.assert_equal(second[top], before)


def test_mismatched_stale_and_invalid_transfer_inputs():
    space, constraints = layout()
    dh = space.dof_handler
    transfer = d.MGTransferPrebuilt(constraints)
    vectors = d.MGLevelVectors(dh)
    other_space = d.FunctionSpace(space.triangulation, "Q", 1)
    other_dh = other_space.dof_handler
    other_dh.distribute_mg_dofs()
    other = d.MGLevelVectors(other_dh)
    with pytest.raises(ValueError, match="Build"):
        transfer.prolongate(1, vectors, vectors)
    with pytest.raises(ValueError, match="another DoF handler"):
        transfer.build(other_dh)
    transfer.build(dh)
    with pytest.raises(ValueError, match="different DoF handler"):
        transfer.prolongate(1, vectors, other)
    with pytest.raises(ValueError, match="different DoF handler"):
        transfer.copy_to_mg(vectors, d.Function(other_space))
    with pytest.raises(ValueError, match="different DoF handler"):
        transfer.copy_from_mg(d.Function(other_space), vectors)
    with pytest.raises(ValueError, match="active DoF count"):
        transfer.copy_to_mg(vectors, np.empty(1))
    with pytest.raises(ValueError, match="active DoF count"):
        transfer.copy_from_mg(np.ones(1), vectors)
    with pytest.raises(ValueError, match="writable"):
        transfer.copy_from_mg(np.zeros(2 * dh.n_dofs())[::2], vectors)
    with pytest.raises(ValueError, match="real"):
        vectors[0] = np.ones(dh.n_dofs(0), dtype=complex)
    with pytest.raises(ValueError, match="size"):
        vectors[0] = [1.]
    with pytest.raises(IndexError, match="above zero"):
        transfer.restrict_and_add(0, vectors, vectors)
    with pytest.raises(IndexError, match="out of range"):
        transfer.prolongate(2**64, vectors, vectors)
    with pytest.raises(TypeError, match="integer"):
        vectors[True]
    with pytest.raises(IndexError, match="out of range"):
        vectors[-1]

    dh.distribute_mg_dofs()
    with pytest.raises(ValueError, match="stale"):
        _ = vectors[0]
    with pytest.raises(ValueError, match="stale"):
        transfer.copy_to_mg(vectors, np.zeros(dh.n_dofs()))
    constraints.initialize(dh)
    transfer.build(dh)
    fresh = d.MGLevelVectors(dh)
    transfer.copy_to_mg(fresh, np.zeros(dh.n_dofs()))
    assert not np.any(fresh[0])
    space.triangulation.refine_global(1)
    with pytest.raises(ValueError, match="mesh changed"):
        transfer.prolongate(1, fresh, fresh)
