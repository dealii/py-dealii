"""Run the independent Step 6 extensions against the installed package."""

from pathlib import Path
from runpy import run_path

import dealii as d
import numpy as np
import pytest
import ufl


GUIDES = Path(__file__).resolve().parents[2] / "examples" / "guides"


@pytest.mark.parametrize("degree", [1, 2])
def test_guide_measures_the_two_hanging_subfaces(degree, capsys):
    guide = run_path(str(GUIDES / "step6-flux-jump" / "flux_jump.py"), run_name="__main__")
    assert "Squared jump integral: 16" in capsys.readouterr().out
    np.testing.assert_allclose(guide["squared_jumps"].sum(), 16, atol=1e-12, rtol=0)
    space = guide["make_patch"](degree)
    field = d.Function(space)
    x, y = d.DoFTools.map_dofs_to_support_points(space.dof_handler).T
    affine = 1 + 2 * x - 3 * y
    field.assign(affine)
    np.testing.assert_allclose(guide["flux_jump_squared"](field), 0, atol=1e-12, rtol=0)

    field.assign(affine + 4 * np.maximum(x - 1, 0))
    expected = np.empty(space.triangulation.n_active_cells())
    for cell in space.active_cells():
        center_x = cell.triangulation_cell().center[0]
        expected[cell.active_cell_index] = 8 if center_x < 1 else 4 if center_x < 1.5 else 0
    np.testing.assert_allclose(guide["flux_jump_squared"](field), expected, atol=1e-12, rtol=0)
    with pytest.raises(ValueError, match="different physical points"):
        guide["_match_points"](np.array([[1., 0.]]), np.array([[1., .5]]))


@pytest.fixture
def transfer_guide(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return run_path(str(GUIDES / "step6-solution-transfer" / "solution_transfer.py"))


def test_transfer_preserves_an_affine_polynomial(transfer_guide):
    guide = transfer_guide
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [2, 1], (0., 0.), (1., 1.), colorize=True)
    space = d.FunctionSpace(tria, "Q", 1)
    x, y = d.DoFTools.map_dofs_to_support_points(space.dof_handler).T
    field = d.Function(space).assign(1 + x + 2 * y)

    next(iter(tria.active_cells())).set_refine_flag()
    transfer, new_space = guide["transfer_to_adapted_space"](field)
    X, Y = ufl.SpatialCoordinate(tria)
    bcs = [d.DirichletBC(new_space, 1 + X + 2 * Y, "on_boundary")]
    result = transfer.interpolate(new_space, bcs=bcs)
    x, y = d.DoFTools.map_dofs_to_support_points(new_space.dof_handler).T
    values = result.snapshot()[1]
    expected = 1 + x + 2 * y
    np.testing.assert_allclose(values, expected, atol=1e-13, rtol=0)
    assert new_space.triangulation.n_active_cells() == 5


def check_solver_starts(guide, transferred, bcs, cache_dir):
    space = transferred.function_space
    system = guide["assemble_problem"](space, bcs, cache_dir=cache_dir)
    options = guide["CG_OPTIONS"]
    matrix, rhs = system.matrix, np.asarray(system.rhs)
    physical_start = transferred.snapshot()[1]
    constrained_mask = np.array([system.constraints.is_constrained(i) for i in range(space.n_dofs)])
    constrained = np.flatnonzero(constrained_mask).tolist()
    free = np.flatnonzero(~constrained_mask).tolist()
    np.testing.assert_array_equal(physical_start, system.constraints.distribute(physical_start.tolist()))
    algebraic_start = physical_start.copy()
    algebraic_start[constrained] = rhs[constrained] / [matrix.el(i, i) for i in constrained]
    start_difference = float(np.linalg.norm(physical_start - algebraic_start))
    assert start_difference > 0, "The adapted mesh should have nonzero hanging values"

    zero = d.Function(space)
    cold = d.solve(system, zero, **options)
    warm = d.solve(system, transferred, initial_guess="current", **options)
    np.testing.assert_allclose(cold.initial_algebraic_residual_norm, np.linalg.norm(rhs), rtol=2e-14)
    np.testing.assert_allclose(warm.initial_algebraic_residual_norm,
                               np.linalg.norm(rhs - matrix @ algebraic_start), rtol=2e-13, atol=2e-13)
    target = cold.residual_tolerance
    assert warm.residual_tolerance == target
    np.testing.assert_allclose(target, options["rtol"] * np.linalg.norm(rhs), rtol=2e-14)
    for report in cold, warm:
        assert report.converged and report.algebraic_residual_norm <= target
        assert report.free_residual_norm <= target

    cold_field, warm_field = zero.snapshot()[1], transferred.snapshot()[1]
    for values in cold_field, warm_field:
        np.testing.assert_array_equal(values, system.constraints.distribute(values.tolist()))
    free_matrix = np.array([[matrix.el(i, j) for j in free] for i in free])
    lambda_min = np.linalg.eigvalsh(free_matrix)[0]
    assert lambda_min > 0
    bound = float(2 * target / lambda_min)
    difference = float(np.linalg.norm((warm_field - cold_field)[free]))
    assert difference <= bound
    return cold, warm, difference, bound, start_difference


def test_adapted_guide_uses_the_current_field(transfer_guide, tmp_path):
    guide = transfer_guide
    assert (guide["old_cells"], guide["old_dofs"]) == (20, 89)
    assert guide["tria"].n_active_cells() == 38
    assert guide["new_space"].n_dofs == 183
    with pytest.raises(ValueError, match="(?i)stale"):
        guide["old_field"].snapshot()
    with pytest.raises(ValueError, match="(?i)stale"):
        np.asarray(guide["indicators"])

    initial = d.Function(guide["new_space"]).assign(guide["transferred"].snapshot()[1])
    revision, values = initial.snapshot()
    cold, warm, error, bound, start_difference = check_solver_starts(
        guide, initial, guide["bcs"], tmp_path,
    )
    assert cold.residual_tolerance == warm.residual_tolerance
    assert start_difference > 0 and error <= bound
    revised, solved = initial.snapshot()
    assert revised == revision + 1 and not np.array_equal(values, solved)
    assert guide["report"].iterations == warm.iterations
    np.testing.assert_allclose(guide["solution"].snapshot()[1], solved, rtol=0, atol=1e-13)
