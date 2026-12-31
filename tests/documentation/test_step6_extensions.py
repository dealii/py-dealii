"""Run the manual's independent Step 6 extensions against the installed package."""

from pathlib import Path
from runpy import run_path

import numpy as np
import pytest


GUIDES = Path(__file__).resolve().parents[2] / "examples" / "guides"


@pytest.mark.parametrize("degree", [1, 2])
def test_guide_measures_the_two_hanging_subfaces(degree):
    guide = run_path(str(GUIDES / "step6-flux-jump" / "flux_jump.py"))
    affine, piecewise = guide["patch_results"](degree)
    np.testing.assert_allclose(affine, 0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(np.sort(piecewise), [0, 0, 4, 4, 8], atol=1e-12, rtol=0)
    with pytest.raises(ValueError, match="different physical points"):
        guide["_match_points"](np.array([[1., 0.]]), np.array([[1., .5]]))


def test_guide_transfers_a_polynomial_and_uses_the_current_field(tmp_path):
    guide = run_path(str(GUIDES / "step6-solution-transfer" / "solution_transfer.py"))
    space, polynomial_error = guide["polynomial_transfer"]()
    assert space.triangulation.n_active_cells() == 5
    assert polynomial_error <= 1e-13

    u, bcs, stale, old_dofs, old_cells = guide["transferred_disk"](cache_dir=tmp_path)
    assert len(stale) == 2 and all("stale" in message.lower() for message in stale)
    assert old_cells == 20 and old_dofs == 89
    assert u.function_space.triangulation.n_active_cells() > old_cells
    revision, values = u.snapshot()
    cold, warm, error, bound, start_difference = guide["compare_starts"](u, bcs, cache_dir=tmp_path)
    assert cold.residual_tolerance == warm.residual_tolerance
    assert start_difference > 0 and error <= bound
    revised, solved = u.snapshot()
    assert revised == revision + 1 and not np.array_equal(values, solved)
