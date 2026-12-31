"""Check the published manual assembly recipe against analytic Q1 tensors."""

from pathlib import Path
import runpy

import numpy as np
import pytest

pytest.importorskip("dealii._native")


def test_manual_assembly_guide(capsys):
    root = Path(__file__).resolve().parents[2]
    guide = runpy.run_path(str(root / "examples/guides/assembling-manual/assembling_manual.py"))
    assert "Stiffness matrix of the last cell:" in capsys.readouterr().out

    # For a square of side 1/2, the Q1 stiffness is scale-invariant and
    # a unit-load contribution is cell area divided by four at each DoF.
    stiffness = np.array([[4, -1, -1, -2], [-1, 4, -2, -1],
                          [-1, -2, 4, -1], [-2, -1, -1, 4]]) / 6
    np.testing.assert_allclose(guide["local_matrix"], stiffness, rtol=0, atol=2e-15)
    np.testing.assert_allclose(guide["local_load"], 1 / 16, rtol=0, atol=2e-15)

    space = guide["V"]
    expected_matrix = np.zeros((space.n_dofs, space.n_dofs))
    sharing = np.zeros(space.n_dofs)
    for cell in space.active_cells():
        indices = cell.dof_indices
        expected_matrix[np.ix_(indices, indices)] += stiffness
        sharing[indices] += 1
    assert sharing.max() == 4
    np.testing.assert_allclose(guide["load"], sharing / 16, rtol=0, atol=2e-15)
    for i, column in enumerate(np.eye(space.n_dofs)):
        np.testing.assert_allclose(guide["matrix"].vmult(column.tolist()),
                                   expected_matrix[:, i], rtol=0, atol=2e-15)
