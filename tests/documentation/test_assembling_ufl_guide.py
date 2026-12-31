"""Check the published assembly recipe against an analytic Q1 reduction."""

from pathlib import Path
import runpy

import numpy as np
import pytest

pytest.importorskip("dealii._native")


def test_ufl_assembly_with_lifting(capsys):
    root = Path(__file__).resolve().parents[2]
    guide = runpy.run_path(str(root / "examples/guides/assembling-ufl/assembling_ufl.py"))
    assert "Assembled 9 DoFs" in capsys.readouterr().out
    space, system = guide["V"], guide["system"]
    points = guide["d"].DoFTools.map_dofs_to_support_points(space.dof_handler)
    center, = np.flatnonzero(np.all(np.isclose(points, 0.5), axis=1))
    free, = [index for index in range(space.n_dofs) if not system.constraints.is_constrained(index)]
    assert free == center

    # Each quarter-square contributes 2/3 to the center diagonal and
    # area/4 to the source there. Because the raw stiffness has zero
    # row sum, the boundary coefficients all equal to 1 lift an
    # additional center diagonal into the right-hand side.
    expected_diagonal = 4 * (2 / 3)
    assert system.matrix.el(center, center) == pytest.approx(expected_diagonal, abs=1e-14)
    assert system.rhs[center] == pytest.approx(1 / 4 + expected_diagonal, abs=1e-14)
    assert system.rhs[center] != pytest.approx(1 / 4)
