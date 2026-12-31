"""Check the worked hanging-face traversal on a solved Poisson field."""

from pathlib import Path
from runpy import run_path

import dealii as d
import numpy as np
import pytest


LESSON = (Path(__file__).resolve().parents[2]
          / "examples/native/adaptive-flux-jumps/adaptive_flux_jumps.py")


def test_solved_flux_jumps_match_coarse_first_quadrature(capsys):
    pytest.importorskip("pyvista")
    example = run_path(str(LESSON), run_name="__main__")
    assert example["report"].converged
    space, solution = example["V"], example["solution"]
    boundary = d.VectorTools.interpolate_boundary_values(space.dof_handler, 0, 0.0)
    _, values = solution.snapshot()
    assert boundary and np.isfinite(values).all() and np.linalg.norm(values) > 0
    np.testing.assert_array_equal(values[list(boundary)], 0.0)

    # Traverse the coarse face first and use a higher-order rule than the
    # lesson uses. Pair quadrature samples by minimum physical distance.
    cells = {cell.id: cell for cell in space.active_cells()}
    owner, face_no = next((cell, index) for cell in cells.values()
                          for index, face in enumerate(cell.faces()) if face.n_children)
    assert owner.face(face_no).n_children == 2
    fine = d.FEFaceValues(space, d.QGauss(5))
    coarse = d.FESubfaceValues(space, d.QGauss(5))
    expected = []
    for subface in range(2):
        neighbor = cells[owner.neighbor_child_on_subface(face_no, subface).id]
        opposite = next(i for i, face in enumerate(neighbor.faces())
                        if not face.at_boundary and neighbor.neighbor(i).id == owner.id)
        coarse.reinit(owner, face_no, subface)
        fine.reinit(neighbor, opposite)
        distance = np.linalg.norm(coarse.quadrature_points[:, None] - fine.quadrature_points, axis=2)
        aligned = distance.argmin(axis=1)
        np.testing.assert_allclose(distance.min(axis=1), 0.0, atol=1e-14)
        np.testing.assert_allclose(coarse.JxW.sum(), 0.5, atol=1e-14)
        coarse_flux = np.sum(coarse.normal_vectors * coarse.get_function_gradients(solution), axis=1)
        fine_flux = np.sum(fine.normal_vectors * fine.get_function_gradients(solution), axis=1)
        expected.append((coarse_flux + fine_flux[aligned]) ** 2 @ coarse.JxW)

    assert all(value > 0 for value in expected)
    np.testing.assert_allclose(sorted(example["segment_integrals"]), sorted(expected), rtol=0, atol=1e-13)
    assert "Owned hanging segments: 2" in capsys.readouterr().out
