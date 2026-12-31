"""Compare the actual Step-1 lesson with the native mesh trace."""

from contextlib import chdir
import importlib.util
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np


TUTORIAL = Path(__file__).resolve().parents[3] / "examples" / "step1" / "step1.py"
QUAD_FACES = ((0, 2), (1, 3), (0, 1), (2, 3))
RADIUS_ATOL = 2e-14


def boundary_radii(tria, center):
    radii = []
    for cell in tria.active_cells():
        vertices = np.asarray(cell.vertices)
        for f, face in enumerate(cell.faces()):
            if face.at_boundary:
                radii.extend(np.linalg.norm(vertices[list(QUAD_FACES[f])] - center, axis=1))
    return sorted(radii)


def run_lesson(*, omit_first_mark=False):
    import matplotlib.pyplot as plt

    import dealii as d

    case = unittest.TestCase()
    refine = d.Triangulation.execute_coarsening_and_refinement
    center = np.array([1.0, 0.0])
    checkpoints = []

    def observe_refinement(mesh):
        first = not checkpoints
        if first and omit_first_mark:
            next(cell for cell in mesh.active_cells() if cell.refine_flag).clear_refine_flag()
        marks = {cell.id for cell in mesh.active_cells() if cell.refine_flag}
        checkpoints.append((mesh.n_active_cells(), boundary_radii(mesh, center), marks))
        if first:
            iterator = iter(mesh.active_cells())
            cell = next(iterator)
            retained = cell.vertices
            expected = retained.copy()
            edited = cell.vertices
            edited[0] = (1e6, 1e6)
            np.testing.assert_array_equal(cell.vertices, expected)
        refine(mesh)
        if first:
            with case.assertRaisesRegex(ValueError, "stale after a triangulation change"):
                _ = cell.vertices
            with case.assertRaisesRegex(ValueError, "stale after a triangulation change"):
                next(iterator)
            np.testing.assert_array_equal(retained, expected)

    try:
        with tempfile.TemporaryDirectory() as work, chdir(work):
            with patch.object(d.Triangulation, "execute_coarsening_and_refinement", observe_refinement):
                lesson = runpy.run_path(str(TUTORIAL), run_name="__main__")
            for filename in ("grid-1.svg", "grid-2.svg"):
                grid = ET.parse(filename).getroot()
                assert grid.tag == "{http://www.w3.org/2000/svg}svg"
                assert len(grid) > 0
            figures = [plt.figure(number) for number in plt.get_fignums()]
            assert len(figures) == 3
            for figure in figures:
                assert len(figure.axes[0].collections) > 0
                figure.canvas.draw()
    finally:
        plt.close("all")

    annulus = lesson["annulus"]
    checkpoints.append((annulus.n_active_cells(), boundary_radii(annulus, center), None))
    return lesson["square"].n_active_cells(), checkpoints


def check_trace(lines, square_cells, checkpoints):
    trace = iter(lines)
    assert square_cells == int(next(trace)) == 256
    assert len(checkpoints) == 6
    max_deviation = 0.0

    for cycle, (active, radii, marks) in enumerate(checkpoints):
        assert active == int(next(trace)), f"cycle {cycle}: active-cell count differs"
        reference_radii = sorted(map(float, next(trace).split()))
        expected = [0.5] * (20 * 2**cycle) + [1.0] * (20 if cycle == 0 else 40)
        np.testing.assert_allclose(radii, reference_radii, atol=RADIUS_ATOL, rtol=0)
        np.testing.assert_allclose(radii, expected, atol=RADIUS_ATOL, rtol=0)
        max_deviation = max(max_deviation, np.max(np.abs(np.asarray(radii) - expected)))
        if marks is not None:
            assert marks == set(next(trace).split()), f"cycle {cycle}: marked cell IDs differ"

    assert next(trace, None) is None
    return max_deviation


def check(reference):
    trace = subprocess.check_output([reference], text=True).splitlines()
    max_deviation = check_trace(trace, *run_lesson())
    # A missing refinement mark still produces three figures, but the
    # independent native trace must reject the different numerical trajectory.
    with unittest.TestCase().assertRaisesRegex(AssertionError, "marked cell IDs differ"):
        check_trace(trace, *run_lesson(omit_first_mark=True))
    print("Native and Python marks/counts agree for all five passes. "
          f"Maximum boundary radius deviation: {max_deviation:.3g}.")


if __name__ == "__main__":
    # The independent reference suite can also run with NumPy alone.
    if importlib.util.find_spec("dealii") is None:
        print("The step-1 Python comparison requires an installed py-dealii runtime.")
        sys.exit(77)
    import matplotlib

    matplotlib.use("Agg")
    check(sys.argv[1])
