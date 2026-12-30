"""Compare the runnable Python step-1 chapter against the native trace."""

import importlib.util
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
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


def check(reference):
    import dealii as d

    trace = iter(subprocess.check_output([reference], text=True).splitlines())
    square_cells = int(next(trace))
    os.environ["MPLBACKEND"] = "Agg"
    with tempfile.TemporaryDirectory() as work:
        previous = Path.cwd()
        try:
            os.chdir(work)
            tutorial = runpy.run_path(str(TUTORIAL), run_name="__main__")
            for filename in ("grid-1.svg", "grid-2.svg"):
                grid = ET.parse(filename).getroot()
                assert grid.tag == "{http://www.w3.org/2000/svg}svg"
                assert len(grid) > 0
        finally:
            os.chdir(previous)
    assert tutorial["square_cells"] == square_cells == 256

    center = tutorial["center"]
    inner, outer = tutorial["inner_radius"], tutorial["outer_radius"]
    tria = d.Triangulation()
    d.GridGenerator.hyper_shell(tria, center, inner, outer, 10)
    coarse_iterator = iter(tria.active_cells())
    coarse_cell = next(coarse_iterator)
    retained = coarse_cell.vertices
    original_vertices = np.array(retained, copy=True)
    edited = coarse_cell.vertices
    edited[0] = (1e6, 1e6)
    np.testing.assert_array_equal(coarse_cell.vertices, original_vertices)

    case = unittest.TestCase()
    counts = []
    marked = 0
    max_deviation = 0.0
    for cycle in range(6):
        active = int(next(trace))
        assert tria.n_active_cells() == active
        counts.append((cycle, marked, active))
        radii = boundary_radii(tria, center)
        reference_radii = sorted(map(float, next(trace).split()))
        expected = [inner] * (20 * 2**cycle) + [outer] * (20 if cycle == 0 else 40)
        np.testing.assert_allclose(radii, reference_radii, atol=RADIUS_ATOL, rtol=0)
        np.testing.assert_allclose(radii, expected, atol=RADIUS_ATOL, rtol=0)
        max_deviation = max(max_deviation, np.max(np.abs(np.asarray(radii) - expected)))
        if cycle == 5:
            break
        marked = tutorial["mark_inner_cells"](tria, center, inner)
        marked_ids = {cell.id for cell in tria.active_cells() if cell.refine_flag}
        assert marked == len(marked_ids)
        assert marked_ids == set(next(trace).split())
        tria.execute_coarsening_and_refinement()
        if cycle == 0:
            with case.assertRaisesRegex(ValueError, "stale after a triangulation change"):
                _ = coarse_cell.vertices
            with case.assertRaisesRegex(ValueError, "stale after a triangulation change"):
                next(coarse_iterator)
            np.testing.assert_array_equal(retained, original_vertices)
    assert tutorial["pass_counts"] == counts
    print(f"Native and Python marks/counts agree for all five passes. "
          f"Maximum boundary radius deviation: {max_deviation:.3g}.")


if __name__ == "__main__":
    # The independent reference suite can also run with NumPy alone.
    if importlib.util.find_spec("dealii") is None:
        print("The step-1 Python comparison requires an installed py-dealii runtime.")
        sys.exit(77)
    check(sys.argv[1])
