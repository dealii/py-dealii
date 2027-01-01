"""Compare the executed Step-10 script with independent deal.II JxW sums."""

from pathlib import Path
import runpy
import subprocess
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")


def main():
    report = subprocess.check_output([sys.argv[1]], text=True)
    reference = np.array([line.split() for line in report.splitlines()], dtype=float)
    script = Path(__file__).resolve().parents[3] / "examples/step10/step10.py"
    chapter = runpy.run_path(str(script))
    expected_keys = [(level, degree, count) for level, count in enumerate(chapter["cells"])
                     for degree in chapter["degrees"]]
    np.testing.assert_array_equal(reference[:, :3], expected_keys)
    np.testing.assert_allclose(chapter["areas"].ravel(), reference[:, 3], rtol=0, atol=4e-13)
    np.testing.assert_allclose(
        2 * chapter["half_perimeters"].ravel(), reference[:, 4], rtol=0, atol=4e-13,
    )
    print("Step-10 area and perimeter agree with direct deal.II loops for all 24 cases.")


if __name__ == "__main__":
    main()
