"""Compare the executed Step-2 script against native deal.II on the same mesh."""

from contextlib import chdir
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np


TUTORIAL = Path(__file__).resolve().parents[3] / "examples" / "step2" / "step2.py"
# Q1 maps the same vertices in each run, so allow only floating-point roundoff.
POINT_ATOL = 2e-14


def check_snapshot(trace, points, pattern, couplings):
    dofs, nnz, bandwidth = map(int, next(trace).split())
    expected_points = [tuple(map(float, next(trace).split())) for _ in range(dofs)]
    expected_pairs = {tuple(map(int, next(trace).split())) for _ in range(nnz)}
    np.testing.assert_allclose(points, expected_points, atol=POINT_ATOL, rtol=0)
    assert pattern.shape == (dofs, dofs)
    assert pattern.n_nonzero_elements() == len(expected_pairs) == nnz
    assert pattern.bandwidth() == bandwidth
    assert couplings == expected_pairs
    assert all(pattern.exists(i, j) for i, j in expected_pairs)
    print(f"Native structure agrees: {dofs} DoFs, {nnz} entries, bandwidth {bandwidth}.")


def check(reference):
    trace = iter(subprocess.check_output([reference], text=True).splitlines())
    expected_cells = list(map(int, next(trace).split()))
    with tempfile.TemporaryDirectory() as work, chdir(work):
        tutorial = runpy.run_path(str(TUTORIAL), run_name="__main__")
        assert Path("mesh.gnuplot").stat().st_size > 0
        for filename in ("mesh.svg", "numbering.svg", "numbering-detail.svg"):
            svg = ET.parse(filename).getroot()
            assert svg.tag == "{http://www.w3.org/2000/svg}svg"
            assert len(svg) > 0

    assert tutorial["active_cells"] == expected_cells
    for stage in (0, 1):
        check_snapshot(
            trace, tutorial[f"x{stage}"], tutorial[f"sp{stage}"], tutorial[f"pairs{stage}"],
        )
    assert next(trace, None) is None

    space, field, assembler = (tutorial[name] for name in ("space1", "field1", "assembler1"))
    system = assembler.finalize()
    assert system.matrix.shape == (space.n_dofs, space.n_dofs)
    assert any(system.constraints.is_constrained(i) for i in range(space.n_dofs))
    np.testing.assert_allclose(field.snapshot()[1], tutorial["x1"][:, 0], atol=POINT_ATOL, rtol=0)


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    check(sys.argv[1])
