"""Compare the public facet evaluator and example with a direct deal.II program."""

from io import StringIO
from pathlib import Path
import subprocess
import sys

import numpy as np

import _native

# CTest builds the extension beside the executables. Use the source adapters
# with that exact extension even when another runtime wheel is installed.
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "runtime/python"), str(ROOT / "compiler/src"), str(ROOT)]
sys.modules["dealii._native"] = _native
import dealii as d
from examples.flux_jump.flux_jump import flux_jump_squared, make_patch


def check(degree):
    output = subprocess.check_output([sys.argv[1], str(degree)], text=True)
    samples, totals = output.split("indicators")
    samples = np.loadtxt(StringIO(samples)).reshape(-1, 3, 11)
    expected = {tuple(rows[0, :3].astype(int)): rows[:, 3:] for rows in samples}

    space = make_patch(degree)
    u = d.Function(space)
    x, y = d.DoFTools.map_dofs_to_support_points(space.dof_handler).T
    values = 1 + 2 * x - 3 * y + 4 * np.maximum(x - 1, 0)
    if degree == 2:
        values += x * y + y * y
    u.assign(values)

    face_values = d.FEFaceValues(space, d.QGauss(3))
    subface_values = d.FESubfaceValues(space, d.QGauss(3))

    def compare(evaluator, cell, f, s=-1):
        actual = np.column_stack((
            evaluator.quadrature_points, evaluator.JxW, evaluator.normal_vectors,
            evaluator.get_function_values(u), evaluator.get_function_gradients(u),
        ))
        np.testing.assert_allclose(actual, expected.pop((cell.active_cell_index, f, s)),
                                   atol=1e-12, rtol=0)

    for cell in space.active_cells():
        for f, face in enumerate(cell.faces()):
            face_values.reinit(cell, f)
            compare(face_values, cell, f)
            for s in range(face.n_children):
                subface_values.reinit(cell, f, s)
                compare(subface_values, cell, f, s)

    assert not expected
    np.testing.assert_allclose(flux_jump_squared(u), np.fromstring(totals, sep=" "),
                               atol=1e-12, rtol=0)


for degree in (1, 2):
    check(degree)
