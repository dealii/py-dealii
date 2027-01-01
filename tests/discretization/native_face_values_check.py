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


def check_dg_interfaces():
    raw = subprocess.check_output([sys.argv[1], "--dg-interface"], text=True)
    records = np.loadtxt(StringIO(raw)).reshape(-1, 3, 14)
    expected = {tuple(rows[0, :5].astype(int)): rows[:, 5:] for rows in records}

    space = d.FunctionSpace(make_patch(1).triangulation, "DGQ", 1)
    field = d.Function(space)
    nodes = d.DoFTools.map_dofs_to_support_points(space.dof_handler)
    coefficients = np.empty(space.n_dofs)
    for cell in space.active_cells():
        indices = cell.dof_indices
        x, y = nodes[indices].T
        coefficients[indices] = 2. + cell.active_cell_index + x - y
    field.assign(coefficients)
    evaluator = d.FEInterfaceValues(space, d.QGauss(3), mapping=d.MappingQ1())

    def check_bound(reference):
        plus, minus = evaluator.plus, evaluator.minus
        gradient = np.einsum("qid,i->qd", evaluator.average_of_shape_gradients,
                             coefficients[evaluator.interface_dof_indices])
        actual = np.column_stack((
            plus.quadrature_points, plus.JxW, plus.normal_vectors,
            evaluator.get_jump_in_function_values(field),
            evaluator.get_average_of_function_values(field), gradient,
        ))
        np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-12)
        np.testing.assert_allclose(plus.quadrature_points, minus.quadrature_points,
                                   rtol=0, atol=1e-12)
        np.testing.assert_allclose(plus.normal_vectors, -minus.normal_vectors,
                                   rtol=0, atol=1e-12)

    for face in space.interior_faces():
        subface = -1 if face.plus_subface is None else face.plus_subface
        key = (face.plus_cell.active_cell_index, face.plus_face, subface,
               face.minus_cell.active_cell_index, face.minus_face)
        reference = expected.pop(key)
        evaluator.reinit(face)
        check_bound(reference)
        evaluator.reinit(face.plus_cell, face.plus_face, face.plus_subface,
                         face.minus_cell, face.minus_face, face.minus_subface)
        check_bound(reference)
    assert not expected


check_dg_interfaces()
