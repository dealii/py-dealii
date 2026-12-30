"""Compare native norm bindings with independent C++ FEValues calculations."""

import subprocess
import sys

import numpy as np

import _native as native


cases = iter(subprocess.check_output([sys.argv[1]], text=True).splitlines())
norms = ("L2_norm", "H1_norm", "H1_seminorm", "Linfty_norm")
for _ in range(4):
    degree, mapped, count = map(int, next(cases).split())
    values = np.fromstring(next(cases), sep=" ")
    cell_errors = {}
    for _ in range(count):
        cell_id, *errors = next(cases).split()
        cell_errors[cell_id] = [float(error) for error in errors]
    global_errors = np.fromstring(next(cases), sep=" ")

    tria = native.Triangulation()
    if mapped:
        tria.hyper_ball((0.4, -0.6), 1.3)
        assert not tria.has_affine_cells()
        base = native._QuadratureRule.named(native._QuadratureKind.QTrapezoid, 0)
        rule = native._QuadratureRule.iterated(base, 3)
    else:
        tria.subdivided_hyper_rectangle([2, 2], (-1., -1.), (1., 1.), colorize=True)
        next(iter(tria.active_cells())).set_refine_flag()
        tria.execute_coarsening_and_refinement()
        rule = native._QuadratureRule.explicit_rule(
            np.array([[1., 0.8], [0.1, 0.2], [0.7, 0.4]]), np.array([0.6, 0.5, -0.1])
        )
    layout = native.DoFHandler(tria)
    layout.distribute_dofs(native.FE_Q(degree))
    cells = list(layout.active_cells())
    assert {cell.id for cell in cells} == set(cell_errors)
    if not mapped:
        assert [cell.id for cell in cells] != sorted(cell_errors)

    requests = []

    def exact(points, operation):
        requests.append(operation)
        assert not points.flags.writeable
        x, y = points.T
        if operation == "gradient":
            return np.column_stack((1.4 * x + 0.4 * y, 0.4 * x + 0.4 * y))
        assert operation == "value"
        return 1.5 + 0.7 * x * x + 0.4 * x * y + 0.2 * y * y

    for i, norm in enumerate(norms):
        requests.clear()
        errors = native._integrate_difference(
            layout, native.MappingQ1(), rule, norm, values,
            tria.generation, layout.layout_generation, exact,
        )
        operations = ("gradient",) if norm == "H1_seminorm" else ("value",)
        if norm == "H1_norm":
            operations += ("gradient",)
        assert requests == list(operations) * count
        np.testing.assert_allclose(
            [errors.get(errors.index(cell)) for cell in cells],
            [cell_errors[cell.id][i] for cell in cells], atol=2e-13, rtol=2e-13,
        )
        np.testing.assert_allclose(
            native._compute_global_error(tria, errors, norm), global_errors[i],
            atol=2e-13, rtol=2e-13,
        )

    requests.clear()
    batched = native._error_norms(
        layout, native.MappingQ1(), rule, norms, values,
        tria.generation, layout.layout_generation, exact,
    )
    assert requests == ["value", "gradient"] * count
    np.testing.assert_allclose(batched, global_errors, atol=2e-13, rtol=2e-13)
assert next(cases, None) is None
