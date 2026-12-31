"""Compare CellId indicators and marks with standalone deal.II calls."""

import subprocess
import sys

import numpy as np

import _native as native


cases = iter(subprocess.check_output([sys.argv[1]], text=True).splitlines())
for _ in range(10):
    degree, adaptive, jump, points, count = map(int, next(cases).split())
    values = np.fromstring(next(cases), sep=" ")
    expected = {}
    for _ in range(count):
        cell_id, indicator, refine, coarsen = next(cases).split()
        expected[cell_id] = float(indicator), bool(int(refine)), bool(int(coarsen))

    tria = native.Triangulation()
    tria.subdivided_hyper_rectangle([2, 2], (-1., -1.), (1., 1.), colorize=True)
    if adaptive:
        next(iter(tria.active_cells())).set_refine_flag()
        tria.execute_coarsening_and_refinement()
    layout = native.DoFHandler(tria)
    layout.distribute_dofs(native.FE_Q(degree))
    eta = native._estimate_kelly(
        layout, native.MappingQ1(), points, values, layout.layout_generation,
    )
    cells = list(layout.active_cells())
    ids = [cell.id for cell in cells]
    assert set(ids) == set(expected)
    actual = [eta.get(eta.index(cell)) for cell in cells]
    # A couple of native float ulps allow for independent evaluation. For an
    # affine field only the double-precision derivative cancellation remains.
    np.testing.assert_allclose(actual, [expected[key][0] for key in ids], rtol=2e-7, atol=1e-13)
    if jump:
        assert max(actual) > 0.1
        if adaptive:
            assert ids != sorted(ids)
            assert [expected[key][0] for key in sorted(ids)] != [expected[key][0] for key in ids]
        native._mark_cells(tria, eta, False, 0.30, 0.25)
        assert {cell.id: (cell.refine_flag, cell.coarsen_flag) for cell in cells} == {
            key: (refine, coarsen) for key, (_, refine, coarsen) in expected.items()
        }
    else:
        assert max(actual) < 1e-13
for _ in range(24):
    degree, adaptive, zero_second, selector, count = map(int, next(cases).split())
    values = np.fromstring(next(cases), sep=" ")
    expected = {}
    for _ in range(count):
        cell_id, indicator, refine, coarsen = next(cases).split()
        expected[cell_id] = float(indicator), bool(int(refine)), bool(int(coarsen))

    tria = native.Triangulation()
    tria.subdivided_hyper_rectangle([2, 2], (-1., -1.), (1., 1.), colorize=True)
    if adaptive:
        next(iter(tria.active_cells())).set_refine_flag()
        tria.execute_coarsening_and_refinement()
    layout = native.DoFHandler(tria)
    layout.distribute_dofs(native.FESystem(native.FE_Q(degree), 2))
    selection = [] if selector == 0 else [selector == 1, selector == 2]
    eta = native._estimate_kelly(
        layout, native.MappingQ1(), degree + 1, values, layout.layout_generation, selection,
    )
    cells = list(layout.active_cells())
    ids = [cell.id for cell in cells]
    assert set(ids) == set(expected)
    actual = [eta.get(eta.index(cell)) for cell in cells]
    np.testing.assert_allclose(actual, [expected[key][0] for key in ids], rtol=2e-7, atol=1e-13)
    if zero_second and selector == 2:
        assert max(actual) == 0
    else:
        assert max(actual) > 0.01
    native._mark_cells(tria, eta, False, 0.30, 0.03)
    assert {cell.id: (cell.refine_flag, cell.coarsen_flag) for cell in cells} == {
        key: (refine, coarsen) for key, (_, refine, coarsen) in expected.items()
    }

assert next(cases, None) is None
