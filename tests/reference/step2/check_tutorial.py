"""Compare the executed Step-2 script against native deal.II on the same mesh."""

from contextlib import chdir
from importlib.util import find_spec
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np


TUTORIAL = Path(__file__).resolve().parents[3] / "examples" / "step2" / "step2.py"
# Q1 maps the same vertices in each run, so allow only floating-point roundoff.
POINT_ATOL = 2e-14


def snapshot(handler):
    import matplotlib.pyplot as plt

    import dealii as d

    points = d.DoFTools.map_dofs_to_support_points(handler)
    couplings = set()
    for cell in handler.active_cells():
        indices = cell.dof_indices.tolist()
        couplings.update((i, j) for i in indices for j in indices)

    dynamic = d.DynamicSparsityPattern(handler.n_dofs(), handler.n_dofs())
    d.DoFTools.make_sparsity_pattern(handler, dynamic)
    pattern = d.SparsityPattern()
    pattern.copy_from(dynamic)

    # The labeling exercise is independent of the published sparsity diagram.
    ax = handler.plot()
    try:
        assert [int(label.get_text()) for label in ax.texts] == list(range(handler.n_dofs()))
        np.testing.assert_allclose([label.get_position() for label in ax.texts],
                                   points, rtol=0, atol=POINT_ATOL)
    finally:
        plt.close(ax.figure)

    return points, couplings, pattern


def check_snapshot(trace, points, couplings, *patterns):
    dofs, nnz, bandwidth = map(int, next(trace).split())
    expected_points = [tuple(map(float, next(trace).split())) for _ in range(dofs)]
    expected_pairs = {tuple(map(int, next(trace).split())) for _ in range(nnz)}
    np.testing.assert_allclose(points, expected_points, atol=POINT_ATOL, rtol=0)
    assert couplings == expected_pairs
    for pattern in patterns:
        assert pattern.shape == (dofs, dofs)
        assert pattern.n_nonzero_elements() == len(expected_pairs) == nnz
        assert pattern.bandwidth() == bandwidth
        assert all(pattern.exists(i, j) for i, j in expected_pairs)
    print(f"Native structure agrees: {dofs} DoFs, {nnz} entries, bandwidth {bandwidth}.")


def check(reference):
    import matplotlib.pyplot as plt

    import dealii as d

    trace = iter(subprocess.check_output([reference], text=True).splitlines())
    expected_cells = list(map(int, next(trace).split()))
    refine = d.Triangulation.execute_coarsening_and_refinement
    renumber = d.DoFRenumbering.Cuthill_McKee
    active_cells = []
    layouts = []
    permutations = []

    def record_refinement(tria):
        if not active_cells:
            active_cells.append(tria.n_active_cells())
        refine(tria)
        active_cells.append(tria.n_active_cells())

    def record_renumbering(handler):
        case = unittest.TestCase()
        layouts.append(snapshot(handler))

        tria = handler.triangulation
        fe = handler.finite_element
        old_space = d.FunctionSpace(tria, fe, handler)
        old_field = d.Function(old_space)
        old_field.assign(layouts[0][0][:, 0].copy())
        _, old_values = old_field.snapshot()
        old_assembler = d.SystemAssembler(old_space)

        permutation = renumber(handler)
        permutations.append(permutation)
        for read in (lambda: old_space.n_dofs, old_field.snapshot, old_assembler.finalize):
            with case.assertRaisesRegex(ValueError, "stale"):
                read()

        layouts.append(snapshot(handler))
        new_space = d.FunctionSpace(tria, fe, handler)
        new_field = d.Function(new_space)
        new_values = np.empty_like(old_values)
        new_values[permutation] = old_values
        new_field.assign(new_values)
        np.testing.assert_allclose(new_field.snapshot()[1], layouts[1][0][:, 0],
                                   atol=POINT_ATOL, rtol=0)
        system = d.SystemAssembler(new_space).finalize()
        assert system.matrix.shape == (new_space.n_dofs, new_space.n_dofs)
        assert any(system.constraints.is_constrained(i) for i in range(new_space.n_dofs))
        return permutation

    try:
        with tempfile.TemporaryDirectory() as work, chdir(work):
            with (
                patch.object(d.Triangulation, "execute_coarsening_and_refinement", record_refinement),
                patch.object(d.DoFRenumbering, "Cuthill_McKee", staticmethod(record_renumbering)),
            ):
                lesson = runpy.run_path(str(TUTORIAL), run_name="__main__")
            figures = [plt.figure(number) for number in plt.get_fignums()]
            assert [len(figure.axes) for figure in figures] == [1, 2]
            for figure in figures:
                figure.canvas.draw()
    finally:
        plt.close("all")

    assert active_cells == expected_cells
    (points0, pairs0, explicit0), (points1, pairs1, explicit1) = layouts
    before, after = lesson["before"], lesson["after"]
    check_snapshot(trace, points0, pairs0, before, explicit0)
    check_snapshot(trace, points1, pairs1, after, explicit1)
    assert next(trace, None) is None

    (permutation,) = permutations
    np.testing.assert_array_equal(np.sort(permutation), np.arange(len(points0)))
    np.testing.assert_allclose(points1[permutation], points0, atol=POINT_ATOL, rtol=0)
    assert {(int(permutation[i]), int(permutation[j])) for i, j in pairs0} == pairs1
    if find_spec("scipy") is not None:
        from scipy.sparse import csr_array

        matrix0, matrix1 = before.to_csr(), after.to_csr()
        assert isinstance(matrix0, csr_array) and matrix0.dtype == np.bool_
        assert (matrix1[permutation, :][:, permutation] != matrix0).nnz == 0
        fig, ax = plt.subplots()
        try:
            markers = ax.spy(matrix1, markersize=2)
            assert len(markers.get_xdata()) == after.n_nonzero_elements()
        finally:
            plt.close(fig)


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    check(sys.argv[1])
