"""Run the Step-6 manual exercises with the installed runtime."""

from pathlib import Path

import numpy as np


def run_exercise(monkeypatch, cell_id):
    import runpy

    reference = Path(__file__).resolve().parents[1] / "reference" / "step6"
    monkeypatch.syspath_prepend(str(reference))
    return runpy.run_path(str(reference / f"{cell_id}.py"))


def test_local_tensor_exercise(monkeypatch):
    namespace = run_exercise(monkeypatch, "local-tensor-exercise")

    from python_reference import assemble_step6

    space = namespace["space"]
    mapping = namespace["mapping"]
    rule = namespace["d"].QGauss(3)
    edited = namespace["edited"]
    baseline = assemble_step6("loops", space, mapping, rule)

    probe = np.linspace(-1, 1, space.n_dofs).tolist()
    np.testing.assert_array_equal(edited.matrix.vmult(probe), baseline.matrix.vmult(probe))

    # The RHS increment is the first cell's original load on free DoFs.
    cell = next(iter(space.active_cells()))
    _, local_rhs = namespace["integrate"](cell)
    expected = np.zeros(space.n_dofs)
    for index, value in zip(cell.dof_indices, local_rhs, strict=True):
        if not baseline.constraints.is_constrained(int(index)):
            expected[index] = value
    assert np.count_nonzero(expected)
    free = [not baseline.constraints.is_constrained(i) for i in range(space.n_dofs)]
    np.testing.assert_allclose((edited.rhs - baseline.rhs)[free], expected[free], rtol=1e-14)


def test_lifting_exercise(monkeypatch):
    result = run_exercise(monkeypatch, "lifting-exercise")
    zero, unit = result["zero_system"], result["unit_system"]
    free = [not zero.constraints.is_constrained(i) for i in range(len(zero.rhs))]
    assert np.linalg.norm((unit.rhs - zero.rhs)[free]) > 0
    np.testing.assert_allclose(result["unit_values"] - result["zero_values"], 1.0,
                               rtol=0.0, atol=1e-10)


def test_published_step6_lesson_and_native_vtu(tmp_path, monkeypatch):
    import runpy
    import pytest

    plt = pytest.importorskip("matplotlib.pyplot")
    monkeypatch.setattr(plt, "show", lambda: plt.close("all"))
    root = Path(__file__).resolve().parents[2]
    lesson = runpy.run_path(str(root / "examples/step6/step6.py"))
    assert lesson["mesh"].n_active_cells() == 71
    assert lesson["V"].n_dofs == 325
    solution = lesson["solution"]
    assert np.isfinite(solution.snapshot()[1]).all()
    assert np.linalg.norm(solution.snapshot()[1]) > 0

    pv = pytest.importorskip("pyvista")
    reference = runpy.run_path(str(root / "tests/reference/step6/python_reference.py"))
    indicator = lesson["d"].KellyErrorEstimator.estimate(
        solution, mapping=lesson["mapping"], quadrature=lesson["rule"],
    )
    grid, _ = reference["save_cycle"](
        solution, indicator, lesson["mapping"], tmp_path / "adapted.vtu", pv,
    )
    with pytest.raises(AssertionError):
        reference["check_q2_grid"](grid, 70, pv)
