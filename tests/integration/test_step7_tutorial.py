"""Check the compact Helmholtz tutorial against the independent C++ run."""

import json
from pathlib import Path
import runpy

import numpy as np
import pytest

pytest.importorskip("dealii._native")


ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "tests/reference/step7"


@pytest.fixture(scope="module")
def tutorial():
    return runpy.run_path(str(REFERENCE / "python_reference.py"))


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("adaptive", [False, True])
def test_mixed_helmholtz(tutorial, degree, adaptive):
    compare = runpy.run_path(str(REFERENCE / "compare.py"))["compare_study"]
    fixture = json.loads((REFERENCE / "v9.8.0.json").read_text())
    label = f"Q{degree} {'adaptive' if adaptive else 'global'}"
    rows, _ = tutorial["run_study"](degree, adaptive, 6 if adaptive else 3)
    compare(label, rows, fixture["studies"][label], full=False)
    assert rows[-1]["L2"] < rows[0]["L2"] / 50
    assert rows[-1]["H1_seminorm"] < rows[0]["H1_seminorm"]
    for row in rows:
        assert row["field_gap"] < 1e-8
        if adaptive and row["cycle"] in (0, 1):
            # Reversing the flux changes twice the local load. Selecting
            # the other marker drops this same load entirely.
            reversed_gap, marker_gap = row["negative_control_gaps"]
            assert marker_gap > 1e-8
            np.testing.assert_allclose(reversed_gap, 2 * marker_gap, rtol=2e-12)

    table = tutorial["convergence_table"](rows, adaptive)
    if not adaptive:
        final = table.write_text().splitlines()[-1].split()
        for indices, norm in [((4, 5), "L2"), ((7, 8), "H1_seminorm")]:
            factor = rows[-2][norm] / rows[-1][norm]
            measured = [float(final[i]) for i in indices]
            np.testing.assert_allclose(measured, [factor, np.log2(factor)], rtol=0, atol=0.0051)


@pytest.mark.parametrize("marking", ["predicate", "method", "property"])
def test_boundary_tags_survive_parent_coarsening(tutorial, marking):
    tria = tutorial["square"](marking)
    for cell in tria.active_cells():
        cell.set_coarsen_flag()
    tria.execute_coarsening_and_refinement()
    assert tria.n_active_cells() == 16
    tutorial["check_boundary"](tria)
    tria.mark_boundary(tutorial["left_or_bottom"], boundary_id=0)
    with pytest.raises(AssertionError):
        tutorial["check_boundary"](tria)


def test_robin_reference_example():
    reference = (ROOT / "docs/reference/api/assemble-system.md").read_text()
    example = reference.split("```python\n", 1)[1].split("```", 1)[0]
    exec(compile(example, "assemble-system.md", "exec"), {})


def test_published_mixed_boundary_lesson(capsys):
    runpy.run_path(str(ROOT / "examples/step7/step7.py"), run_name="__main__")
    header, *rows = capsys.readouterr().out.splitlines()
    assert "H1 seminorm" in header
    values = np.array([list(map(float, row.split())) for row in rows])
    approved = json.loads((REFERENCE / "v9.8.0.json").read_text())
    reference = approved["studies"]["Q1 global"][:3]
    np.testing.assert_array_equal(values[:, :2], [[row["cells"], row["dofs"]] for row in reference])
    np.testing.assert_allclose(values[:, 2:], [row["errors"][:2] for row in reference],
                               rtol=2e-6, atol=1e-10)
    assert np.all(np.diff(values[:, 2:], axis=0) < 0)
