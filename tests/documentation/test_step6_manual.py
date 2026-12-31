"""Run the Step-6 manual exercises with the installed runtime."""

import hashlib
import json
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


def test_step6_publication_rejects_missing_inline_figure(tmp_path):
    import nbformat
    import pytest

    from scripts.generate_notebooks import stage
    from scripts.tutorial_catalog import example_files, local_options, notebook_options

    root = Path(__file__).resolve().parents[2]
    directory = "examples/step6"
    source = f"{directory}/step6.py"
    files = example_files(root)
    options = local_options(directory, files, lambda path: (root / path).read_bytes())
    # Runtime CI has the lesson and its options, but no site-wide catalog.
    entry = {
        "collection": "tutorial", "id": "step-6", "slug": "step-6",
        "status": "published", "python": source,
        "upstream": {
            "documentation": "https://dealii.org/9.8.0/doxygen/deal.II/step_6.html",
            "source": "https://github.com/dealii/dealii/tree/v9.8.0/examples/step-6",
        },
        **notebook_options(source, directory, options, files),
    }
    assert not stage([entry], tmp_path, root, check=False, all_entries=False, execute=True)
    assert not stage([entry], tmp_path, root, check=True, all_entries=False, execute=True)

    bundle = tmp_path / "tutorial" / "step-6"
    saved = bundle / "step6.ipynb"
    notebook = nbformat.read(saved, as_version=4)
    figure = next(cell for cell in notebook.cells if cell.id == "solution-and-indicator")
    assert any("image/png" in output.get("data", {}) for output in figure.outputs)
    figure.outputs = []
    nbformat.write(notebook, saved)

    # Keep the digest valid so the publication check reaches output validation.
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["notebook"]["sha256"] = hashlib.sha256(saved.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    before = saved.read_bytes(), manifest_path.read_bytes()

    with pytest.raises(ValueError, match="cell solution-and-indicator: missing expected image output"):
        stage([entry], tmp_path, root, check=True, all_entries=False, execute=True)
    assert (saved.read_bytes(), manifest_path.read_bytes()) == before
