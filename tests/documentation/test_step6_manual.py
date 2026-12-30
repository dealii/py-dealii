"""Run the Step-6 manual exercises with the installed runtime."""

from pathlib import Path

import numpy as np


def run_exercise(monkeypatch, cell_id):
    examples = Path(__file__).resolve().parents[2] / "examples" / "step6"
    source = examples / "step6.py"
    text = source.read_text(encoding="utf-8")
    cell = text.split(f'# %% [markdown] id="{cell_id}"\n', 1)[1]
    cell = cell.split("# %%", 1)[0]
    listing = cell.split("# ```python\n", 1)[1].split("# ```", 1)[0]
    snippet = "\n".join(line.removeprefix("# ").removeprefix("#") for line in listing.splitlines())
    monkeypatch.syspath_prepend(str(examples))
    namespace = {}
    exec(compile(snippet, f"{source}:{cell_id}", "exec"), namespace)
    return namespace


def test_local_tensor_exercise(monkeypatch):
    namespace = run_exercise(monkeypatch, "local-tensor-exercise")

    from step6 import assemble_step6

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
