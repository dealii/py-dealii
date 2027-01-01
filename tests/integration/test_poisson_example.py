"""Run the standalone Poisson convergence example against installed packages."""

import json
from pathlib import Path
import subprocess
import sys
from textwrap import indent

import pytest

pytest.importorskip("dealii._native")


def test_installed_poisson_example(tmp_path):
    example = Path(__file__).resolve().parents[2] / "examples/poisson/poisson.py"
    output = tmp_path / "poisson.json"
    run = subprocess.run(
        [sys.executable, str(example), "--cells", "8", "16", "32", "--quadrature", "4",
         "--json", str(output)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    result = json.loads(output.read_text())
    assert result["solve_quadrature"] == 4
    assert len(result["api_checks"]["affine_patches"]) == 4
    rows = result["results"]
    assert {(row["mesh"], row["degree"], row["n"]) for row in rows} == {
        (mesh, degree, n)
        for mesh in ("triangle", "quadrilateral")
        for degree in (1, 2)
        for n in (8, 16, 32)
    }
    assert len(rows) == 15
    assert [(row["mesh"], row["degree"], row["n"]) for row in rows
            if row["problem"] == "sine"] == [("quadrilateral", 2, n) for n in (8, 16, 32)]
    for row in rows:
        degree = row["degree"]
        assert row["dofs"] == (row["n"] * degree + 1)**2
        assert row["residual"] < 1e-9 and row["boundary_error"] < 1e-12
        if (row["mesh"], degree, row["problem"]) == ("quadrilateral", 2, "polynomial"):
            assert row["l2"] < 2e-13 and row["h1_seminorm"] < 2e-12
            assert row["l2_rate"] is None and row["h1_rate"] is None
        elif row["n"] != 8:
            assert row["l2_rate"] == pytest.approx(degree + 1, abs=0.2)
            assert row["h1_rate"] == pytest.approx(degree, abs=0.2)


@pytest.mark.parametrize("with_preview", [False, True], ids=["solve", "preview"])
def test_migration_guide(tmp_path, with_preview):
    guide = Path(__file__).resolve().parents[2] / "docs/tutorials/poisson.md"
    migration = guide.read_text().split("## Migrate a Poisson solve to Triangulation", 1)[1]
    if with_preview:
        image = pytest.importorskip("PIL.Image")
        pytest.importorskip("pyvista")
    else:
        migration = migration.split("## Preview the computed field", 1)[0]
    examples = [block.split("```", 1)[0] for block in migration.split("```python\n")[1:]]
    verification = """
import dealii as d
import numpy as np
from unittest.mock import patch

solve = d.solve
checked_cells = []

def verify_solve(equation, uh, **kwargs):
    report = solve(equation, uh, **kwargs)
    assert report.converged
    assert uh.snapshot()[1].max() > 0

    space = uh.function_space
    tria = space.triangulation
    rule = kwargs["quadrature"]
    implicit = d.assemble(equation.lhs, quadrature=rule)
    explicit = d.assemble(equation.lhs, mapping=tria.get_default_mapping(), quadrature=rule)
    direction = np.linspace(-1, 1, space.n_dofs)
    np.testing.assert_allclose(implicit.vmult(direction), explicit.vmult(direction), atol=2e-13)
    checked_cells.append(str(tria.ufl_domain().ufl_cell()))
    return report
"""
    code = "\n".join([
        verification,
        'with patch.object(d, "solve", verify_solve):',
        indent(examples[0], "    "),
        'assert checked_cells == ["triangle", "quadrilateral"]',
        *examples[1:],
        "assert report.converged",
    ])
    run = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    if with_preview:
        with image.open(tmp_path / "poisson-warped.png") as preview:
            assert preview.format == "PNG"
            assert any(low < high for low, high in preview.convert("RGB").getextrema())
