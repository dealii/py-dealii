"""Check the downloadable surface and WorkStream lessons against analytic fields."""

from pathlib import Path
import runpy
import shutil

import numpy as np
import pytest

import dealii as d


NATIVE = Path(__file__).resolve().parents[2] / "examples" / "native"
pytest.importorskip("dealii._native")


def run_lesson(slug, filename, tmp_path, monkeypatch):
    staged = shutil.copyfile(NATIVE / slug / filename, tmp_path / filename)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    return runpy.run_path(str(staged), run_name="__main__")


def test_tilted_surface_lesson(tmp_path, monkeypatch):
    lesson = run_lesson("tilted-surface", "tilted_surface.py", tmp_path, monkeypatch)
    patch = lesson["patch"]
    assert (patch.dim, patch.spacedim, patch.n_active_cells()) == (2, 3, 4)
    assert lesson["report"].converged
    assert lesson["area"] == pytest.approx(np.sqrt(2.), rel=0., abs=1e-13)
    points = lesson["points"]
    assert points.shape == (9, 3)
    np.testing.assert_array_equal(points[:, 0], points[:, 2])
    np.testing.assert_allclose(lesson["solution"].snapshot()[1], 1 + points[:, 0] + points[:, 1],
                               rtol=0., atol=1e-12)


def test_workstream_mixed_boundary_lesson(tmp_path, monkeypatch):
    calls = []
    assemble_workstream = d.LocalAssembler.assemble_workstream

    def observe(assembler, constraints, **kwargs):
        calls.append(constraints)
        return assemble_workstream(assembler, constraints, **kwargs)

    monkeypatch.setattr(d.LocalAssembler, "assemble_workstream", observe)
    lesson = run_lesson(
        "workstream-mixed-boundary", "workstream_mixed_boundary.py", tmp_path, monkeypatch,
    )
    assert calls == [lesson["constraints"]]
    assert lesson["mesh"].n_active_cells() == 7
    assert lesson["report"].converged
    points = d.DoFTools.map_dofs_to_support_points(lesson["V"].dof_handler)
    assert any(lesson["constraints"].is_constrained(int(index))
               for index in np.flatnonzero((points[:, 0] > 0) & (points[:, 0] < 1)
                                           & (points[:, 1] > 0) & (points[:, 1] < 1)))
    # Allow for the iterative solve using the default CG tolerance.
    np.testing.assert_allclose(lesson["values"], points[:, 0], rtol=0., atol=2e-7)
    np.testing.assert_array_equal(lesson["values"][points[:, 0] == 0], 0.)
