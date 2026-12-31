"""Verify the published native adaptive Poisson lesson with the installed runtime."""

from pathlib import Path
import runpy

import numpy as np
import pytest

import dealii as d

pytest.importorskip("dealii._native")


LESSON = (Path(__file__).resolve().parents[2]
          / "examples/native/adaptive-poisson/adaptive_poisson.py")


def test_native_adaptive_poisson(monkeypatch, capsys):
    pytest.importorskip("pyvista")
    solve = d.solve
    refine = d.Triangulation.execute_coarsening_and_refinement
    solves = []
    mesh_changes = []
    handlers = []
    warm_solves = []

    def observe_solve(equation, field, *args, **kwargs):
        space = field.function_space
        handler = space.dof_handler
        if kwargs.get("initial_guess") == "current":
            assert handler is handlers[0]
            boundaries = d.VectorTools.interpolate_boundary_values(handler, 0, 0.0)
            _, transferred = field.snapshot()
            assert np.isfinite(transferred).all() and np.linalg.norm(transferred) > 0
            np.testing.assert_array_equal(transferred[list(boundaries)], 0.0)
            warm_solves.append(len(solves))
        handlers.append(handler)
        report = solve(equation, field, *args, **kwargs)
        mesh = space.triangulation
        _, values = field.snapshot()
        assert report.converged
        assert np.isfinite(values).all() and np.linalg.norm(values) > 0
        boundary = d.VectorTools.interpolate_boundary_values(space.dof_handler, 0, 0.0)
        assert boundary
        np.testing.assert_array_equal(values[list(boundary)], 0.0)
        if not solves:
            # Independent Step-6 C++ oracle at the first common grid, deal.II 9.8.0
            # and 9.9.0-pre. Use locations so a changed DoF order does not affect parity.
            coordinates = np.array([[0, 0], [0.2928932188134525, 0],
                                    [0.4696699141100893, 0], [0.823223304703363, 0]])
            expected = [0.13841831734146065, 0.1370788330051736,
                        0.13586516359208342, 0.05907194556581361]
            points = d.DoFTools.map_dofs_to_support_points(space.dof_handler)
            indices = np.linalg.norm(points[None, :, :] - coordinates[:, None, :], axis=2).argmin(axis=1)
            np.testing.assert_allclose(points[indices], coordinates, rtol=0, atol=1e-14)
            np.testing.assert_allclose(values[indices], expected, rtol=2e-6, atol=1e-10)
        solves.append(mesh.n_active_cells())
        return report

    def observe_refine(mesh):
        mesh_changes.append(mesh.n_active_cells())
        return refine(mesh)

    monkeypatch.setattr(d, "solve", observe_solve)
    monkeypatch.setattr(d.Triangulation, "execute_coarsening_and_refinement", observe_refine)
    lesson = runpy.run_path(str(LESSON), run_name="__main__")

    assert len(solves) == 8
    assert warm_solves == [1]
    assert f"CG iterations from the transferred field: {lesson['warm_iterations']}." in capsys.readouterr().out
    # refine_global calls native code directly; the seven explicit changes are observed here.
    assert mesh_changes == solves[:-1]
    assert solves == sorted(set(solves))
    mesh, field = lesson["tria"], lesson["u"]
    assert mesh.n_active_cells() == solves[-1]
    assert len({cell.level for cell in mesh.active_cells()}) > 1
    assert field.function_space.triangulation is mesh
