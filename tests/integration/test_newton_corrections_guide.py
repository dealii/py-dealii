"""Verify the standalone guide against uncondensed native assembly."""

from pathlib import Path
import runpy

import numpy as np
import pytest
import ufl

from dealii import assembly

import dealii as d


pytest.importorskip("dealii._native")
GUIDE = (Path(__file__).resolve().parents[2] /
         "examples/guides/newton-corrections/newton_corrections.py")


def test_minimal_surface_newton_corrections(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    actual_solve = d.solve
    increments = []

    def record_increment(system, correction, **options):
        assert options["solver"] == "cg"
        assert options["preconditioner"] == "ssor"
        report = actual_solve(system, correction, **options)
        assert report.converged
        increments.append(correction.snapshot()[1].copy())
        return report

    monkeypatch.setattr(d, "solve", record_increment)
    guide = runpy.run_path(str(GUIDE))
    u, R, J = (guide[name] for name in ("u", "R", "J"))
    quadrature = guide["rule"]
    initial = assembly.apply_constraints(guide["state_constraints"], np.zeros(guide["V"].n_dofs))
    final = u.snapshot()[1].copy()
    constraints = guide["correction_constraints"]
    boundary = np.array([constraints.is_constrained(i) for i in range(len(initial))])
    assert np.any(boundary) and np.any(~boundary)
    assert np.max(np.abs(initial[boundary])) > 0.1

    # Compare the first guide correction with a separate dense solve of the
    # free block of uncondensed deal.II matrix and vector assembly.
    u.assign(initial)
    raw_rhs = d.assemble(R, quadrature=quadrature)
    raw_tangent = d.assemble(J, quadrature=quadrature)
    free = np.flatnonzero(~boundary)
    matrix = np.array([[raw_tangent.el(int(i), int(j)) for j in free] for i in free])
    reference = np.linalg.solve(matrix, -raw_rhs[free])
    np.testing.assert_allclose(increments[0][free], reference, rtol=0, atol=1e-12)

    np.testing.assert_array_equal(np.array(increments)[:, boundary], 0.0)
    np.testing.assert_array_equal(final[boundary], initial[boundary])
    np.testing.assert_allclose(
        final, initial + guide["damping"] * np.sum(increments, axis=0), rtol=0, atol=1e-14,
    )
    assert R.coefficients()[0] is u

    history = np.array(guide["residual_history"])
    assert len(history) == len(increments) + 1
    assert len(increments) == guide["max_updates"]
    assert np.all(np.isfinite(history))
    assert np.all(np.diff(history) < 0)
    assert history[-1] > guide["tolerance"]
    np.testing.assert_allclose(history[0], np.linalg.norm(raw_rhs[free]), rtol=0, atol=1e-13)
    initial_residual = assembly.assemble_residual(R, constraints, quadrature=quadrature)
    u.assign(final)
    updated = assembly.assemble_residual(R, constraints, quadrature=quadrature)
    np.testing.assert_allclose(np.linalg.norm(updated), history[-1], rtol=0, atol=1e-13)
    assert np.linalg.norm(updated - initial_residual) > 1e-4

    fresh = d.Function(guide["V"])
    fresh.assign(final)
    rebound = assembly.assemble_residual(ufl.replace(R, {u: fresh}), constraints, quadrature=quadrature)
    np.testing.assert_allclose(updated, rebound, rtol=0, atol=1e-13)
