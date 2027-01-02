"""Check acceptance independently, including deliberately unacceptable data."""
import json

import pytest
from hyperelastic import accept, run


def test_exact_equilibrium():
    accept(dict(free_residual=0., stress_residual=0., boundary_mismatch=0.,
                refined_residual=0., energy_quadrature_difference=0.,
                jacobian_solution_difference=0., stress_variation_difference=0.))


@pytest.mark.parametrize("metric", ["free_residual", "stress_residual", "boundary_mismatch",
                                  "refined_residual", "energy_quadrature_difference",
                                  "jacobian_solution_difference", "stress_variation_difference"])
@pytest.mark.parametrize("bad", [1., float("nan"), float("inf")])
def test_rejects_bad_metric(metric, bad):
    metrics = dict(free_residual=0., stress_residual=0., boundary_mismatch=0.,
                   refined_residual=0., energy_quadrature_difference=0.,
                   jacobian_solution_difference=0., stress_variation_difference=0.)
    metrics[metric] = bad
    with pytest.raises(AssertionError):
        accept(metrics)


def test_reassembled_stress_detects_perturbed_equilibrium(tmp_path):
    """Use actual native assembly, without trusting the solver convergence flag."""
    import dealii as d
    from dealii import assembly
    import numpy as np
    from hyperelastic import problem

    u, _, R, _, stress_R, bcs = problem(3, 1)
    opts = dict(cache_dir=tmp_path, quadrature=d.QGauss(6))
    d.solve(R == 0, u, bcs=bcs, atol=1e-11, rtol=1e-10, **opts)
    constraints = assembly.prepare_constraints(u.function_space, bcs)
    residual = assembly.assemble_residual(stress_R, constraints, **opts)
    assert np.linalg.norm(residual) < 1e-9
    values = u.snapshot()[1].copy()
    free = next(i for i in range(len(values)) if not constraints.is_constrained(i))
    values[free] += 1e-3
    u.assign(values)
    # Boundary values remain exact while equilibrium is deliberately broken.
    np.testing.assert_array_equal(assembly.apply_constraints(constraints, values), values)
    assert np.linalg.norm(assembly.assemble_residual(stress_R, constraints, **opts)) > 1e-5


def test_verification_report_exports_nested_linear_diagnostics(tmp_path):
    result = json.loads(json.dumps(run(cells=4, degree=2, cache_dir=tmp_path)))
    for case in result["runs"].values():
        report = case["report"]
        assert report["converged"]
        assert len(report["linear_reports"]) == report["linear_solves"] > 0
        for linear in report["linear_reports"]:
            assert linear["converged"]
            assert linear["termination_reason"] == "solved"
            assert linear["algebraic_residual_norm"] is not None
