"""Exercise the published Step-9 solver, weak inflow terms and saved plot."""

from math import pi
from pathlib import Path
import runpy

import dealii as d
import numpy as np
import pytest
import ufl


SOURCE = Path(__file__).resolve().parents[2] / "examples/step9/step9.py"


@pytest.fixture(scope="module")
def chapter(tmp_path_factory):
    cache = tmp_path_factory.mktemp("step9-kernels")
    sizes, reports, plots = [], [], []
    original_solve, original_plot = d.solve, d.Function.plot

    def observe_solve(equation, field, **options):
        space = field.function_space
        sizes.append((space.triangulation.n_active_cells(), space.n_dofs))
        assert options["backend"] == "gmres" and options["preconditioner"] == "jacobi"
        assert options["rtol"] == 1e-10 and options["atol"] == 0.
        assert "bcs" not in options
        result = original_solve(equation, field, cache_dir=cache, **options)
        reports.append(result)
        return result

    def observe_plot(field, **options):
        result = original_plot(field, **options)
        plots.append(result.size)
        return result

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(d, "solve", observe_solve)
        patch.setattr(d.Function, "plot", observe_plot)
        lesson = runpy.run_path(str(SOURCE))
    return lesson, sizes, reports, plots


def test_step9_lesson_runs_three_solves_and_plots_final_field(chapter):
    lesson, sizes, reports, plots = chapter
    assert sizes[0] == (64, 1681)
    assert len(sizes) == len(reports) == 3
    assert [count for count, _ in sizes] == sorted({count for count, _ in sizes})
    assert all(report.converged and report.free_residual_norm <= report.residual_tolerance
               for report in reports)
    field = lesson["solution"]
    values = field.snapshot()[1]
    assert values.shape == (sizes[-1][1],)
    assert np.isfinite(values).all() and np.ptp(values) > 1.
    assert len(plots) == 1 and min(plots[0]) > 200


def test_step9_inflow_and_streamline_weights_belong_to_their_integrals(chapter, tmp_path):
    forms = chapter[0]["advection_forms"]
    tria = d.Triangulation()
    d.GridGenerator.hyper_cube(tria, -1., 1., colorize=True)
    tria.refine_global(3)
    space = d.FunctionSpace(tria, "Q", 5)
    rule = d.QGauss(6)
    opts = dict(cache_dir=tmp_path, quadrature=rule)
    a, L = forms(space)

    def integral(form, entity):
        return next(term for term in form.integrals() if term.integral_type() == entity)

    ones = np.ones(space.n_dofs)
    probe = np.sin(np.arange(space.n_dofs) * 0.017)
    for boundary_id, expected in enumerate((4., 0., 2., 0.)):
        boundary_a = ufl.Form([integral(a, "exterior_facet").reconstruct(subdomain_id=boundary_id)])
        boundary_L = ufl.Form([integral(L, "exterior_facet").reconstruct(subdomain_id=boundary_id)])
        matrix = d.assemble(boundary_a, **opts)
        vector = d.assemble(boundary_L, **opts)
        assert (matrix @ ones).sum() == pytest.approx(expected, rel=0, abs=1e-12)
        if expected == 0.:
            np.testing.assert_array_equal(matrix @ probe, 0.)
            np.testing.assert_array_equal(vector, 0.)
        else:
            assert np.linalg.norm(vector) > 1e-4

    u, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    x, y = ufl.SpatialCoordinate(tria)
    beta = ufl.as_vector((2., 1. + 0.8 * ufl.sin(8. * pi * x)))
    f = ufl.conditional(ufl.lt((x + 0.75)**2 + (y + 0.75)**2, 0.1**2), 10., 0.)
    baseline_a = d.assemble(v * ufl.dot(beta, ufl.grad(u)) * ufl.dx, **opts)
    baseline_L = d.assemble(v * f * ufl.dx, **opts)
    volume_a = d.assemble(ufl.Form([integral(a, "cell")]), **opts)
    volume_L = d.assemble(ufl.Form([integral(L, "cell")]), **opts)
    assert np.linalg.norm(volume_a @ probe - baseline_a @ probe) > 1e-2
    assert np.linalg.norm(volume_L - baseline_L) > 1e-2
