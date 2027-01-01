"""Verify periodic UFL loads against independent physical-point quadrature."""

import math

import numpy as np
import pytest
import ufl

import dealii as d
from dealii.binding import forms

pytest.importorskip("dealii._native")


PERIOD = .2
TIME_STEP = 1. / 500


def _phase(time):
    cycles = time / PERIOD
    return cycles - math.floor(cycles)


def _symbolic_source(mesh, phase):
    x, y = ufl.SpatialCoordinate(mesh)

    def window(start, end, lower_x, lower_y):
        area = ufl.conditional(ufl.gt(x, lower_x), ufl.conditional(ufl.gt(y, lower_y), 1., 0.), 0.)
        return ufl.conditional(
            ufl.ge(phase, start), ufl.conditional(ufl.le(phase, end), area, 0.), 0.,
        )

    return window(0., .2, .5, -.5) + window(.5, .7, -.5, .5)


def _source_at(points, phase):
    x, y = points.T
    if 0. <= phase <= .2:
        return ((x > .5) & (y > -.5)).astype(float)
    if .5 <= phase <= .7:
        return ((x > -.5) & (y > .5)).astype(float)
    return np.zeros(len(points))


def _manual_load(space, rule, source):
    values = d.FEValues(space, rule)
    result = np.zeros(space.n_dofs)
    for cell in space.active_cells():
        values.reinit(cell)
        local = values.shape_values.T @ (values.JxW * source(values.quadrature_points))
        result[cell.dof_indices] += local
    return result


def _compare_loads(space, rule, cache_dir, monkeypatch):
    mesh = space.triangulation
    old_phase, next_phase = d.Constant(mesh, 0.), d.Constant(mesh, 0.)
    v = ufl.TestFunction(space)
    old = _symbolic_source(mesh, old_phase) * v * ufl.dx
    next_ = _symbolic_source(mesh, next_phase) * v * ufl.dx
    old_bound, next_bound, combined = [
        forms.bind_form(form, cache_dir=cache_dir) for form in (old, next_, .5 * (old + next_))
    ]

    def forbid_recompile(*args, **kwargs):
        pytest.fail("A change of phase must reuse the bound kernel")

    with monkeypatch.context() as patch:
        patch.setattr(forms, "compile_kernel", forbid_recompile)
        for endpoint in (0., .2, .5, .7, 1.):
            for phase in (np.nextafter(endpoint, -np.inf), endpoint, np.nextafter(endpoint, np.inf)):
                next_phase.assign(phase)
                actual = d.assemble(next_bound, quadrature=rule)
                expected = _manual_load(space, rule, lambda points: _source_at(points, phase))
                np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=0.)

        repeated_time = 0.
        for tick in range(1, 151):
            repeated_time += TIME_STEP
            if tick in (1, 19, 20, 21, 49, 50, 69, 70, 99, 100, 120, 150):
                for time in (tick / 500, repeated_time):
                    phase = _phase(time)
                    next_phase.assign(phase)
                    actual = d.assemble(next_bound, quadrature=rule)
                    expected = _manual_load(space, rule, lambda points: _source_at(points, phase))
                    np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=0.)

        old_phase.assign(_phase(.02))
        next_phase.assign(_phase(.11))
        first = d.assemble(old_bound, quadrature=rule)
        second = d.assemble(next_bound, quadrature=rule)
        saved = first.copy()
        assert np.linalg.norm(first - second) > .01
        trapezoid = TIME_STEP / 2. * (first + second)
        np.testing.assert_allclose(
            TIME_STEP * d.assemble(combined, quadrature=rule), trapezoid, atol=1e-15, rtol=0.,
        )
        reference = _manual_load(
            space, rule, lambda points: (_source_at(points, _phase(.02)) + _source_at(points, _phase(.11))) / 2.,
        )
        np.testing.assert_allclose(trapezoid, TIME_STEP * reference, atol=1e-15, rtol=0.)
        old_phase.assign(_phase(.06))
        np.testing.assert_array_equal(first, saved)
    return next_bound


def test_periodic_heat_load_reuses_time_data_and_rebinds_after_adaptation(tmp_path, monkeypatch):
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [4, 4], (-1., -1.), (1., 1.))
    rule = d.QGauss(2)
    space = d.FunctionSpace(mesh, "Q", 1)
    original = _compare_loads(space, rule, tmp_path, monkeypatch)

    repeated = 0.
    for _ in range(20):
        repeated += TIME_STEP
    assert _phase(.04) <= .2 < _phase(repeated)

    next(iter(mesh.active_cells())).set_refine_flag()
    mesh.prepare_coarsening_and_refinement()
    mesh.execute_coarsening_and_refinement()
    assert mesh.n_active_cells() == 19
    with pytest.raises(ValueError, match="stale"):
        d.assemble(original, quadrature=rule)
    refined = d.FunctionSpace(mesh, "Q", 1)
    _compare_loads(refined, rule, tmp_path, monkeypatch)


@pytest.mark.parametrize("phase", [.1, .6])
def test_points_on_spatial_thresholds_receive_no_heat(phase, tmp_path):
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [2, 2], (-1., -1.), (1., 1.))
    space = d.FunctionSpace(mesh, "Q", 1)
    rule = d.QGauss(1)
    value = d.Constant(mesh, phase)
    source = _symbolic_source(mesh, value)
    v = ufl.TestFunction(space)
    actual = d.assemble(source * v * ufl.dx, quadrature=rule, cache_dir=tmp_path)
    manual = _manual_load(space, rule, lambda points: _source_at(points, phase))
    np.testing.assert_array_equal(actual, 0.)
    np.testing.assert_array_equal(manual, 0.)
