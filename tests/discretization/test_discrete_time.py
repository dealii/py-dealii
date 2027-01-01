"""Use the actual native time step in a variable-step motion update."""

import math

import pytest

import dealii as d

pytest.importorskip("dealii._native")


def test_variable_step_updates_use_the_actual_dt_and_stop_exactly():
    time = d.DiscreteTime(0., 1.)
    assert time.at_start and time.is_at_start()
    assert time.dt == time.get_next_step_size() == 0.
    assert time.previous_dt == time.get_previous_step_size() == 0.
    with pytest.raises(RuntimeError, match="positive next time step"):
        time.advance_time()

    position = 0.
    for number, (requested, speed) in enumerate(((0.2, 2.), (0.3, -1.), (0.49, 0.5)), 1):
        start = time.current
        time.dt = requested
        actual = time.dt
        position += speed * actual
        time.advance_time()
        assert time.previous == time.get_previous_time() == start
        assert time.previous_dt == time.get_previous_step_size() == actual
        assert time.current == time.get_current_time() == start + actual
        assert time.step == time.get_step_number() == number
    assert time.current == time.end == time.get_end_time() == 1.
    assert time.next == time.get_next_time() == time.end
    assert time.previous_dt == 0.5
    assert time.dt == 0.
    assert time.at_end and time.is_at_end()
    assert position == pytest.approx(0.35)
    with pytest.raises(RuntimeError, match="end time"):
        time.advance_time()
    time.dt = 0.2
    assert time.dt == 0.
    time.restart()
    assert time.start == time.get_start_time() == time.current == time.previous == 0.
    assert time.dt == 0. and time.step == 0


def test_exact_and_desired_setters_and_restart_use_native_semantics():
    time = d.DiscreteTime(start_time=2., end_time=3., desired_start_step_size=0.25)
    assert time.dt == 0.25
    with pytest.raises(ValueError, match="cannot exceed"):
        time.set_next_step_size(1.1)
    assert time.dt == 0.25
    time.set_next_step_size(0.98)
    assert time.next == pytest.approx(2.98)
    time.set_desired_next_step_size(0.98)
    assert time.next == 3.
    time.advance_time()
    time.restart()
    assert time.at_start and not time.at_end
    assert time.current == time.previous == 2.
    assert time.previous_dt == 0. and time.dt == 0.25
    assert time.next == 2.25


@pytest.mark.parametrize("invalid", [0., -1., math.inf, -math.inf, math.nan])
def test_updates_reject_invalid_steps_without_mutating_the_clock(invalid):
    time = d.DiscreteTime(0., 1., 0.25)
    for method in (time.set_next_step_size, time.set_desired_next_step_size):
        with pytest.raises(ValueError, match="positive and finite"):
            method(invalid)
        assert time.dt == 0.25 and time.step == 0
    with pytest.raises(ValueError, match="positive and finite"):
        time.dt = invalid
    assert time.dt == 0.25


@pytest.mark.parametrize("start,end,step", [
    (1., 0., 0.), (0., math.inf, 0.), (math.nan, 0., 0.), (0., 1., -0.5), (0., 1., math.inf),
])
def test_constructor_validates_before_native_assertions(start, end, step):
    with pytest.raises(ValueError):
        d.DiscreteTime(start, end, step)


def test_dimension_independent_identity_empty_interval_and_unrepresentable_step():
    for pair in ((1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3)):
        assert d.Dimensions(*pair).DiscreteTime is d.DiscreteTime
    empty = d.DiscreteTime(2., 2., 1.)
    assert empty.at_start and empty.at_end
    assert empty.next == empty.current == empty.end
    assert empty.dt == 0.
    start = float(2**53)
    time = d.DiscreteTime(start, start + 8., 2.)
    for method in (time.set_next_step_size, time.set_desired_next_step_size):
        with pytest.raises(ValueError, match="too small"):
            method(0.25)
        assert time.dt == 2.
