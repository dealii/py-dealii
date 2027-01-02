"""Public serial timing scopes, reporting, and stream ownership."""

import gc
import io
import math
import weakref

import pytest

import dealii as d


def test_nested_repeated_and_exceptional_sections():
    stream = io.StringIO()
    timer = d.TimerOutput(
        stream=stream,
        output_frequency=d.TimerOutput.OutputFrequency.every_call_and_summary,
        output_type=d.TimerOutput.OutputType.cpu_and_wall_times_grouped,
    )
    with timer.section("outer"):
        with timer.section("inner"):
            pass
    with pytest.raises(LookupError, match="original"):
        with timer.section("inner"):
            raise LookupError("original")
    assert stream.getvalue().count("inner, CPU/wall time:") == 1
    data = timer.summary()
    assert {name: timing["calls"] for name, timing in data.items()} == {"outer": 1, "inner": 2}
    for timing in data.values():
        for key in ("cpu_time", "wall_time"):
            assert math.isfinite(timing[key]) and timing[key] >= 0
    data["inner"]["calls"] = 20
    assert timer.local_summary()["inner"]["calls"] == 2

    before = stream.getvalue()
    timer.disable_output()
    timer.reset()
    assert timer.summary() == {}
    with timer.section("after reset"):
        pass
    assert timer.summary()["after reset"]["calls"] == 1
    assert stream.getvalue() == before
    timer.enable_output()
    timer.summary()
    assert "after reset" in stream.getvalue()


def test_manual_sections_and_no_implicit_output():
    stream = io.StringIO()
    lifetime = weakref.ref(stream)
    timer = d.Dimensions(3).TimerOutput(stream=stream)
    del stream
    assert lifetime() is not None
    with pytest.raises(ValueError, match="printable"):
        timer.enter_subsection("\n")
    timer.enter_subsection("first")
    timer.enter_subsection("second")
    with pytest.raises(ValueError, match="already active"):
        timer.enter_subsection("first")
    with pytest.raises(RuntimeError, match="active"):
        timer.reset()
    with pytest.raises(RuntimeError, match="active"):
        timer.summary()
    timer.leave_subsection("first")
    timer.leave_subsection()
    with pytest.raises(RuntimeError, match="no active"):
        timer.leave_subsection()
    timer.enter_subsection("abandoned")
    retained_stream = lifetime()
    del timer
    gc.collect()
    assert retained_stream.getvalue() == ""


@pytest.mark.parametrize("frequency", list(d.TimerOutput.OutputFrequency))
@pytest.mark.parametrize("display", list(d.TimerOutput.OutputType))
def test_output_modes(frequency, display):
    stream = io.StringIO()
    timer = d.TimerOutput(output_frequency=frequency, output_type=display, stream=stream)
    with timer.section("example"):
        pass
    assert bool(stream.getvalue()) == frequency.name.startswith("every_call")
    before = stream.getvalue()
    assert timer.summary()["example"]["calls"] == 1
    assert (stream.getvalue() != before) == frequency.name.endswith("summary")
