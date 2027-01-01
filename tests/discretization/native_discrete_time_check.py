"""Match every exposed clock value to a direct deal.II sequence."""

import subprocess
import sys

import _native


def state(time):
    return (time.start, time.end, time.previous, time.current, time.next, time.previous_dt,
            time.dt, time.step, time.at_start, time.at_end)


time = _native.DiscreteTime(0., 1., 0.25)
actual = [state(time)]
time.advance_time()
actual.append(state(time))
time.set_desired_next_step_size(0.3)
actual.append(state(time))
time.advance_time()
time.set_next_step_size(0.15)
actual.append(state(time))
time.advance_time()
time.set_next_step_size(0.29)
actual.append(state(time))
time.dt = 0.29
actual.append(state(time))
time.advance_time()
actual.append(state(time))
time.restart()
actual.append(state(time))
expected = subprocess.check_output([sys.argv[1]], text=True)
assert actual == [tuple(map(float, line.split())) for line in expected.splitlines()]
