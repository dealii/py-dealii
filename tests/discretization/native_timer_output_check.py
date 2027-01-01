"""Compare the wrapper's timer structure with an independent deal.II run."""

import math
import subprocess
import sys

import _native


timer = _native._TimerOutput(False, 2)
timer.enter("outer")
timer.enter("inner")
timer.leave("")
timer.leave("")
timer.enter("inner")
timer.leave("inner")
data = timer.data()
expected = subprocess.check_output([sys.argv[1]], text=True)
assert {name: count for name, (count, _, _) in data.items()} == {
    name: float(count) for name, count in (line.split() for line in expected.splitlines())
}
assert all(math.isfinite(value) and value >= 0
           for _, cpu, wall in data.values() for value in (cpu, wall))
