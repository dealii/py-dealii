"""Check the Step-13 callback order without adding scaffolding to the lesson."""

from pathlib import Path
import runpy

import matplotlib.pyplot as plt
import pytest


@pytest.fixture(scope="module")
def simulate():
    source = Path(__file__).resolve().parents[2] / "examples/step13/step13.py"
    plt.switch_backend("Agg")
    lesson = runpy.run_path(str(source))
    plt.close(lesson["fig"])
    return lesson["run"]


@pytest.mark.parametrize(("cycles", "budget", "solves"), [(1, None, 1), (4, 2, 2), (3, None, 3)])
def test_run_observes_before_stopping_and_only_refines_between_solves(simulate, cycles, budget, solves):
    mesh = [0]
    events = []

    def solve(tria):
        events.append(("solve", tria[0]))
        return tria[0]

    def observe(value):
        events.append(("observe", value))

    def refine(tria, value):
        assert tria[0] == value
        events.append(("refine", value))
        tria[0] += 1

    def stop(value):
        assert events[-1] == ("observe", value)
        return value + 1 == budget

    result = simulate(mesh, solve, refine, observe, cycles=cycles,
                      stop=stop if budget is not None else None)
    expected = []
    for value in range(solves):
        expected.extend([("solve", value), ("observe", value)])
        if value + 1 < solves:
            expected.append(("refine", value))
    assert events == expected
    assert result == mesh[0] == solves - 1


def test_run_requires_positive_cycles(simulate):
    with pytest.raises(ValueError, match="cycles must be positive"):
        simulate(None, None, None, None, cycles=0)
