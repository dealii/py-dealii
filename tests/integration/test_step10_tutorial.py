"""Exercise the published Step-10 script from an installed runtime."""

from math import pi, ulp
from pathlib import Path
import runpy

import numpy as np
import pytest


SCRIPT = Path(__file__).resolve().parents[2] / "examples/step10/step10.py"


def test_step10_geometry_and_composite_result(monkeypatch, tmp_path):
    pytest.importorskip("dealii._native")
    monkeypatch.setenv("MPLBACKEND", "Agg")
    plt = pytest.importorskip("matplotlib.pyplot")
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(plt.gcf()))

    chapter = runpy.run_path(str(SCRIPT))
    cells = chapter["cells"]
    areas = chapter["areas"]
    half_perimeters = chapter["half_perimeters"]
    assert cells == [5 * 4**level for level in range(6)]
    assert areas.shape == half_perimeters.shape == (6, 4)
    for measures in (areas, half_perimeters):
        assert np.isfinite(measures).all()
        assert abs(measures[0, 3] - pi) < abs(measures[0, 0] - pi)
        assert abs(measures[-1, 0] - pi) < abs(measures[0, 0] - pi)

    fig = chapter["fig"]
    try:
        assert shown == [fig]
        assert len(fig.axes) == 5
        for top in fig.axes[:4]:
            assert top.get_aspect() == 1
            assert top.get_xlim() == top.get_ylim() == (-1.08, 1.08)
        linear, quadratic = [
            max(ax.collections[0].get_segments(), key=lambda edge: np.linalg.norm(edge[16]))
            for ax in fig.axes[:2]
        ]
        np.testing.assert_allclose(linear[16], (linear[0] + linear[-1]) / 2, rtol=0, atol=1e-14)
        assert np.linalg.norm(quadratic[16] - (quadratic[0] + quadratic[-1]) / 2) > 0.1

        convergence = fig.axes[-1]
        assert convergence.get_xscale() == convergence.get_yscale() == "log"
        assert len(convergence.lines) == 8
        for column, (solid, dashed) in enumerate(zip(convergence.lines[::2], convergence.lines[1::2])):
            assert solid.get_linestyle() == "-" and dashed.get_linestyle() == "--"
            assert solid.get_color() == dashed.get_color()
            for line, measures in ((solid, areas), (dashed, half_perimeters)):
                np.testing.assert_array_equal(line.get_xdata(), cells)
                np.testing.assert_array_equal(
                    line.get_ydata(), np.ma.masked_less_equal(abs(measures[:, column] - pi), 8 * ulp(pi)),
                )
        fig.savefig(tmp_path / "step10.png")
        assert (tmp_path / "step10.png").stat().st_size > 1000
    finally:
        plt.close(fig)
