"""Exercise the published Step-4 driver with the installed runtime."""

from pathlib import Path
import runpy

import numpy as np
import pytest

import dealii as d

pytest.importorskip("dealii._native")


CHAPTER = Path(__file__).resolve().parents[2] / "examples" / "step4" / "step4.py"
chapter = runpy.run_path(str(CHAPTER))


@pytest.mark.parametrize(
    "dim,counts,integral",
    [(2, (256, 341, 289, 64), 6.4), (3, (4096, 4681, 4913, 1538), 19.2)],
)
def test_step4_full_driver_and_vtu(dim, counts, integral, tmp_path):
    s = d.Dimensions(dim)
    solution, report = chapter["run"](s, cache_dir=tmp_path / "kernels")
    assert tuple(report[key] for key in ("active", "total", "dofs", "boundary")) == counts
    assert report["raw"] < integral
    np.testing.assert_allclose(report["integral"], integral, rtol=0, atol=1e-12)
    assert max(report["manual_residual"], report["ufl_residual"]) < 2e-12

    other = d.Dimensions(3 if dim == 2 else 2)
    with pytest.raises(ValueError, match="expects dimensions"):
        other.FEValues(solution.function_space, other.QGauss(2))
    pytest.importorskip("pyvista")
    grid = chapter["write_grid"](s, solution, tmp_path)
    assert grid.n_cells == counts[0]
    assert (tmp_path / f"solution-{dim}d.vtu").stat().st_size > 0
