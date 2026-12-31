"""Check the real visualization guide and its VTU against a polynomial solution."""

from importlib import import_module
import os
from pathlib import Path
import runpy

import numpy as np
import pytest


GUIDE = (Path(__file__).resolve().parents[2] / "examples" / "guides" /
         "visualizing-and-exporting" / "visualizing_and_exporting.py")
# The native VTU writer stores coordinates and values in Float32.
VTU_ATOL = 3e-7


def test_visualizing_and_exporting_solution(tmp_path, monkeypatch):
    if os.environ.get("PY_DEALII_REQUIRE_PYVISTA") == "1":
        pyvista = import_module("pyvista")
    else:
        pyvista = pytest.importorskip("pyvista")

    import dealii as d

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYVISTA_OFF_SCREEN", "true")
    monkeypatch.setenv("LIBGL_ALWAYS_SOFTWARE", "true")
    images = []
    plot = d.Function.plot

    def observe_plot(field, *, show_edges=False, **kwargs):
        assert show_edges is True
        image = plot(field, show_edges=show_edges, **kwargs)
        images.append(np.asarray(image))
        return image

    staged = tmp_path / GUIDE.name
    staged.write_bytes(GUIDE.read_bytes())
    monkeypatch.setattr(d.Function, "plot", observe_plot)
    runpy.run_path(str(staged), run_name="__main__")

    (image,) = images
    assert image.ndim == 3 and min(image.shape[:2]) > 1
    assert np.any(image != image[0, 0])

    grid = pyvista.read(tmp_path / "solution.vtu")
    assert isinstance(grid, pyvista.UnstructuredGrid)
    assert grid.n_cells == 16
    assert grid.n_points > 0
    np.testing.assert_array_equal(grid.celltypes, [pyvista.CellType.LAGRANGE_QUADRILATERAL] * 16)
    assert set(grid.point_data) == {"solution"}
    assert not grid.cell_data
    values = np.asarray(grid.point_data["solution"])
    assert values.shape == (grid.n_points,)
    assert np.isfinite(values).all()
    x, y, z = grid.points.T
    np.testing.assert_allclose(z, 0.0, atol=VTU_ATOL, rtol=0)
    # This biquadratic solves the imposed equation and boundary conditions.
    np.testing.assert_allclose(values, x * (1 - x) * y * (1 - y), atol=VTU_ATOL, rtol=0)
    assert np.isclose(values.max(), 1 / 16, atol=VTU_ATOL, rtol=0)
