"""Verify that scalar previews render the native FE field off screen."""

import importlib
from io import BytesIO
import os
import sys

import numpy as np
import pytest
import ufl

import dealii as d


@pytest.fixture
def pyvista():
    if os.environ.get("PY_DEALII_REQUIRE_PYVISTA") == "1":
        return importlib.import_module("pyvista")
    return pytest.importorskip("pyvista")


def square(n, degree):
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [n, n], (0., 0.), (1., 1.))
    return d.FunctionSpace(tria, "Q", degree)


@pytest.mark.parametrize("degree,n,maximum", [(1, 2, 5 / 64), (2, 1, 1 / 16)])
def test_plot_computed_poisson_field(tmp_path, pyvista, degree, n, maximum):
    from PIL import Image
    from pyvista.plotting.plotter import _ALL_PLOTTERS

    V = square(n, degree)
    tria = V.triangulation
    u = d.Function(V)
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    x, y = ufl.SpatialCoordinate(tria)
    dx = ufl.dx(domain=tria)
    a = ufl.inner(ufl.grad(p), ufl.grad(v)) * dx
    L = 2 * (x * (1 - x) + y * (1 - y)) * v * dx
    bcs = [d.DirichletBC(V, 0.0, "on_boundary")]
    report = d.solve(a == L, u, bcs=bcs, quadrature=d.QGauss(4), cache_dir=tmp_path)
    assert report.converged

    out = d.DataOut(solution=u)
    out.build_patches()
    grid = out.to_pyvista()
    on_boundary = np.any((grid.points[:, :2] == 0) | (grid.points[:, :2] == 1), axis=1)
    center = np.all(grid.points[:, :2] == 0.5, axis=1)
    assert center.sum() == n * n
    assert np.all(on_boundary | center)
    np.testing.assert_allclose(grid["solution"][on_boundary], 0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(grid["solution"][center], maximum, atol=1e-8, rtol=0)
    expected_type = (pyvista.CellType.QUAD if degree == 1
                     else pyvista.CellType.LAGRANGE_QUADRILATERAL)
    np.testing.assert_array_equal(grid.celltypes, expected_type)

    original_plotters = set(_ALL_PLOTTERS)
    options = dict(show_edges=True, clim=(0., 0.08), window_size=(320, 240))
    image = u.plot(**options)
    # Pillow's notebook representation must decode as a nonempty PNG.
    with Image.open(BytesIO(image._repr_png_())) as inline:
        assert inline.format == "PNG"
        assert inline.size == (320, 240)
        pixels = np.array(inline)
    assert np.unique(pixels.reshape(-1, 3), axis=0).shape[0] > 16
    assert set(_ALL_PLOTTERS) == original_plotters

    path = tmp_path / "solution.vtu"
    out.write_vtu(path)
    saved = pyvista.read(path)
    np.testing.assert_array_equal(saved.celltypes, grid.celltypes)
    np.testing.assert_array_equal(saved.cell_connectivity, grid.cell_connectivity)
    np.testing.assert_array_equal(saved["solution"], grid["solution"])

    u.assign(np.zeros(V.n_dofs))
    changed = np.array(u.plot(**options))
    # The field interior must change independently of the fixed color bar.
    assert np.count_nonzero(np.any(pixels[60:160, 110:210] != changed[60:160, 110:210], axis=2)) > 1000
    assert set(_ALL_PLOTTERS) == original_plotters


def test_plot_reports_missing_pyvista(monkeypatch):
    u = d.Function(square(1, 1))
    monkeypatch.setitem(sys.modules, "pyvista", None)
    with pytest.raises(ImportError, match=r"Function.plot\(\).*pip install pyvista"):
        u.plot()


def test_plot_rejects_vector_field():
    tria = square(1, 1).triangulation
    u = d.Function(d.VectorFunctionSpace(tria, "Q", 1))
    with pytest.raises(ValueError, match="requires a scalar Function"):
        u.plot()


def test_plot_closes_its_render_window_on_failure(monkeypatch, pyvista):
    from pyvista.plotting.plotter import _ALL_PLOTTERS

    def fail_screenshot(*args, **kwargs):
        raise RuntimeError("screenshot failed")

    u = d.Function(square(1, 1))
    monkeypatch.setattr(pyvista.Plotter, "screenshot", fail_screenshot)
    original_plotters = set(_ALL_PLOTTERS)
    with pytest.raises(RuntimeError, match="screenshot failed"):
        u.plot()
    assert set(_ALL_PLOTTERS) == original_plotters
