"""Verify that previews render the native FE field off screen."""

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


def displacement(points):
    points = np.asarray(points, dtype=float)
    return np.column_stack((2 * points[:, 0] - 1, 1 - 2 * points[:, 1]))


def vector_field(context, tria, degree):
    space = context.VectorFunctionSpace(tria, "Q", degree, components=2)
    points = context.DoFTools.map_dofs_to_support_points(space.dof_handler)
    components = np.empty(space.n_dofs, dtype=int)
    for cell in space.active_cells():
        # FESystem interleaves the two identical scalar bases locally.
        components[cell.dof_indices[::2]] = 0
        components[cell.dof_indices[1::2]] = 1
    return context.Function(space).assign(displacement(points)[np.arange(space.n_dofs), components])


@pytest.fixture
def adaptive_mesh():
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [2, 1], (0., 0.), (1., 1.))
    next(iter(tria.active_cells())).set_refine_flag()
    tria.execute_coarsening_and_refinement()
    assert {cell.level for cell in tria.active_cells()} == {0, 1}
    return tria


@pytest.mark.parametrize("degree", [1, 2])
def test_vector_plot_samples_and_geometry(adaptive_mesh, pyvista, degree):
    from dealii._plotting import _vector_plot_grid

    field = vector_field(d, adaptive_mesh, degree)
    out = d.DataOut(solution=field)
    grid = out.to_pyvista()
    reference = grid.copy(deep=True)
    original_revision, original_values = field.snapshot()
    xy = displacement(reference.points)
    vectors = np.column_stack((xy, np.zeros(len(xy))))
    magnitude = np.linalg.norm(vectors, axis=1)
    assert np.any(magnitude == 0) and np.any(xy[:, 1] < 0)
    np.testing.assert_array_equal(grid.point_data["solution"], vectors)

    colored, _ = _vector_plot_grid(grid, 2, 2, None, None, 1, pyvista)
    signed, _ = _vector_plot_grid(grid, 2, 2, None, 1, 1, pyvista)
    warped, _ = _vector_plot_grid(grid, 2, 2, "warp", None, 0.25, pyvista)
    np.testing.assert_allclose(colored.point_data["plot_values"], magnitude, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(signed.point_data["plot_values"], xy[:, 1])
    np.testing.assert_allclose(warped.points, reference.points + 0.25 * vectors, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(warped.celltypes, reference.celltypes)
    np.testing.assert_array_equal(warped.cell_connectivity, reference.cell_connectivity)
    np.testing.assert_array_equal(warped.point_data["plot_values"], colored.point_data["plot_values"])

    draw_grid, glyphs = _vector_plot_grid(grid, 2, 2, "arrows", None, 1, pyvista)
    np.testing.assert_array_equal(draw_grid.points, reference.points)
    nonzero = magnitude > 0
    arrows = np.split(glyphs.points, np.count_nonzero(nonzero))
    factor = 0.15 * grid.length / magnitude.max()
    for points, start, vector in zip(arrows, reference.points[nonzero], vectors[nonzero], strict=True):
        tip = points[np.argmax((points - start) @ vector)]
        np.testing.assert_allclose(tip, start + factor * vector, rtol=0, atol=1e-6)

    assert set(grid.point_data) == {"solution"}
    for original in (grid, out.to_pyvista()):
        np.testing.assert_array_equal(original.points, reference.points)
        np.testing.assert_array_equal(original.point_data["solution"], reference.point_data["solution"])
    revision, values = field.snapshot()
    assert revision == original_revision
    np.testing.assert_array_equal(values, original_values)


@pytest.mark.parametrize("options", [{}, {"component": 0}, {"mode": "warp", "scale": 0.25},
                                      {"mode": "arrows"}])
def test_vector_plot_renders_offscreen(adaptive_mesh, pyvista, monkeypatch, options):
    from pyvista.plotting.plotter import _ALL_PLOTTERS

    add_text = pyvista.Plotter.add_text
    labels = []

    def observe_text(plotter, text, *args, **kwargs):
        labels.append(text)
        return add_text(plotter, text, *args, **kwargs)

    monkeypatch.setattr(pyvista.Plotter, "add_text", observe_text)
    field = vector_field(d, adaptive_mesh, 1)
    original_plotters = set(_ALL_PLOTTERS)
    image = field.plot(window_size=(320, 240), show_edges=True, **options)
    assert image.size == (320, 240)
    assert np.unique(np.asarray(image).reshape(-1, 3), axis=0).shape[0] > 16
    assert set(_ALL_PLOTTERS) == original_plotters
    if options.get("mode") == "warp":
        assert "Displacement scale: 0.25x" in labels


def test_zero_displacement_plots_and_does_not_create_arrows(adaptive_mesh, pyvista):
    from dealii._plotting import _vector_plot_grid

    field = d.Function(d.VectorFunctionSpace(adaptive_mesh, "Q", 1))
    grid = d.DataOut(solution=field).to_pyvista()
    warped, _ = _vector_plot_grid(grid, 2, 2, "warp", None, 10, pyvista)
    _, glyphs = _vector_plot_grid(grid, 2, 2, "arrows", None, 1, pyvista)
    assert glyphs is None
    np.testing.assert_array_equal(warped.points, grid.points)
    np.testing.assert_array_equal(warped.point_data["plot_values"], 0)
    assert field.plot(mode="arrows", window_size=(320, 240)).size == (320, 240)


def test_non_geometric_components_are_available_without_a_warp(pyvista, tmp_path):
    from dealii._plotting import _vector_plot_grid

    s = d.Dimensions(3)
    tria = s.Triangulation()
    s.GridGenerator.hyper_cube(tria)
    field = vector_field(s, tria, 1)
    out = s.DataOut(solution=field)
    grid = out.to_pyvista()
    expected = displacement(grid.points)
    assert set(grid.point_data) == {"solution_0", "solution_1"}
    np.testing.assert_array_equal(grid.point_data["solution_0"], expected[:, 0])
    np.testing.assert_array_equal(grid.point_data["solution_1"], expected[:, 1])
    path = tmp_path / "components.vtu"
    out.write_vtu(path)
    saved = pyvista.read(path)
    assert set(saved.point_data) == set(grid.point_data)
    for name in grid.point_data:
        np.testing.assert_array_equal(saved.point_data[name], grid.point_data[name])
    magnitude, _ = _vector_plot_grid(grid, 2, 3, None, None, 1, pyvista)
    signed, _ = _vector_plot_grid(grid, 2, 3, None, 1, 1, pyvista)
    np.testing.assert_allclose(magnitude.point_data["plot_values"], np.linalg.norm(expected, axis=1),
                               rtol=0, atol=1e-14)
    np.testing.assert_array_equal(signed.point_data["plot_values"], expected[:, 1])
    assert field.plot(component=1, window_size=(320, 240)).size == (320, 240)
    for mode in ("warp", "arrows"):
        with pytest.raises(ValueError, match="one component per physical dimension"):
            field.plot(mode=mode)


def test_plot_singleton_vector_component(adaptive_mesh, pyvista):
    from dealii._plotting import _vector_plot_grid

    space = d.VectorFunctionSpace(adaptive_mesh, "Q", 1, components=1)
    field = d.Function(space).assign(np.full(space.n_dofs, -2.0))
    grid = d.DataOut(solution=field).to_pyvista()
    magnitude, _ = _vector_plot_grid(grid, 1, 2, None, None, 1, pyvista)
    signed, _ = _vector_plot_grid(grid, 1, 2, None, 0, 1, pyvista)
    np.testing.assert_array_equal(magnitude.point_data["plot_values"], 2.0)
    np.testing.assert_array_equal(signed.point_data["plot_values"], -2.0)


@pytest.mark.parametrize(("options", "error", "message"), [
    ({"mode": "surface"}, ValueError, "mode must be"),
    ({"component": -1}, ValueError, "between 0 and 1"),
    ({"component": 2}, ValueError, "between 0 and 1"),
    ({"component": 0.0}, TypeError, "must be an integer"),
    ({"component": True}, TypeError, "must be an integer"),
    ({"component": 0, "mode": "magnitude"}, ValueError, "incompatible"),
    ({"component": 0, "mode": "arrows"}, ValueError, "incompatible"),
    ({"scale": 2}, ValueError, "only available in warp mode"),
    ({"mode": "warp", "scale": float("inf")}, ValueError, "must be a finite real number"),
])
def test_plot_rejects_invalid_vector_options(adaptive_mesh, options, error, message):
    field = vector_field(d, adaptive_mesh, 1)
    with pytest.raises(error, match=message):
        field.plot(**options)


def test_scalar_plot_rejects_vector_options():
    field = d.Function(square(1, 1))
    with pytest.raises(ValueError, match="require a vector Function"):
        field.plot(component=0)


def test_plot_rejects_stale_vector_layout(adaptive_mesh, pyvista):
    field = vector_field(d, adaptive_mesh, 1)
    adaptive_mesh.refine_global(1)
    with pytest.raises(ValueError, match="stale"):
        field.plot(mode="warp")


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


def dg_traces(tria, degree):
    space = d.FunctionSpace(tria, "DG", degree)
    points = d.DoFTools.map_dofs_to_support_points(space.dof_handler)
    field = d.Function(space)
    with field.edit() as values:
        for cell in space.active_cells():
            ids = cell.dof_indices
            values[ids] = dg_trace_values(points[ids], cell.center[0] < 0.5, degree)
    return field


def dg_trace_values(points, on_left, degree):
    x, y = points[:, :2].T
    if degree == 2:
        return 2. + x**2 + 2. * y**2 if on_left else -3. + 0.5 * x**2 - y**2
    return 2. if on_left else -3.


@pytest.mark.parametrize("degree", [0, 1, 2])
@pytest.mark.parametrize("adaptive", [False, True])
def test_dg_output_keeps_cell_local_values_and_connectivity(
    tmp_path, pyvista, degree, adaptive,
):
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [2, 1], (0., 0.), (1., 1.))
    if adaptive:
        first = min(tria.active_cells(), key=lambda cell: cell.center[0])
        first.set_refine_flag()
        tria.execute_coarsening_and_refinement()
    field = dg_traces(tria, degree)
    output = d.DataOut(solution=field)
    grid = output.to_pyvista()
    path = tmp_path / "dg.vtu"
    output.write_vtu(path)
    readback = pyvista.read(path)

    nodes_per_cell = (max(1, degree) + 1)**2
    cell_type = (pyvista.CellType.LAGRANGE_QUADRILATERAL if degree > 1
                 else pyvista.CellType.QUAD)
    assert grid.n_cells == tria.n_active_cells()
    assert grid.n_points == grid.n_cells * nodes_per_cell
    np.testing.assert_array_equal(grid.celltypes, cell_type)
    np.testing.assert_array_equal(np.sort(grid.cell_connectivity), np.arange(grid.n_points))
    for cell in grid.cell_connectivity.reshape((-1, nodes_per_cell)):
        points = grid.points[cell]
        expected = dg_trace_values(points, points[:, 0].mean() < 0.5, degree)
        np.testing.assert_allclose(grid["solution"][cell], expected, atol=2e-6, rtol=0.)
    for array in ("points", "celltypes", "cell_connectivity"):
        np.testing.assert_array_equal(getattr(readback, array), getattr(grid, array))
    np.testing.assert_array_equal(readback["solution"], grid["solution"])

    surface = grid.extract_surface(nonlinear_subdivision=2, pass_pointid=False, pass_cellid=False)
    on_interface = np.isclose(surface.points[:, 0], 0.5)
    for endpoint in (0., 1.):
        coincident = on_interface & np.isclose(surface.points[:, 1], endpoint)
        expected = [dg_trace_values(np.array([[0.5, endpoint]]), side, degree)
                    for side in (False, True)]
        np.testing.assert_allclose(np.unique(surface["solution"][coincident]),
                                   np.asarray(expected).ravel(), atol=2e-6, rtol=0.)


def test_constant_dg_samples_the_curved_output_geometry(pyvista):
    tria = d.Triangulation()
    d.GridGenerator.hyper_ball(tria)
    space = d.FunctionSpace(tria, "DG", 0)
    field = d.Function(space).assign(np.arange(space.n_dofs, dtype=float))
    output = d.DataOut(solution=field)
    output.build_patches(mapping=d.MappingQ(2))
    grid = output.to_pyvista()
    assert grid.n_cells == tria.n_active_cells()
    assert grid.n_points == 9 * grid.n_cells
    np.testing.assert_array_equal(grid.celltypes, pyvista.CellType.LAGRANGE_QUADRILATERAL)
    patch_values = grid["solution"][grid.cell_connectivity].reshape(-1, 9)
    np.testing.assert_array_equal(patch_values, np.repeat(patch_values[:, :1], 9, axis=1))
    np.testing.assert_array_equal(np.sort(patch_values[:, 0]), np.arange(space.n_dofs))
    # A mapped midpoint on the circular boundary is absent in linear output.
    linear = d.DataOut(solution=field).to_pyvista()
    curved_boundary = grid.points[np.isclose(np.linalg.norm(grid.points, axis=1), 1.)]
    assert any(not np.any(np.all(np.isclose(linear.points, point), axis=1))
               for point in curved_boundary)


def test_dg_plot_renders_the_last_field_of_three_projections(pyvista):
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [2, 1], (0., 0.), (1., 1.))
    for cycle in range(3):
        reference = dg_traces(tria, 1)
        space = reference.function_space
        expected = reference.snapshot()[1]
        evaluator = d.FEValues(space, d.QGauss(2))
        builder = d.SystemAssembler(space)
        for cell in space.active_cells():
            evaluator.reinit(cell)
            mass = (evaluator.shape_values.T * evaluator.JxW) @ evaluator.shape_values
            builder.add(cell, mass, mass @ expected[cell.dof_indices])

        field = d.Function(space)
        assert d.solve(builder.finalize(), field).converged
        np.testing.assert_allclose(field.snapshot()[1], expected, atol=2e-13, rtol=0.)
        output = d.DataOut(solution=field)
        output.build_patches()
        if cycle < 2:
            first = min(tria.active_cells(), key=lambda cell: cell.center[0])
            first.set_refine_flag()
            tria.execute_coarsening_and_refinement()
            with pytest.raises(ValueError, match="stale"):
                output.to_pyvista()

    image = field.plot(clim=(-3., 2.), show_edges=False, window_size=(320, 240))
    assert image.size == (320, 240)
    pixels = np.asarray(image)
    left = pixels[110, 125, :3]
    right = pixels[110, 195, :3]
    assert not np.array_equal(left, right)
    assert not np.all(left == 255)
    assert not np.all(right == 255)
