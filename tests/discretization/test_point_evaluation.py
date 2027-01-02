"""Fixed physical probe location, ordering and evaluation snapshots."""

import gc

import numpy as np
import pytest
import ufl

import dealii as d
native = pytest.importorskip("dealii._native")


def space(*, vector=False):
    tria = d.Triangulation()
    d.GridGenerator.hyper_cube(tria)
    tria.refine_global(1)
    create = d.VectorFunctionSpace if vector else d.FunctionSpace
    return create(tria, "Q", 1)


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0., atol=3e-12)


@pytest.mark.parametrize("vector", [False, True])
def test_probe_order_duplicate_points_and_edits(monkeypatch, vector):
    V = space(vector=vector)
    p = d.Function(V)
    p.assign(np.arange(V.n_dofs, dtype=float))
    points = np.array([[.75, .2], [1., 1.], [.5, .5], [.1, .4], [.75, .2], [.5, .0]])
    original = points.copy()
    locate = native._locate_point_plan
    calls = []

    def spy(layout, mapping, coordinates):
        calls.append(coordinates.copy())
        return locate(layout, mapping, coordinates)

    monkeypatch.setattr(native, "_locate_point_plan", spy)
    probes = d.Dimensions(2).PointEvaluation(V, points, mapping=d.MappingQ1())
    points[:] = 100.
    del points
    gc.collect()

    first = probes.evaluate(p)
    close(first, p.at(original))
    close(first[1], d.VectorTools.point_value(p, original[1]))
    close(first[0], first[4])
    assert first.shape == ((len(original), 2) if vector else (len(original),))

    with p.edit() as values:
        values[:] *= 2.
    second = probes.evaluate(p)
    close(second, p.at(original))
    close(second, 2. * first)
    assert not np.shares_memory(first, second)
    p.assign(np.full(V.n_dofs, 3.))
    close(probes.evaluate(p), 3.)
    close(first, second / 2.)

    if hasattr(p, "swap"):
        source = d.Function(V)
        source.assign(np.full(V.n_dofs, 4.))
        p.swap(source)
        close(probes.evaluate(p), 4.)
        close(probes.evaluate(source), 3.)

    np.testing.assert_array_equal(probes.found, True)
    assert len(calls) == 1
    assert len(calls[0]) == len(original) - 1


@pytest.mark.parametrize("vector", [False, True])
def test_missing_points_and_empty_batches_keep_shape(vector):
    V = space(vector=vector)
    field = d.Function(V)
    field.assign(np.ones(V.n_dofs))
    probes = d.PointEvaluation(V, [(0., 0.), (2., .5), (.7, .2), (2., .5)])
    np.testing.assert_array_equal(probes.found, [True, False, True, False])
    mask = probes.found
    assert not mask.flags.writeable
    mask.setflags(write=True)
    mask[:] = True
    np.testing.assert_array_equal(probes.found, [True, False, True, False])
    with pytest.raises(ValueError, match="point at index 1 is outside"):
        probes.evaluate(field)
    with pytest.raises(ValueError, match="missing must be"):
        probes.evaluate(field, missing="drop")
    result = probes.evaluate(field, missing="nan")
    close(result[[0, 2]], 1.)
    assert np.isnan(result[[1, 3]]).all()

    empty = d.PointEvaluation(V, np.empty((0, 2)))
    assert empty.found.shape == (0,)
    assert empty.evaluate(field).shape == ((0, 2) if vector else (0,))
    with pytest.raises(ValueError, match="shape"):
        d.PointEvaluation(V, [0., 0.])
    with pytest.raises(ValueError, match="finite"):
        d.PointEvaluation(V, [(np.nan, 0.)])
    other = d.Function(d.FunctionSpace(V.triangulation, "Q", 1))
    compatible = probes.evaluate(other, missing="nan")
    assert compatible.shape == (4,)
    close(compatible[[0, 2]], 0.)
    assert np.isnan(compatible[[1, 3]]).all()
    with pytest.raises(ValueError, match="different triangulation"):
        probes.evaluate(d.Function(space()), missing="nan")


@pytest.mark.parametrize("change", ["topology", "geometry", "numbering", "mapping"])
def test_stale_plan_requires_rebuild(change):
    V = space()
    tria = V.triangulation
    field = d.Function(V)
    mapping = d.MappingQCache(1)
    mapping.initialize(d.MappingQ1(), tria)
    probes = d.PointEvaluation(V, [(0.25, 0.25)], mapping=mapping)
    close(probes.evaluate(field), 0.)

    if change == "topology":
        tria.refine_global(1)
    elif change == "geometry":
        with tria.edit_vertices() as points:
            points[:, 0] += .4
    elif change == "numbering":
        d.DoFRenumbering.Cuthill_McKee(V.dof_handler)
    else:
        mapping.initialize(d.MappingQ1(), tria)

    with pytest.raises(ValueError, match="Rebuild PointEvaluation"):
        probes.evaluate(field, missing="nan")


def test_detector_ring_matches_physical_queries_in_every_frame(monkeypatch):
    tria = d.Triangulation()
    d.GridGenerator.hyper_ball(tria)
    tria.refine_global(2)
    V = d.FunctionSpace(tria, "Q", 1)
    p = d.Function(V)
    x = ufl.SpatialCoordinate(V.ufl_domain())
    p.interpolate(x[0] - 2. * x[1])
    angles = -2. * np.pi * np.arange(160) / 160
    points = .5 * np.column_stack((np.cos(angles), np.sin(angles)))
    locate = native._locate_point_plan
    calls = []

    def spy(layout, mapping, coordinates):
        calls.append(len(coordinates))
        return locate(layout, mapping, coordinates)

    monkeypatch.setattr(native, "_locate_point_plan", spy)
    probes = d.PointEvaluation(V, points)
    np.testing.assert_array_equal(probes.found, True)
    close(points[0], [.5, 0.])
    assert points[1, 1] < 0. < points[-1, 1]
    expected = points[:, 0] - 2. * points[:, 1]
    signals = []
    for frame in range(3):
        values = probes.evaluate(p)
        signals.append(values)
        close(values, p.at(points))
        close(values, expected + frame)
        with p.edit() as field:
            field[:] += 1.
    close(np.stack(signals), expected[None, :] + np.arange(3)[:, None])
    assert calls == [160]


def test_expression_reuses_locations_and_kernel_across_operand_edits(monkeypatch, tmp_path):
    import importlib

    module = importlib.import_module("dealii.point_evaluation")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    mesh = space().triangulation
    V = d.FunctionSpace(mesh, "Q", 2)
    W = d.FunctionSpace(mesh, "Q", 1)
    p, v = d.Function(V), d.Function(W)
    x, y = ufl.SpatialCoordinate(mesh)
    p.interpolate(3 * x*x + 2 * x*y + 4 * y*y - x)
    v.interpolate(x - 2 * y)
    bias = d.Constant(mesh, 2.)
    gradient = ufl.grad(p)
    energy = .5 * (v*v + ufl.inner(gradient, gradient)) + bias
    points = np.array([[.73, .24], [.21, .16], [.73, .24], [.81, .64]])
    px, py = points.T
    expected_gradient = np.column_stack((6*px + 2*py - 1, 2*px + 8*py))
    expected_v = px - 2*py
    reference = d.evaluate(energy, points)

    located = []
    locate = native._locate_point_plan
    compiled = []
    compile_kernel = module.compile_kernel

    def track_locations(*args):
        located.append(args[2].copy())
        return locate(*args)

    def track_compile(*args, **kwargs):
        compiled.append(args[0])
        return compile_kernel(*args, **kwargs)

    def unexpected_search(*args):
        raise AssertionError("expression evaluation repeated the physical location search")

    monkeypatch.setattr(native, "_locate_point_plan", track_locations)
    monkeypatch.setattr(native, "_point_values", unexpected_search)
    monkeypatch.setattr(native, "_point_geometry_offsets", unexpected_search)
    monkeypatch.setattr(module, "compile_kernel", track_compile)
    module._expression_kernel.cache_clear()
    probes = d.PointEvaluation(V, points)
    close(probes.evaluate(gradient), expected_gradient)
    close(probes.evaluate(v), expected_v)
    first = probes.evaluate(energy)
    close(first, reference)
    close(first, .5 * (expected_v**2 + np.sum(expected_gradient**2, axis=1)) + 2.)
    bias.assign(4.)
    p.interpolate(2 * (3 * x*x + 2 * x*y + 4 * y*y - x))
    v.interpolate(2 * (x - 2 * y))
    close(probes.evaluate(energy), .5 * ((2*expected_v)**2 + np.sum((2*expected_gradient)**2, axis=1)) + 4.)
    tensor = probes.evaluate(ufl.outer(gradient, gradient))
    assert tensor.shape == (4, 2, 2)
    close(tensor, 4 * np.einsum("ni,nj->nij", expected_gradient, expected_gradient))
    assert len(located) == 1 and len(located[0]) == 3
    assert len(compiled) == 4


def test_hanging_point_traces_vary_by_row_and_keep_requested_order(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [2, 1], [0., 0.], [2., 1.])
    max(mesh.active_cells(), key=lambda cell: cell.center[0]).set_refine_flag()
    mesh.prepare_coarsening_and_refinement()
    mesh.execute_coarsening_and_refinement()
    V = d.FunctionSpace(mesh, "Q", 1)
    p = d.Function(V)
    nodes = d.DoFTools.map_dofs_to_support_points(V.dof_handler)
    p.assign(np.where(nodes[:, 0] <= 1., nodes[:, 0], 3. * nodes[:, 0] - 2.))
    gradient = ufl.grad(p)
    energy = ufl.inner(gradient, gradient)
    x, _ = ufl.SpatialCoordinate(mesh)
    points = [(1., .5), (.25, .25), (1., .5), (3., .5)]
    probes = d.PointEvaluation(V, points)

    with pytest.raises(ValueError, match="point at index 0 has ambiguous traces"):
        probes.evaluate(energy, missing="nan")
    with pytest.raises(ValueError, match="point at index 3 is outside"):
        probes.evaluate(energy, traces="all")
    rows = probes.evaluate(energy, traces="all", missing="nan")
    reference = d.evaluate(energy, points[:3], traces="all")
    assert [row.shape for row in rows] == [(3,), (1,), (3,), (0,)]
    for actual, expected in zip(rows, reference):
        close(actual, expected)
    close(np.sort(rows[0]), [1., 9., 9.])
    assert not np.shares_memory(rows[0], rows[2])
    coordinate_rows = probes.evaluate(x, traces="all", missing="nan")
    for actual, expected in zip(coordinate_rows, d.evaluate(x, points[:3], traces="all")):
        close(actual, expected)

    average = probes.evaluate(energy, traces="average", missing="nan")
    close(average[:3], [19./3., 1., 19./3.])
    assert np.isnan(average[3])
    average_gradient = probes.evaluate(gradient, traces="average", missing="nan")
    close(average_gradient[0], [7./3., 0.])
    assert average[0] != pytest.approx(np.dot(average_gradient[0], average_gradient[0]))

    fine = next(cell for cell in V.active_cells() if np.allclose(cell.center, (1.25, .25)))
    selected = probes.evaluate(energy, cell=fine, missing="nan")
    close(selected[[0, 2]], 9.)
    assert np.isnan(selected[[1, 3]]).all()
    with pytest.raises(ValueError, match="mutually exclusive"):
        probes.evaluate(energy, cell=fine, traces="all")
    foreign = next(iter(space().active_cells()))
    with pytest.raises(ValueError, match="different triangulation"):
        probes.evaluate(energy, cell=foreign, missing="nan")


def test_probe_mapped_vector_gradient_matches_cell_samples(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    mesh = d.Triangulation()
    d.GridGenerator.hyper_ball(mesh)
    mesh.refine_global(1)
    V = d.VectorFunctionSpace(mesh, "Q", 1)
    field = d.Function(V)
    field.assign(np.linspace(.1, 1.4, V.n_dofs))
    cell = next(iter(V.active_cells()))
    mapping = d.MappingQ(2)
    values = d.FEValues(V, d.QGauss(2), mapping=mapping,
                        flags=d.update_gradients | d.update_quadrature_points)
    values.reinit(cell)
    points = values.quadrature_points
    expression = ufl.grad(field)
    expected = values.get_function_gradients(field)
    probe_space = d.FunctionSpace(mesh, "Q", 1)
    probes = d.PointEvaluation(probe_space, points, mapping=mapping)
    observed = probes.evaluate(expression, cell=cell)
    assert observed.shape == (len(points), 2, 2)
    np.testing.assert_allclose(observed, expected, rtol=0., atol=2e-10)
    np.testing.assert_allclose(observed, d.evaluate(expression, points, mapping=mapping, cell=cell),
                               rtol=0., atol=2e-10)


def test_expression_probe_rejects_bad_inputs_and_stale_operands(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    V = space()
    mesh = V.triangulation
    W = d.FunctionSpace(mesh, "Q", 1)
    p, v = d.Function(V), d.Function(W)
    probes = d.PointEvaluation(V, [(.17, .24)])
    with pytest.raises(ValueError, match="argument"):
        probes.evaluate(ufl.TestFunction(V))
    with pytest.raises(ValueError, match="domain"):
        probes.evaluate(ufl.as_ufl(2.))
    with pytest.raises(ValueError, match="normal|FacetNormal"):
        probes.evaluate(ufl.FacetNormal(mesh.ufl_domain()))
    with pytest.raises(ValueError, match="expression without integrals"):
        probes.evaluate(p * ufl.dx)
    with pytest.raises(ValueError, match="Hessian|derivative|gradient|nested"):
        probes.evaluate(ufl.grad(ufl.grad(p)))

    empty = d.PointEvaluation(V, np.empty((0, 2)))
    assert empty.evaluate(ufl.grad(p)).shape == (0, 2)
    missing = d.PointEvaluation(V, [(4., .1)])
    assert np.isnan(missing.evaluate(ufl.grad(p), missing="nan")).all()
    d.DoFRenumbering.Cuthill_McKee(W.dof_handler)
    with pytest.raises(ValueError, match="stale"):
        probes.evaluate(v + p, missing="nan")
