"""Installed point-value API on continuous mapped finite element fields."""

import numpy as np
import pytest


d = pytest.importorskip("dealii")
pytest.importorskip("dealii._native")


def square():
    tria = d.Triangulation()
    d.GridGenerator.hyper_cube(tria, -1., 1.)
    tria.refine_global(2)
    return tria


def polynomial(points):
    x, y = np.asarray(points).T
    return 1. + 2. * x - 3. * y + x * y


def scalar_field(tria):
    space = d.FunctionSpace(tria, "Q", 1)
    field = d.Function(space)
    nodes = d.DoFTools.map_dofs_to_support_points(space.dof_handler)
    field.assign(polynomial(nodes))
    return field, nodes


def test_step13_vertex_scalar_and_batch_shapes():
    tria = square()
    field, nodes = scalar_field(tria)
    assert (tria.n_active_cells(), field.function_space.n_dofs) == (16, 25)
    vertex = (.5, .5)
    node, = np.flatnonzero(np.all(nodes == vertex, axis=1))
    point_value = d.VectorTools.point_value
    vertex_value = field.at(vertex)
    assert type(vertex_value) is float
    assert vertex_value == field.snapshot()[1][node]
    assert point_value(field, vertex) == vertex_value
    assert field("+").ufl_operands[0] is field

    points = np.array([(.38, -.21), vertex, (0., -.14), (.38, -.21), (1., .37)])[::-1]
    expected = polynomial(points)
    np.testing.assert_allclose(field.at(points), expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(point_value(field, points), expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(field.at(points), [field.at(p) for p in points],
                               atol=1e-12, rtol=0)
    assert field.at(points[:1]).shape == (1,)
    assert field.at(np.empty((0, 2))).shape == (0,)


def test_vector_field_component_shape_and_owned_data():
    tria = square()
    space = d.VectorFunctionSpace(tria, "Q", 1)
    field = d.Function(space)
    nodes = d.DoFTools.map_dofs_to_support_points(space.dof_handler)
    coefficients = polynomial(nodes)
    x, y = nodes.T
    for cell in space.active_cells():
        indices = cell.dof_indices[1::2]
        coefficients[indices] = y[indices] - 2. * x[indices]
    field.assign(coefficients)
    point = (.3, -.25)
    expected = [polynomial(point), point[1] - 2. * point[0]]
    first = d.VectorTools.point_value(field, point)
    np.testing.assert_allclose(first, expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(field.at([point, point]), [expected, expected], rtol=0, atol=1e-12)
    assert field.at([point]).shape == (1, 2)
    assert field.at(np.empty((0, 2))).shape == (0, 2)
    field.assign(np.zeros(space.n_dofs))
    np.testing.assert_array_equal(field.at(point), [0., 0.])
    np.testing.assert_allclose(first, expected, rtol=0, atol=1e-12)


def test_batch_uses_one_committed_revision(monkeypatch):
    field, _ = scalar_field(square())
    snapshot = field.snapshot
    revisions = []

    def advance_after_snapshot():
        revision, coefficients = snapshot()
        revisions.append(revision)
        field.assign(np.zeros(field.function_space.n_dofs))
        return revision, coefficients

    monkeypatch.setattr(field, "snapshot", advance_after_snapshot)
    points = [(.5, .5), (-.71, .31), (.5, .5)]
    np.testing.assert_allclose(field.at(points), polynomial(points), rtol=0, atol=1e-12)
    assert len(revisions) == 1
    assert snapshot()[0] == revisions[0] + 1


def test_adapted_mesh_with_hanging_constraints():
    tria = square()
    next(iter(tria.active_cells())).set_refine_flag()
    tria.prepare_coarsening_and_refinement()
    tria.execute_coarsening_and_refinement()
    field, _ = scalar_field(tria)
    dh = field.function_space.dof_handler
    constraints = d.AffineConstraints()
    d.DoFTools.make_hanging_node_constraints(dh, constraints)
    constraints.close()
    hanging = [i for i in range(dh.n_dofs()) if constraints.is_constrained(i)]
    assert hanging
    with field.edit() as coefficients:
        coefficients[hanging] = 123.
    constraints.distribute(field)
    points = [(-.5, -.75), (-.81, -.78), (-.5, -.62), (.5, .5)]
    np.testing.assert_allclose(field.at(points), polynomial(points), rtol=0, atol=1e-12)


def test_true_curved_geometry_and_stale_mapping_cache():
    tria = d.Triangulation()
    d.GridGenerator.hyper_ball(tria)
    field, _ = scalar_field(tria)
    mapping = d.MappingQ(3)
    fe = d.FEValues(field.function_space, d.QGauss(3), mapping=mapping)
    cell = max(field.function_space.active_cells(), key=lambda c: c.center[0])
    fe.reinit(cell)
    points = fe.quadrature_points
    expected = fe.get_function_values(field)
    assert np.max(points[:, 0]) > np.sqrt(0.5)
    with pytest.raises(ValueError, match="outside"):
        field.at((.9, 0.))
    assert np.isfinite(field.at((.9, 0.), mapping=mapping))
    np.testing.assert_allclose(field.at(points, mapping=mapping), expected, rtol=0, atol=1e-11)

    cache = d.MappingQCache(3)
    cache.initialize(mapping, tria)
    np.testing.assert_allclose(field.at(points, mapping=cache), expected, rtol=0, atol=1e-11)
    tria.refine_global(1)
    fresh, _ = scalar_field(tria)
    with pytest.raises(ValueError, match="stale|changed"):
        fresh.at((0., 0.), mapping=cache)


def test_outside_and_invalid_points_report_batch_index():
    field, _ = scalar_field(square())
    for invalid in (0., [0.], [0., 1., 2.], [[1.], [2.]], np.zeros((1, 2, 1))):
        with pytest.raises(ValueError, match="shape"):
            field.at(invalid)
    with pytest.raises(ValueError, match="real numerical"):
        field.at((0., 1j))
    for coordinate in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="index 1.*nonfinite"):
            field.at([(0., 0.), (coordinate, 0.)])
    with pytest.raises(ValueError, match="index 1.*outside"):
        field.at([(0., 0.), (1.01, 0.)])
    with pytest.raises(ValueError, match="index 0.*outside"):
        field.at((-1e100, 1e100))
    with pytest.raises(TypeError, match="dealii Function"):
        d.VectorTools.point_value(object(), (0., 0.))
    with pytest.raises(TypeError, match="Mapping"):
        field.at((0., 0.), mapping=object())
    with pytest.raises(ValueError, match="dimensions"):
        field.at((0., 0.), mapping=d.Dimensions(3).MappingQ1())


def test_edit_and_stale_generations():
    tria = square()
    field, _ = scalar_field(tria)
    with field.edit() as values:
        values[:] = 5.
        with pytest.raises(RuntimeError, match="being edited"):
            field.at((0., 0.))
    assert field.at((0., 0.)) == pytest.approx(5.)
    d.DoFRenumbering.Cuthill_McKee(field.function_space.dof_handler)
    with pytest.raises(ValueError, match="stale"):
        field.at((0., 0.))
    field, _ = scalar_field(tria)
    tria.refine_global(1)
    with pytest.raises(ValueError, match="stale"):
        field.at(np.empty((0, 2)))


def test_embedded_interval_rejects_points_off_the_physical_mesh():
    line = d.Dimensions(1, 2)
    tria = line.Triangulation()
    line.GridGenerator.line_segment(tria, (0., 0.), (1., 1.))
    space = line.FunctionSpace(tria, "Q", 1)
    field = line.Function(space)
    field.assign([1., 3.])
    assert field.at((.25, .25)) == pytest.approx(1.5)
    assert line.VectorTools.point_value(field, (.75, .75)) == pytest.approx(2.5)
    with pytest.raises(ValueError, match="outside"):
        field.at((.25, .26))


@pytest.mark.parametrize("dim,spacedim", [(1, 1), (1, 3), (2, 3), (3, 3)])
def test_other_installed_dimension_contexts(dim, spacedim):
    context = d.Dimensions(dim, spacedim)
    tria = context.Triangulation()
    if dim == spacedim:
        context.GridGenerator.hyper_cube(tria)
    elif dim == 1:
        context.GridGenerator.line_segment(tria, [0.] * spacedim, [1.] * spacedim)
    else:
        context.GridGenerator.hyper_sphere(tria)
    space = context.FunctionSpace(tria, "Q", 1)
    field = context.Function(space)
    nodes = context.DoFTools.map_dofs_to_support_points(space.dof_handler)
    expected = nodes.sum(axis=1)
    field.assign(expected)
    np.testing.assert_allclose(field.at(nodes), expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(field.at(nodes[:1], traces="average"), expected[:1],
                               rtol=0, atol=1e-12)
    all_values = field.at(nodes[0], traces="all")
    assert len(all_values) >= 1
    np.testing.assert_allclose(all_values, expected[0], rtol=0, atol=1e-12)


def test_simplex_uses_its_default_mapping():
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(
        tria, (1, 1), (0., 0.), (1., 1.),
    )
    space = d.FunctionSpace(tria, "P", 1)
    field = d.Function(space)
    nodes = d.DoFTools.map_dofs_to_support_points(space.dof_handler)
    field.assign(2. * nodes[:, 0] + nodes[:, 1])
    points = np.array([(.11, .26), (.3, .3), (0., 1.)])
    np.testing.assert_allclose(field.at(points), 2. * points[:, 0] + points[:, 1],
                               rtol=0, atol=1e-12)


def dg_field(tria, cell_value):
    space = d.FunctionSpace(tria, "DG", 1)
    field = d.Function(space)
    with field.edit() as values:
        for cell in space.active_cells():
            values[cell.dof_indices] = cell_value(cell)
    return field


def test_discontinuous_interface_requires_explicit_trace():
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [2, 1], (0., 0.), (2., 1.))
    u = dg_field(tria, lambda cell: 2. if cell.center[0] < 1. else 6.)
    left, right = sorted(u.function_space.active_cells(), key=lambda cell: cell.center[0])
    face = (1., .4)
    with pytest.raises(ValueError, match='ambiguous.*cell=.*traces="all".*traces="average"'):
        u.at(face)
    assert u.at(face, cell=left) == pytest.approx(2.)
    assert u.at(face, cell=right) == pytest.approx(6.)
    assert u.at(face, traces="average") == pytest.approx(4.)
    ordered = sorted((left, right), key=lambda cell: cell.active_cell_index)
    reference = []
    for cell in ordered:
        # Use a face quadrature point on each cell and compare its native FE trace.
        side = next(i for i, f in enumerate(cell.faces()) if f.center[0] == 1.)
        fe = d.FEFaceValues(u.function_space, d.QGauss(1))
        fe.reinit(cell, side)
        reference.append(fe.get_function_values(u)[0])
    np.testing.assert_allclose(d.VectorTools.point_value(u, (1., .5), traces="all"), reference)

    points = [face, (.4, .4), (2., .4), (1. + 1e-7, .4), face]
    traces = u.at(points, traces="all")
    assert [len(row) for row in traces] == [2, 1, 1, 1, 2]
    np.testing.assert_allclose(u.at(points, traces="average"), [4, 2, 6, 6, 4])
    assert u.at(points[2]) == pytest.approx(6.)
    assert u.at(points[3]) == pytest.approx(6.)
    assert u.at(np.empty((0, 2)), traces="all") == []
    with pytest.raises(ValueError, match="outside the selected"):
        u.at(points[2], cell=left)
    with pytest.raises(ValueError, match="mutually exclusive"):
        u.at(face, cell=left, traces="all")
    for mode in ("unknown", 0, np.array(["all"])):
        with pytest.raises(ValueError, match="traces must"):
            u.at(face, traces=mode)
    with pytest.raises(TypeError, match="cell must"):
        u.at(face, cell=object())
    foreign = next(iter(square().active_cells()))
    with pytest.raises(ValueError, match="different triangulation"):
        u.at(face, cell=foreign)
    other_layout = dg_field(tria, lambda cell: 0.)
    foreign_cell = next(iter(other_layout.function_space.active_cells()))
    with pytest.raises(ValueError, match="different DoF layout"):
        u.at(face, cell=foreign_cell)
    geometry_left = left.triangulation_cell()
    assert u.at(face, cell=geometry_left, mapping=d.MappingQ(1)) == pytest.approx(2.)

    values_before = traces[0].copy()
    tria.refine_global(1)
    np.testing.assert_array_equal(traces[0], values_before)
    fresh = dg_field(tria, lambda cell: 0.)
    with pytest.raises(ValueError, match="stale|changed"):
        fresh.at(face, cell=geometry_left)
    parent = next(cell for cell in tria.cells() if cell.level == 0)
    with pytest.raises(ValueError, match="active"):
        fresh.at(face, cell=parent)


def test_all_traces_at_vertices_and_hanging_interfaces_preserve_equal_values():
    tria = d.Triangulation()
    d.GridGenerator.hyper_cube(tria)
    tria.refine_global(1)
    u = dg_field(tria, lambda cell: 3.)
    vertex = (.5, .5)
    assert u.at(vertex, traces="all") == pytest.approx([3.] * 4)
    with pytest.raises(ValueError, match="ambiguous"):
        u.at(vertex)

    first = min(tria.active_cells(), key=lambda cell: sum(cell.center))
    first.set_refine_flag()
    tria.execute_coarsening_and_refinement()
    u = dg_field(tria, lambda cell: float(cell.active_cell_index))
    point = (.5, .25)
    expected = []
    for cell in u.function_space.active_cells():
        lower = np.min(cell.vertices, axis=0)
        upper = np.max(cell.vertices, axis=0)
        if np.all(lower <= point) and np.all(point <= upper):
            expected.append(cell.active_cell_index)
    assert len(expected) == 3
    np.testing.assert_allclose(u.at(point, traces="all"), sorted(expected))
    assert u.at(point, traces="average") == pytest.approx(np.mean(expected))
