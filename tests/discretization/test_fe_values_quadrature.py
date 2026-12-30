"""Reference quadrature transport through the cell and facet evaluators."""

import gc

import numpy as np
import pytest
import ufl

import dealii as d


TOL = 1e-12


def assert_close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=TOL, rtol=0)


def rectangle(*, refined=False, triangles=False, degree=2):
    s = d.Dimensions(2)
    tria = s.Triangulation()
    generate = (s.GridGenerator.subdivided_hyper_rectangle_with_simplices if triangles
                else s.GridGenerator.subdivided_hyper_rectangle)
    generate(tria, [2, 1], (1, -3), (5, 3))
    if refined:
        next(cell for cell in tria.active_cells() if cell.center[0] > 3).set_refine_flag()
        tria.execute_coarsening_and_refinement()
    return s.FunctionSpace(tria, "Lagrange", degree)


def polynomial(x, y):
    return x * x + x * y - 2 * y


def test_custom_cell_samples_preserve_points_weights_and_owners():
    s = d.Dimensions(2)
    V = rectangle()
    u = s.Function(V)
    u.assign(polynomial(*s.DoFTools.map_dofs_to_support_points(V.dof_handler).T))
    first, second = sorted(V.active_cells(), key=lambda cell: cell.center[0])

    reference = np.array([[0.8, 0.1], [0.2, 0.7], [0.4, 0.3]])
    weights = np.array([0.625, -0.125, 0.5])
    rule = s.Quadrature(reference, weights)
    fe = s.FEValues(V, rule)
    # Equal-sized rules have different coordinates and weights.
    other_reference = reference[::-1, ::-1].copy()
    other_weights = weights[::-1].copy()
    other = s.FEValues(V.triangulation.get_default_mapping(), V.finite_element,
                       s.Quadrature(other_reference, other_weights))
    expected_points = [1, -3] + reference * [2, 6]
    expected_weights = 12 * weights
    reference[:] = np.nan
    weights[:] = 0
    expression = polynomial(*ufl.SpatialCoordinate(V.triangulation))
    del rule, reference, weights, V
    gc.collect()

    fe.reinit(first)
    other.reinit(first.triangulation_cell())
    assert_close(other.quadrature_points, [1, -3] + other_reference * [2, 6])
    assert_close(other.JxW, 12 * other_weights)
    points, jxw, values = fe.quadrature_points, fe.JxW, fe.get_function_values(u)
    assert_close(points, expected_points)
    assert_close(jxw, expected_weights)
    assert_close(jxw.sum(), first.measure)
    expected_values = polynomial(*expected_points.T)
    assert_close(values, expected_values)
    assert_close(fe.evaluate(expression), expected_values)
    assert_close(values @ jxw, expected_values @ expected_weights)
    assert fe.shape_values.shape == (3, 9)
    assert list(fe.quadrature_point_indices()) == [0, 1, 2]
    for q in fe.quadrature_point_indices():
        assert_close(fe.quadrature_point(q), expected_points[q])

    fe.reinit(second)
    next_points = expected_points + [2, 0]
    assert_close(fe.quadrature_points, next_points)
    assert_close(fe.JxW, expected_weights)
    assert_close(fe.evaluate(expression), polynomial(*next_points.T))
    del fe, other, u, first, second
    gc.collect()
    for saved, expected in ((points, expected_points), (jxw, expected_weights),
                            (values, expected_values)):
        assert not saved.flags.writeable
        assert_close(saved, expected)


def iterated_trapezoid(degree):
    repeats = 2 * degree + 1
    nodes = np.linspace(0, 1, repeats + 1)
    weights = np.full(repeats + 1, 1 / repeats)
    weights[[0, -1]] *= 0.5
    return d.QIterated(d.QTrapezoid(), repeats), nodes, weights


@pytest.mark.parametrize("degree", [1, 2])
def test_step_seven_cell_rules_include_vertices_and_edge_points(degree):
    V = rectangle(degree=degree)
    cell = min(V.active_cells(), key=lambda cell: cell.center[0])
    rule, nodes, weights = iterated_trapezoid(degree)
    fe = d.FEValues(V, quadrature=rule)
    fe.reinit(cell)

    # Sort physical rows only for this comparison with the tensor product.
    points = fe.quadrature_points
    order = np.lexsort((points[:, 0], points[:, 1]))
    x, y = np.meshgrid(1 + 2 * nodes, -3 + 6 * nodes)
    assert_close(points[order], np.column_stack((x.ravel(), y.ravel())))
    assert_close(fe.JxW[order], 12 * np.outer(weights, weights).ravel())
    assert_close(fe.JxW.sum(), 12)


@pytest.mark.parametrize("degree", [None, 1, 2], ids=["custom", "iterated-Q1", "iterated-Q2"])
def test_whole_faces_and_subfaces_use_reference_line_rules(degree):
    V = rectangle(refined=True)
    cells = {cell.id: cell for cell in V.active_cells()}
    coarse, face = next((cell, f) for cell in cells.values() for f, side in enumerate(cell.faces())
                        if side.n_children)
    if degree is None:
        nodes = np.array([0.8, 0.2])
        weights = np.array([0.4, 0.6])
        rule = d.Quadrature(nodes[:, None], weights)
    else:
        rule, nodes, weights = iterated_trapezoid(degree)

    fv = d.FEFaceValues(V, rule)
    sv = d.FESubfaceValues(V, rule)
    explicit = d.FESubfaceValues(V.triangulation.get_default_mapping(), V.finite_element, rule)
    u = d.Function(V)
    u.assign(polynomial(*d.DoFTools.map_dofs_to_support_points(V.dof_handler).T))
    del rule
    del V
    gc.collect()

    def check(evaluator, y0, length, normal):
        points = evaluator.quadrature_points
        indices = slice(None) if degree is None else np.argsort(points[:, 1])
        assert_close(points[indices], np.column_stack((np.full(len(nodes), 3), y0 + length * nodes)))
        assert_close(evaluator.JxW[indices], length * weights)
        assert_close(evaluator.normal_vectors, np.tile((normal, 0), (len(nodes), 1)))
        assert evaluator.shape_values.shape == (len(nodes), 9)
        assert_close(evaluator.shape_values.sum(axis=1), 1)
        assert_close(evaluator.get_function_values(u), polynomial(*points.T))

    fv.reinit(coarse, face)
    check(fv, -3, 6, 1)
    measure = fv.JxW.sum()
    children = 0.0
    for subface in range(coarse.face(face).n_children):
        fine = cells[coarse.neighbor_child_on_subface(face, subface).id]
        fine_face = next(f for f in range(len(fine.faces())) if fine.neighbor_is_coarser(f))
        y0 = -3 + 3 * subface
        fv.reinit(fine, fine_face)
        check(fv, y0, 3, -1)
        sv.reinit(coarse, face, subface)
        check(sv, y0, 3, 1)
        explicit.reinit(coarse.triangulation_cell(), face, subface)
        assert_close(explicit.quadrature_points, sv.quadrature_points)
        assert_close(explicit.JxW, sv.JxW)
        children += sv.JxW.sum()
    assert_close(children, measure)


def test_triangle_volume_and_line_faces_resolve_independently():
    V = rectangle(triangles=True)
    cell = next(iter(V.active_cells()))
    reference = np.array([[0.5, 0.1], [0.1, 0.6], [0.2, 0.2]])
    weights = np.array([0.1, 0.25, 0.15])
    vertices = np.asarray(cell.vertices)
    jacobian = vertices[1:] - vertices[0]
    fe = d.FEValues(V, d.Quadrature(reference, weights))
    fe.reinit(cell)
    assert_close(fe.quadrature_points, vertices[0] + reference @ jacobian)
    assert_close(fe.JxW, abs(np.linalg.det(jacobian)) * weights)
    assert_close(fe.JxW.sum(), cell.measure)

    line = d.FEFaceValues(V, d.QTrapezoid())
    for face, vertices_on_face in enumerate(((0, 1), (1, 2), (2, 0))):
        line.reinit(cell, face)
        endpoints = vertices[list(vertices_on_face)]
        assert_close(np.unique(line.quadrature_points, axis=0), np.unique(endpoints, axis=0))
        assert_close(line.JxW, np.full(2, np.linalg.norm(endpoints[0] - endpoints[1]) / 2))
    for rule, message in (
        (d.QGaussLobatto(2), "tensor-product quadrature is incompatible"),
        (d.QIterated(d.QTrapezoid(), 3), "requires a positive-dimensional hypercube"),
    ):
        with pytest.raises(ValueError, match=message):
            d.FEValues(V, rule).reinit(cell)


def test_explicit_quadrature_requires_the_entity_dimension():
    V = rectangle(refined=True)
    coarse, face = next((cell, f) for cell in V.active_cells() for f, side in enumerate(cell.faces())
                        if side.n_children)
    line = d.Quadrature([[0.2]], [1])
    square = d.Quadrature([[0.2, 0.8]], [1])
    with pytest.raises(ValueError, match="dimension 2, got 1"):
        d.FEValues(V, line).reinit(coarse)
    with pytest.raises(ValueError, match="dimension 1, got 2"):
        d.FEFaceValues(V, square).reinit(coarse, face)
    with pytest.raises(ValueError, match="dimension 1, got 2"):
        d.FESubfaceValues(V, square).reinit(coarse, face, 0)
