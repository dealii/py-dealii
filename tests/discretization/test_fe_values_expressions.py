"""Sample one UFL coefficient in local NumPy and global variational assembly."""

import gc
from weakref import ref

import numpy as np
import pytest
import ufl


d = pytest.importorskip("dealii")
pytest.importorskip("dealii._native")

from dealii.binding import expressions


@pytest.fixture(autouse=True)
def isolate_kernels(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))


def _diffusivity(tria):
    x = ufl.SpatialCoordinate(tria)
    return ufl.conditional(ufl.lt(ufl.dot(x, x), 0.25), 20.0, 1.0)


def _q1_geometry(vertices):
    """Compute physical two-point Gauss data from the Q1 map in NumPy."""
    nodes, weights = np.polynomial.legendre.leggauss(2)
    nodes, weights = (1 + nodes) / 2, weights / 2
    points = np.column_stack((np.tile(nodes, 2), np.repeat(nodes, 2)))
    corners = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    factors = np.where(corners, points[:, None, :], 1 - points[:, None, :])
    signs = 2 * corners - 1
    gradients = np.stack((factors[:, :, 1] * signs[:, 0], factors[:, :, 0] * signs[:, 1]), axis=-1)
    jacobians = np.einsum("ia,qib->qab", vertices, gradients)
    assert np.all(np.linalg.det(jacobians) > 0)
    return (
        factors.prod(axis=2) @ vertices,
        gradients @ np.linalg.inv(jacobians),
        np.outer(weights, weights).ravel() * np.linalg.det(jacobians),
    )


@pytest.mark.parametrize("geometry", ["unit-square", "hyper-ball"])
def test_coordinate_diffusivity_matches_independent_local_and_global_operators(geometry, tmp_path):
    s = d.Dimensions(2)
    tria = s.Triangulation()
    if geometry == "unit-square":
        s.GridGenerator.hyper_cube(tria)
    else:
        s.GridGenerator.hyper_ball(tria)
    V = s.FunctionSpace(tria, "Q", 1)
    coefficient = _diffusivity(tria)
    rule, mapping = s.QGauss(2), s.MappingQ1()
    fe = s.FEValues(V, rule, mapping=mapping)
    expected_global = np.zeros((V.n_dofs, V.n_dofs))
    actual_global = np.zeros_like(expected_global)
    distorted_cells = 0
    for cell in V.active_cells():
        fe.reinit(cell)
        vertices = np.asarray(cell.vertices)
        distorted_cells += not np.allclose(vertices[0] + vertices[3], vertices[1] + vertices[2])
        points, gradients, weights = _q1_geometry(vertices)
        expected = np.where(np.sum(points**2, axis=1) < 0.25, 20.0, 1.0)
        if geometry == "unit-square":
            assert np.count_nonzero(expected == 20.0) == 1
        samples = fe.evaluate(coefficient)
        assert samples.shape == (4,) and samples.dtype == np.float64
        np.testing.assert_array_equal(samples, expected)
        np.testing.assert_allclose(fe.quadrature_points, points, atol=2e-13, rtol=2e-13)
        actual = np.einsum("q,qid,qjd->ij", samples * fe.JxW,
                           fe.shape_gradients, fe.shape_gradients)
        local = np.einsum("q,qid,qjd->ij", expected * weights, gradients, gradients)
        np.testing.assert_allclose(actual, local, atol=2e-13, rtol=2e-13)
        indices = np.ix_(cell.dof_indices, cell.dof_indices)
        expected_global[indices] += local
        actual_global[indices] += actual
    if geometry == "hyper-ball":
        assert tria.n_active_cells() > 1 and distorted_cells > 0
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = coefficient * ufl.dot(ufl.grad(u), ufl.grad(v)) * ufl.dx
    assembled = s.assemble(a, mapping=mapping, quadrature=rule, cache_dir=tmp_path)
    matrix = np.array([[assembled.el(i, j) for j in range(V.n_dofs)] for i in range(V.n_dofs)])
    np.testing.assert_allclose(actual_global, expected_global, atol=2e-13, rtol=2e-13)
    np.testing.assert_allclose(matrix, expected_global, atol=2e-13, rtol=2e-13)


def test_exact_strict_threshold_with_explicit_constructor():
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [1, 1], (0, -0.5), (1, 0.5))
    fe = d.FEValues(d.MappingQ1(), d.FE_Q(1), d.QGauss(1), flags=d.update_quadrature_points)
    fe.reinit(next(iter(tria.active_cells())))
    np.testing.assert_array_equal(fe.quadrature_points, [[0.5, 0.0]])
    np.testing.assert_array_equal(fe.evaluate(_diffusivity(tria)), [1.0])
    np.testing.assert_array_equal(fe.evaluate(ufl.as_ufl(3.0)), [3.0])


def test_smooth_expression_on_triangle_uses_actual_quadrature_count():
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(tria, [1, 1], (1, -2), (3, 5))
    V = d.FunctionSpace(tria, "Lagrange", 1)
    fe = d.FEValues(V, d.QGauss(3), flags=d.update_quadrature_points)
    x = ufl.SpatialCoordinate(tria)
    expression = 3 * x[1] - 2 * x[0] + x[0] * x[1]
    for cell in tria.active_cells():
        fe.reinit(cell)
        a, b = fe.quadrature_points.T
        samples = fe.evaluate(expression)
        assert samples.shape == (7,)
        np.testing.assert_allclose(samples, 3 * b - 2 * a + a * b, atol=2e-13, rtol=2e-13)


def test_one_batch_per_cell_and_snapshots_survive_reinit_and_destruction(monkeypatch):
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [2, 1], (0, 0), (2, 1))
    V = d.FunctionSpace(tria, "Q", 1)
    fe = d.FEValues(V, d.QGauss(2))
    x = ufl.SpatialCoordinate(tria)
    expression = 5 * x[1] - x[0]
    calls = []

    def count(name):
        original = getattr(expressions, name)

        def counted(*args, **kwargs):
            calls.append(name)
            return original(*args, **kwargs)

        monkeypatch.setattr(expressions, name, counted)

    count("lower_expression")
    count("compile_kernel")
    batch = expressions.Kernel.evaluate_batch

    def counted_batch(self, points):
        calls.append(("batch", points.shape))
        return batch(self, points)

    monkeypatch.setattr(expressions.Kernel, "evaluate_batch", counted_batch)
    snapshots = []
    for cell in V.active_cells():
        fe.reinit(cell)
        sample = fe.evaluate(expression)
        points = fe.quadrature_points
        snapshots.append((sample, 5 * points[:, 1] - points[:, 0]))
    assert calls == ["lower_expression", "compile_kernel", ("batch", (4, 2)), ("batch", (4, 2))]
    assert not np.array_equal(snapshots[0][0], snapshots[1][0])
    mesh_ref = ref(tria)
    del fe, cell, V, tria, x, expression
    gc.collect()
    assert mesh_ref() is None
    for sample, expected in snapshots:
        assert not sample.flags.writeable
        with pytest.raises(ValueError):
            sample.setflags(write=True)
        np.testing.assert_allclose(sample, expected, atol=2e-13, rtol=2e-13)


def test_expression_diagnostics_and_recovery():
    tria, other = d.Triangulation(), d.Triangulation()
    for mesh in (tria, other):
        d.GridGenerator.hyper_cube(mesh)
    V = d.FunctionSpace(tria, "Q", 1)
    cell = next(iter(V.active_cells()))
    rule = d.QGauss(2)
    fe = d.FEValues(V, rule)
    x = ufl.SpatialCoordinate(tria)
    with pytest.raises(RuntimeError, match="reinit"):
        fe.evaluate(x[0])
    disabled = d.FEValues(V, rule, flags=d.update_values)
    disabled.reinit(cell)
    with pytest.raises(RuntimeError, match="update_quadrature_points"):
        disabled.evaluate(x[0])

    fe.reinit(cell)
    equal_id = ufl.Mesh(tria.ufl_domain().ufl_coordinate_element(), ufl_id=tria.ufl_domain().ufl_id())
    for unsupported, message in (
        (ufl.SpatialCoordinate(other)[0], "current cell's triangulation"),
        (ufl.SpatialCoordinate(equal_id)[0], "current cell's triangulation"),
        (x, "scalar"),
        (ufl.Identity(2), "scalar"),
        (x[ufl.Index()], "free indices"),
        (d.Function(V) + x[0], "Field dependencies"),
        (ufl.Constant(tria) * x[0], "Unbound constant"),
        (ufl.TrialFunction(V), "trial or test"),
        (ufl.TestFunction(V), "trial or test"),
        (x[0] * ufl.dx, "without integrals"),
        ((x[0] * ufl.dx).integrals()[0], "without integrals"),
        (ufl.dx, "without integrals"),
        (1j * x[0], "real scalar"),
        (ufl.FacetNormal(tria)[0], "FacetNormal"),
    ):
        with pytest.raises(ValueError, match=message):
            fe.evaluate(unsupported)
    with pytest.raises(FloatingPointError, match="batch lane 1"):
        fe.evaluate(ufl.ln(0.5 - x[0]))
    expression = x[0] + 1
    np.testing.assert_array_equal(fe.evaluate(expression), 1 + fe.quadrature_points[:, 0])

    # Explicit FEValues may rebind a compatible geometry cell from another mesh.
    # A cached symbolic expression must still be checked against the new owner.
    explicit = d.FEValues(d.MappingQ1(), V.finite_element, rule)
    explicit.reinit(next(iter(other.active_cells())))
    with pytest.raises(ValueError, match="current cell's triangulation"):
        explicit.evaluate(expression)
    explicit.reinit(cell)
    np.testing.assert_array_equal(explicit.evaluate(expression), fe.evaluate(expression))

    tria.refine_global(1)
    with pytest.raises(ValueError, match="mesh changed"):
        fe.evaluate(expression)
    with pytest.raises(ValueError, match="stale after a triangulation change"):
        explicit.evaluate(expression)
    explicit.reinit(next(iter(tria.active_cells())))
    np.testing.assert_array_equal(explicit.evaluate(expression), 1 + explicit.quadrature_points[:, 0])
