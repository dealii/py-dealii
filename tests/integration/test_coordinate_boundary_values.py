"""Exercise scalar coordinate data through the public UFL assembly path."""

import numpy as np
import pytest
import ufl

import dealii as d

pytest.importorskip("dealii._native")


def square_space(api, degree):
    tria = api.Triangulation()
    api.GridGenerator.subdivided_hyper_rectangle(
        tria, [2, 2], (0., 0.), (1., 1.), colorize=True,
    )
    return api.FunctionSpace(tria, "Q", degree)


@pytest.mark.parametrize("degree", [1, 2])
def test_coordinate_trace_and_lifting(tmp_path, monkeypatch, degree):
    s = d.Dimensions(2)
    V = square_space(s, degree)
    x = ufl.SpatialCoordinate(V.triangulation)
    g = ufl.dot(x, x)
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
    L = -4 * v * ufl.dx
    right = s.DirichletBC(V, g, 1)
    assert right.value is g

    def forbid_default(owner):
        pytest.fail("Boundary interpolation must use the explicit mapping")

    mapping = s.MappingQ1()
    monkeypatch.setattr(s.Triangulation, "get_default_mapping", forbid_default)
    options = dict(mapping=mapping, cache_dir=tmp_path, quadrature=s.QGauss(3))
    system = s.assemble_system(a, L, [right], **options)
    constraints = s.prepare_constraints(V, [right], mapping=mapping)
    selected = np.array([constraints.is_constrained(i) for i in range(V.n_dofs)])
    assert selected.sum() == 2 * degree + 1
    state = np.arange(V.n_dofs, dtype=float)
    reconstructed = s.apply_constraints(constraints, state)
    np.testing.assert_array_equal(reconstructed[~selected], state[~selected])
    np.testing.assert_allclose(
        np.sort(reconstructed[selected]), 1 + np.linspace(0, 1, 2 * degree + 1)**2,
        atol=1e-14, rtol=0,
    )
    np.testing.assert_allclose(system.constraints.distribute(state), reconstructed, atol=1e-14)

    u = s.Function(V)
    bc = s.DirichletBC(V, g, "on_boundary")
    assert s.solve(a == L, u, [bc], backend="gmres", **options).converged
    nodes = np.linspace(0, 1, 2 * degree + 1)
    exact = (nodes[:, None]**2 + nodes**2).ravel()
    np.testing.assert_allclose(np.sort(u.snapshot()[1]), np.sort(exact), atol=1e-11, rtol=0)


def test_coordinate_trace_on_triangular_space():
    s = d.Dimensions(2)
    tria = s.Triangulation()
    s.GridGenerator.subdivided_hyper_rectangle_with_simplices(
        tria, [2, 2], (0., 0.), (1., 1.), colorize=True,
    )
    V = s.FunctionSpace(tria, "Lagrange", 2)
    x = ufl.SpatialCoordinate(tria)
    right = s.DirichletBC(V, ufl.inner(x, x), 1)
    mapping = tria.get_default_mapping()
    constraints = s.prepare_constraints(V, [right], mapping=mapping)
    prescribed = [constraints.inhomogeneity(i) for i in range(V.n_dofs)
                  if constraints.is_constrained(i)]
    np.testing.assert_allclose(np.sort(prescribed), 1 + np.linspace(0, 1, 5)**2,
                               atol=1e-14, rtol=0)
    with pytest.raises(ValueError, match="mapping.*reference cell"):
        s.prepare_constraints(V, [right], mapping=s.MappingQ1())


def test_coordinate_evaluation_timing_selection_and_corners():
    s = d.Dimensions(2)
    V = square_space(s, 2)
    x, y = ufl.SpatialCoordinate(V.triangulation)
    # The expression is singular on the left edge, outside the selected trace.
    right = s.DirichletBC(V, 1 / x + y**2, 1)
    bottom = s.DirichletBC(V, x**2, 2)
    constraints = s.prepare_constraints(V, [right, bottom])
    assert sum(constraints.is_constrained(i) for i in range(V.n_dofs)) == 9
    with pytest.raises(ValueError, match="conflicting Dirichlet values"):
        s.prepare_constraints(V, [right, s.DirichletBC(V, 0., 2)])

    everywhere = s.DirichletBC(V, 1 / x, "on_boundary")
    with pytest.raises(ValueError, match="finite and real at boundary point"):
        s.prepare_constraints(V, [everywhere])
    complex_on_right = s.DirichletBC(V, (-x)**0.5, 1)
    with pytest.raises(ValueError, match="finite and real at boundary point"):
        s.prepare_constraints(V, [complex_on_right])
    with pytest.raises(ValueError, match="unknown Dirichlet boundary ID"):
        s.prepare_constraints(V, [s.DirichletBC(V, x, 12)])


def test_coordinate_expression_validation_and_stale_handlers():
    s = d.Dimensions(2)
    V = square_space(s, 1)
    tria = V.triangulation
    x = ufl.SpatialCoordinate(tria)
    other = square_space(s, 1)
    y = ufl.SpatialCoordinate(other.triangulation)
    for expr, message in [
        (x, "scalar"),
        (x[ufl.Index()], "free indices"),
        (y[0], "space's triangulation"),
        (x[0] + y[0], "space's triangulation"),
        (ufl.TrialFunction(V), "form arguments"),
        (s.Function(V), "terminal Function"),
        (s.Constant(tria, 2.), "terminal Constant"),
        (ufl.CellDiameter(tria), "terminal CellDiameter"),
        (ufl.as_ufl(float("inf")), "finite real literals"),
        (ufl.sin(x[0]), "operation Sin"),
    ]:
        with pytest.raises(ValueError, match=message):
            s.DirichletBC(V, expr, "on_boundary")
    vector = s.VectorFunctionSpace(tria, "Q", 1)
    with pytest.raises(ValueError, match="one finite value per component"):
        s.DirichletBC(vector, x[0], 0)

    bc = s.DirichletBC(V, x[0], 0)
    same_grid = s.FunctionSpace(tria, "Q", 1)
    with pytest.raises(ValueError, match="system's DoF handler"):
        s.prepare_constraints(same_grid, [bc])
    constraints = s.prepare_constraints(V, [bc])
    V.dof_handler.distribute_dofs(V.finite_element)
    with pytest.raises(ValueError, match="stale"):
        s.prepare_constraints(V, [bc])
    with pytest.raises(ValueError, match="stale"):
        constraints.is_constrained(0)
    fresh = s.FunctionSpace(tria, V.finite_element, V.dof_handler)
    with pytest.raises(ValueError, match="stale"):
        s.prepare_constraints(fresh, [bc])
