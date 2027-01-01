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
    trace = s.VectorTools.interpolate_boundary_values(V.dof_handler, 1, g, mapping=mapping)
    system = s.assemble_system(a, L, [right], **options)
    constraints = s.prepare_constraints(V, [right], mapping=mapping)
    selected = np.array([constraints.is_constrained(i) for i in range(V.n_dofs)])
    assert selected.sum() == 2 * degree + 1
    assert set(trace) == set(np.flatnonzero(selected))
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
    assert s.solve(a == L, u, [bc], solver="gmres", **options).converged
    nodes = np.linspace(0, 1, 2 * degree + 1)
    exact = (nodes[:, None]**2 + nodes**2).ravel()
    np.testing.assert_allclose(np.sort(u.snapshot()[1]), np.sort(exact), atol=1e-11, rtol=0)


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("family", ["P", "Q"])
def test_shared_trace_by_global_dof(tmp_path, family, degree):
    s = d.Dimensions(2)
    tria = s.Triangulation()
    generate = (
        s.GridGenerator.subdivided_hyper_rectangle_with_simplices
        if family == "P" else s.GridGenerator.subdivided_hyper_rectangle
    )
    generate(tria, [2, 2], (0., 0.), (1., 1.), colorize=True)
    V = s.FunctionSpace(tria, family, degree)
    dh = V.dof_handler
    x = ufl.SpatialCoordinate(tria)
    g = ufl.dot(x, x)
    mapping = s.MappingQ1() if family == "Q" else tria.get_default_mapping()
    points = s.DoFTools.map_dofs_to_support_points(dh, mapping=mapping)
    expected = np.sum(points**2, axis=1)
    interpolate = s.VectorTools.interpolate_boundary_values
    selected = set()
    for boundary in tria.boundary_ids():
        axis, side = divmod(boundary, 2)
        dofs = np.flatnonzero(np.isclose(points[:, axis], side, rtol=0, atol=1e-14))
        trace = interpolate(dh, boundary, g, mapping=mapping)
        assert list(trace) == dofs.tolist()
        np.testing.assert_allclose(list(trace.values()), expected[dofs], atol=1e-14, rtol=0)
        assert dict(interpolate(dh, boundary, 2.)) == dict.fromkeys(dofs, 2.)
        constraints = s.prepare_constraints(V, [s.DirichletBC(V, g, boundary)])
        assert {i for i in range(V.n_dofs) if constraints.is_constrained(i)} == set(trace)
        np.testing.assert_allclose(
            [constraints.inhomogeneity(i) for i in dofs], expected[dofs], atol=1e-14, rtol=0,
        )
        selected.update(trace)

    with pytest.raises(ValueError, match="unknown Dirichlet boundary ID"):
        interpolate(dh, 99, g)
    with pytest.raises(ValueError, match="finite and real at boundary point"):
        interpolate(dh, 0, 1 / x[0])

    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
    L = -4 * v * ufl.dx
    options = dict(mapping=mapping, cache_dir=tmp_path, quadrature=s.QGauss(3))
    bc = s.DirichletBC(V, g, "on_boundary")
    system = s.assemble_system(a, L, [bc], **options)
    assert {i for i in range(V.n_dofs) if system.constraints.is_constrained(i)} == selected
    fixed = np.array(sorted(selected))
    free = np.setdiff1d(np.arange(V.n_dofs), fixed)
    lift = np.zeros(V.n_dofs)
    lift[fixed] = expected[fixed]
    raw_matrix, raw_rhs = s.assemble(a, **options), s.assemble(L, **options)
    lifted_rhs = raw_rhs - raw_matrix.vmult(lift)
    np.testing.assert_allclose(system.rhs[free], lifted_rhs[free], atol=1e-12, rtol=0)

    u = s.Function(V)
    assert s.solve(a == L, u, [bc], solver="gmres", **options).converged
    reconstructed = u.snapshot()[1]
    np.testing.assert_allclose(reconstructed[fixed], expected[fixed], atol=1e-14, rtol=0)
    residual = raw_matrix.vmult(reconstructed) - raw_rhs
    np.testing.assert_allclose(residual[free], 0., atol=1e-11, rtol=0)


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
        (s.Function(V) + x[0], "terminal Function"),
        (s.Constant(tria, 2.), "terminal Constant"),
        (ufl.CellDiameter(tria), "terminal CellDiameter"),
        (ufl.as_ufl(float("inf")), "finite real literals"),
        (ufl.sin(x[0]), "operation Sin"),
    ]:
        with pytest.raises(ValueError, match=message):
            s.DirichletBC(V, expr, "on_boundary")
    vector = s.VectorFunctionSpace(tria, "Q", 1)
    with pytest.raises(ValueError, match="vector Dirichlet expression must have shape"):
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


def test_hexahedral_q1_coordinate_trace():
    s = d.Dimensions(3)
    tria = s.Triangulation()
    s.GridGenerator.subdivided_hyper_rectangle(
        tria, [2, 2, 2], (0., 0., 0.), (1., 1., 1.), colorize=True,
    )
    V = s.FunctionSpace(tria, "Q", 1)
    x = ufl.SpatialCoordinate(tria)
    g = ufl.dot(x, x)
    mapping = s.MappingQ1()
    points = s.DoFTools.map_dofs_to_support_points(V.dof_handler, mapping=mapping)
    face = np.flatnonzero(points[:, 2] == 1.)
    interpolate = s.VectorTools.interpolate_boundary_values
    trace = interpolate(V.dof_handler, 5, g, mapping=mapping)
    assert dict(interpolate(V.dof_handler, 5, 1.25)) == dict.fromkeys(face, 1.25)
    constraints = s.prepare_constraints(V, [s.DirichletBC(V, g, 5)], mapping=mapping)
    assert len(trace) == 9
    assert list(trace) == face.tolist()
    assert {i for i in range(V.n_dofs) if constraints.is_constrained(i)} == set(trace)
    expected = np.sum(points[face]**2, axis=1)
    np.testing.assert_allclose(list(trace.values()), expected, rtol=0, atol=1e-14)
    np.testing.assert_allclose(
        [constraints.inhomogeneity(i) for i in face], expected, rtol=0, atol=1e-14,
    )
