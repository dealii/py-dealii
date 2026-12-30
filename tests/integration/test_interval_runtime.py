"""Closed-form checks for the native interval runtime and its 2D compatibility."""

import numpy as np
import pytest
import ufl

import dealii as d


TOL = 1e-12


@pytest.fixture
def interval():
    pytest.importorskip("dealii._native")
    return d.Dimensions(1)


def _degrees_of_freedom(api, space):
    points = api.DoFTools.map_dofs_to_support_points(space.dof_handler)
    assert points.shape == (space.n_dofs, 1)
    assert not points.flags.writeable
    return np.argsort(points[:, 0]), points[:, 0]


def _dense(matrix, order):
    return np.array([[matrix.el(int(i), int(j)) for j in order] for i in order])


def _poisson_forms(space, forcing=2):
    trial, test = ufl.TrialFunction(space), ufl.TestFunction(space)
    dx = ufl.dx(domain=space.triangulation)
    assert ufl.grad(trial).ufl_shape == (1,)
    return ufl.inner(ufl.grad(trial), ufl.grad(test)) * dx, forcing * test * dx


def _reference_system(cells, degree):
    # Local nodes are ordered by position. These integrals use the exact
    # derivatives of the linear or quadratic Lagrange basis on [0, 1].
    h = 1 / cells
    if degree == 1:
        stiffness = np.array([[1, -1], [-1, 1]]) / h
        load = h * np.ones(2)
    else:
        stiffness = np.array([[7, -8, 1], [-8, 16, -8], [1, -8, 7]]) / (3 * h)
        load = h * np.array([1, 4, 1]) / 3

    size = cells * degree + 1
    matrix, rhs = np.zeros((size, size)), np.zeros(size)
    for cell in range(cells):
        nodes = slice(cell * degree, (cell + 1) * degree + 1)
        matrix[nodes, nodes] += stiffness
        rhs[nodes] += load
    return matrix, rhs


@pytest.mark.parametrize("degree", [1, 2])
def test_interval_poisson(interval, degree, tmp_path):
    explicit = d.Dimensions(1, 1)
    assert explicit == interval
    tria = interval.Triangulation()
    with pytest.raises(ValueError, match="triangulation is empty"):
        tria.ufl_domain()
    with pytest.raises(ValueError, match="left < right"):
        interval.GridGenerator.hyper_cube(tria, 1., 0.)
    with pytest.raises(ValueError, match="positive integer subdivision counts"):
        interval.GridGenerator.subdivided_hyper_rectangle(tria, [2, 2], (0.,), (1.,))
    interval.GridGenerator.hyper_cube(tria, colorize=True)
    tria.refine_global(2)
    cells = tria.n_active_cells()
    assert cells == 4 and tria.boundary_ids() == [0, 1]
    assert (tria.dim, tria.spacedim) == (1, 1)
    assert tria.ufl_domain().ufl_cell() == ufl.interval
    assert isinstance(tria.get_default_mapping(), explicit.Mapping)
    expected_matrix, expected_load = _reference_system(cells, degree)

    element = explicit.FE_Q(degree)
    handler = explicit.DoFHandler(tria)
    handler.distribute_dofs(element)
    assert (handler._handle.dim, handler._handle.spacedim) == (1, 1)
    assert (element.dim, element.spacedim) == (1, 1)
    assert element.n_dofs_per_cell() == degree + 1
    native_space = explicit.FunctionSpace(tria, element, handler)
    convenient = interval.FunctionSpace(tria, "Lagrange", degree)
    assert native_space.finite_element is element and native_space.dof_handler is handler
    assert convenient.ufl_element() == native_space.ufl_element()
    forcing = interval.Constant(tria, 2.)

    for space in (native_space, convenient):
        assert space.ufl_domain() is tria.ufl_domain()
        assert space.ufl_element().reference_value_shape == ()
        assert space.n_dofs == handler.n_dofs() == degree * cells + 1
        order, points = _degrees_of_freedom(explicit, space)
        np.testing.assert_allclose(points[order], np.linspace(0, 1, space.n_dofs), atol=TOL)
        x = ufl.SpatialCoordinate(tria)
        assert x.ufl_shape == (1,) and ufl.grad(x).ufl_shape == (1, 1)
        dx = ufl.dx(domain=tria)
        options = dict(mapping=explicit.MappingQ1(), quadrature=interval.QGauss(3), cache_dir=tmp_path)
        assert interval.assemble(1 * dx, **options) == pytest.approx(1, abs=TOL)
        assert interval.assemble(x[0] ** 4 * dx, **options) == pytest.approx(1 / 5, abs=TOL)

        a, load = _poisson_forms(space, forcing)
        bound = explicit.bind_form(a, cache_dir=tmp_path)
        raw = interval.assemble(bound, **options)
        assert (raw.dim, raw.spacedim) == (1, 1)
        np.testing.assert_allclose(_dense(raw, order), expected_matrix, atol=TOL, rtol=0)
        np.testing.assert_allclose(interval.assemble(load, **options)[order], expected_load,
                                   atol=TOL, rtol=0)

        bcs = [explicit.DirichletBC(space, 0.0, marker) for marker in (0, 1)]
        system = explicit.assemble_system(a, load, bcs, cache_dir=tmp_path)
        assert (system.constraints.dim, system.constraints.spacedim) == (1, 1)
        assert [system.constraints.is_constrained(int(i)) for i in order] == (
            [True] + [False] * (space.n_dofs - 2) + [True]
        )
        matrix = _dense(system.matrix, order)
        np.testing.assert_allclose(matrix[1:-1, 1:-1], expected_matrix[1:-1, 1:-1],
                                   atol=TOL, rtol=0)
        np.testing.assert_allclose(system.rhs[order][1:-1], expected_load[1:-1], atol=TOL, rtol=0)
        u = interval.Function(space)
        report = interval.solve(system, u, backend="gmres")
        assert report.converged
        np.testing.assert_allclose(u.snapshot()[1], points * (1 - points), atol=TOL, rtol=0)

        if degree == 2:
            error = u - x[0] * (1 - x[0])
            assert interval.assemble(error**2 * dx, **options) < TOL**2
            assert interval.assemble(ufl.grad(error)[0]**2 * dx, **options) < TOL**2

        # Distinct inhomogeneities identify the endpoint markers and test lifting.
        bcs = [interval.DirichletBC(space, 1.0, 0), interval.DirichletBC(space, 3.0, 1)]
        constraints = interval.prepare_constraints(space, bcs)
        prescribed = interval.apply_constraints(constraints, np.zeros(space.n_dofs))
        np.testing.assert_allclose(prescribed[order], [1., *([0.] * (space.n_dofs - 2)), 3.],
                                   atol=TOL, rtol=0)
        updated = interval.update_constraints(constraints, prescribed, np.ones(space.n_dofs),
                                              step=0.5)
        np.testing.assert_allclose(updated[order][[0, -1]], [1., 3.], atol=TOL, rtol=0)
        report = interval.solve(a == load, u, bcs, backend="gmres", **options)
        assert report.converged
        np.testing.assert_allclose(u.snapshot()[1], 1 + 2 * points + points * (1 - points),
                                   atol=TOL, rtol=0)


def test_q1_refinement_alternates_with_default_square_solve(interval, tmp_path):
    def solve_square():
        assert d.Dimensions(2).Triangulation is d.Triangulation
        assert d.Dimensions(2).FE_Q is d.FE_Q and d.FE_Q is not interval.FE_Q
        square = d.Triangulation()
        d.GridGenerator.subdivided_hyper_rectangle(square, [2, 2], (0., 0.), (1., 1.))
        assert ufl.SpatialCoordinate(square).ufl_shape == (2,)
        space = d.FunctionSpace(square, "Q", 1)
        trial, test = ufl.TrialFunction(space), ufl.TestFunction(space)
        a = ufl.inner(ufl.grad(trial), ufl.grad(test)) * ufl.dx
        u = d.Function(space)
        bc = d.DirichletBC(space, 0., "on_boundary")
        assert d.solve(a == test * ufl.dx, u, [bc], backend="gmres",
                       cache_dir=tmp_path).converged
        np.testing.assert_allclose(np.sort(u.snapshot()[1]), [0.] * 8 + [3 / 32],
                                   atol=TOL, rtol=0)

    tria = interval.Triangulation()
    interval.GridGenerator.subdivided_hyper_rectangle(tria, [2], (0.,), (1.,))
    assert tria.boundary_ids() == [0, 1]
    errors = []
    for cells in (2, 4, 8):
        solve_square()
        space = interval.FunctionSpace(tria, "Q", 1)
        a, load = _poisson_forms(space)
        u = interval.Function(space)
        bc = interval.DirichletBC(space, 0., "on_boundary")
        assert interval.solve(a == load, u, [bc], backend="gmres", cache_dir=tmp_path).converged
        x = ufl.SpatialCoordinate(tria)[0]
        error = u - x * (1 - x)
        dx = ufl.dx(domain=tria)
        options = dict(quadrature=interval.QGauss(3), cache_dir=tmp_path)
        l2_squared = interval.assemble(error**2 * dx, **options)
        h1_squared = interval.assemble(ufl.grad(error)[0]**2 * dx, **options)
        np.testing.assert_allclose([l2_squared, h1_squared],
                                   [1 / (30 * cells**4), 1 / (3 * cells**2)], atol=TOL, rtol=0)
        errors.append(np.sqrt([l2_squared, h1_squared]))
        tria.refine_global(1)
        with pytest.raises(ValueError, match="stale after a triangulation change"):
            u.snapshot()
    np.testing.assert_allclose(np.array(errors[:-1]) / errors[1:], [[4., 2.], [4., 2.]],
                               atol=1e-10, rtol=0)
    solve_square()


def test_singleton_vector_and_dimension_diagnostics(interval, tmp_path):
    tria = interval.Triangulation()
    interval.GridGenerator.subdivided_hyper_rectangle(tria, [2], (0.,), (1.,), colorize=True)
    assert tria.boundary_ids() == [0, 1]
    vector = interval.VectorFunctionSpace(tria, "Q", 1)
    assert isinstance(vector.finite_element, interval.FESystem)
    scalar = interval.FunctionSpace(tria, vector.finite_element, vector.dof_handler)
    trial, test = ufl.TrialFunction(vector), ufl.TestFunction(vector)
    assert trial.ufl_shape == (1,) and ufl.grad(test).ufl_shape == (1, 1)
    assert ufl.TrialFunction(scalar).ufl_shape == ()
    assert vector.ufl_element() != scalar.ufl_element()
    a = (ufl.inner(ufl.grad(trial), ufl.grad(test)) + ufl.inner(trial, test)) * ufl.dx
    u = interval.Function(vector)
    with pytest.raises(ValueError, match="one finite value per component"):
        interval.DirichletBC(vector, 1., "on_boundary")
    bc = interval.DirichletBC(vector, [1.], "on_boundary")
    load = test[0] * ufl.dx
    assert interval.solve(a == load, u, [bc], backend="gmres", cache_dir=tmp_path).converged
    np.testing.assert_allclose(u.snapshot()[1], 1., atol=TOL, rtol=0)

    with pytest.raises(NotImplementedError, match=r"FEFaceValues.*\(1, 1\)"):
        interval.FEFaceValues(vector, interval.QGauss(1))
    with pytest.raises(NotImplementedError, match=r"nonlinear solve.*\(1, 1\)"):
        interval.solve(load == 0, u, cache_dir=tmp_path)
    with pytest.raises(NotImplementedError, match=r"apply.*\(1, 1\)"):
        interval.apply(a, u, cache_dir=tmp_path)
    with pytest.raises(NotImplementedError, match=r"active_cells.*\(1, 1\)"):
        tria.active_cells()
    with pytest.raises(ValueError, match=r"DoFHandler expects dimensions \(2, 2\), got \(1, 1\)"):
        d.DoFHandler(tria)
    with pytest.raises(ValueError, match=r"assemble expects dimensions \(2, 2\), got \(1, 1\)"):
        d.assemble(a, cache_dir=tmp_path)
    with pytest.raises(ValueError, match=r"assemble expects dimensions \(1, 1\), got \(2, 2\)"):
        interval.assemble(a, mapping=d.MappingQ1(), cache_dir=tmp_path)
