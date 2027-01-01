"""Closed-form checks for intrinsic and embedded intervals."""

import numpy as np
import pytest
import ufl

import dealii as d
from dealii.nonlinear import NewtonSolveError
from dealii_ufl.forms import FormLoweringError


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


def _reference_system(cells, degree, reaction=0):
    # Local nodes are ordered by position. These integrals use the exact
    # derivatives of the linear or quadratic Lagrange basis on [0, 1].
    h = 1 / cells
    if degree == 1:
        stiffness = np.array([[1, -1], [-1, 1]]) / h
        mass = h * np.array([[2, 1], [1, 2]]) / 6
        load = h * np.ones(2)
    else:
        stiffness = np.array([[7, -8, 1], [-8, 16, -8], [1, -8, 7]]) / (3 * h)
        mass = h * np.array([[4, 2, -1], [2, 16, 2], [-1, 2, 4]]) / 30
        load = h * np.array([1, 4, 1]) / 3

    size = cells * degree + 1
    matrix, rhs = np.zeros((size, size)), np.zeros(size)
    for cell in range(cells):
        nodes = slice(cell * degree, (cell + 1) * degree + 1)
        matrix[nodes, nodes] += stiffness + reaction * mass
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
        report = interval.solve(system, u, solver="gmres")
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
        report = interval.solve(a == load, u, bcs, solver="gmres", **options)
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
        assert d.solve(a == test * ufl.dx, u, [bc], solver="gmres",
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
        assert interval.solve(a == load, u, [bc], solver="gmres", cache_dir=tmp_path).converged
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
    assert interval.solve(a == load, u, [bc], solver="gmres", cache_dir=tmp_path).converged
    np.testing.assert_allclose(u.snapshot()[1], 1., atol=TOL, rtol=0)

    with pytest.raises(NotImplementedError, match=r"FEFaceValues.*\(1, 1\)"):
        interval.FEFaceValues(vector, interval.QGauss(1))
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


def _dense_sine_system(points, state, old):
    nodes, weights = np.polynomial.legendre.leggauss(6)
    shape_values = np.column_stack(((1. - nodes) / 2., (1. + nodes) / 2.))
    stiffness = np.array([[1., -1.], [-1., 1.]])
    residual = np.zeros_like(state)
    tangent = np.zeros((state.size, state.size))
    for cell, length in enumerate(np.diff(points)):
        local = slice(cell, cell + 2)
        values = shape_values @ state[local]
        previous = shape_values @ old[local]
        jxw = weights * length / 2.
        residual[local] += stiffness @ state[local] / length
        residual[local] += shape_values.T @ (jxw * (np.sin(values) - np.sin(previous)))
        tangent[local, local] += stiffness / length
        tangent[local, local] += shape_values.T @ ((jxw * np.cos(values))[:, None] * shape_values)
    return residual, tangent


def test_intrinsic_interval_nonlinear_sine_reaction(interval, tmp_path):
    tria = interval.Triangulation()
    interval.GridGenerator.hyper_cube(tria)
    tria.refine_global(2)
    space = interval.FunctionSpace(tria, "Q", 1)
    field, old = interval.Function(space), interval.Function(space)
    order, coordinates = _degrees_of_freedom(interval, space)
    exact = .2 + .4 * coordinates
    old.assign(exact)
    v, p = ufl.TestFunction(space), ufl.TrialFunction(space)
    assert ufl.grad(field).ufl_shape == (1,)
    residual = (ufl.inner(ufl.grad(field), ufl.grad(v))
                + (ufl.sin(field) - ufl.sin(old)) * v) * ufl.dx
    tangent = ufl.derivative(residual, field, p)
    x = ufl.SpatialCoordinate(tria)[0]
    bcs = [interval.DirichletBC(space, .2 + .4 * x, "on_boundary")]
    constraints = interval.prepare_constraints(space, bcs)
    unconstrained = interval.prepare_constraints(space)
    options = dict(cache_dir=tmp_path, quadrature=interval.QGauss(6))

    start = interval.apply_constraints(constraints, np.full(space.n_dofs, .1))
    field.assign(start)
    raw_r, raw_j = _dense_sine_system(coordinates[order], start[order], exact[order])
    np.testing.assert_allclose(
        interval.assemble_residual(residual, unconstrained, **options)[order], raw_r, atol=1e-13,
    )
    np.testing.assert_allclose(
        _dense(interval.assemble_tangent(tangent, unconstrained, **options), order), raw_j, atol=1e-13,
    )

    free = order[1:-1]
    system = interval.assemble_nonlinear_system(tangent, residual, constraints, **options)
    matrix = system.matrix
    np.testing.assert_allclose(system.rhs[free], -raw_r[1:-1], atol=1e-13)
    np.testing.assert_allclose(_dense(matrix, free), raw_j[1:-1, 1:-1], atol=1e-13)
    direction = np.sin(np.pi * coordinates)
    direction[order[[0, -1]]] = 0.
    h = 2e-6
    field.assign(interval.update_constraints(constraints, start, direction, h))
    plus = interval.assemble_residual(residual, constraints, **options)
    field.assign(interval.update_constraints(constraints, start, direction, -h))
    minus = interval.assemble_residual(residual, constraints, **options)
    np.testing.assert_allclose(
        ((plus - minus) / (2. * h))[free], np.asarray(matrix.vmult(direction))[free], atol=2e-9,
    )

    for jacobian in (None, tangent):
        field.assign(start)
        report = interval.solve(residual == 0, field, bcs, J=jacobian, **options)
        assert report.converged and report.iterations > 0
        np.testing.assert_allclose(field.snapshot()[1], exact, rtol=0., atol=1e-10)

    changed = exact + .2 * direction
    old.assign(changed)
    reference = start[order].copy()
    for _ in range(5):
        ref_r, ref_j = _dense_sine_system(coordinates[order], reference, changed[order])
        reference[1:-1] -= np.linalg.solve(ref_j[1:-1, 1:-1], ref_r[1:-1])
    assert np.linalg.norm(reference - exact[order]) > 1e-3

    field.assign(start)
    with pytest.raises(NewtonSolveError) as failed:
        interval.solve(residual == 0, field, bcs, max_iterations=1, **options)
    assert failed.value.report.iterations == 1 and not failed.value.report.converged
    np.testing.assert_array_equal(field.snapshot()[1], failed.value.solution)
    assert np.linalg.norm(field.snapshot()[1] - start) > 1e-3

    planar_mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(planar_mesh)
    planar_space = d.FunctionSpace(planar_mesh, "Q", 1)
    planar_field = d.Function(planar_space)
    planar_v = ufl.TestFunction(planar_space)
    planar_r = (ufl.inner(ufl.grad(planar_field), ufl.grad(planar_v))
                + (ufl.sin(planar_field) - .25) * planar_v) * ufl.dx
    assert d.solve(planar_r == 0, planar_field, cache_dir=tmp_path).converged
    np.testing.assert_allclose(planar_field.snapshot()[1], np.arcsin(.25), atol=1e-9, rtol=0.)
    with pytest.raises(ValueError, match="dimensions"):
        d.Dimensions(2).assemble_residual(residual, constraints, **options)

    assert interval.solve_nonlinear(residual, field, bcs, **options).converged
    np.testing.assert_allclose(field.snapshot()[1][order], reference, rtol=0., atol=1e-9)


@pytest.fixture(params=[(3 / 5, 4 / 5), (2 / 7, -3 / 7, 6 / 7)], ids=["1_2", "1_3"])
def curve(request):
    pytest.importorskip("dealii._native")
    tangent = np.array(request.param)
    origin = np.array([0.25, -0.375, 0.5])[:tangent.size]
    return d.Dimensions(1, tangent.size), origin, tangent


def test_embedded_interval_registration(curve):
    api, origin, tangent = curve
    tria = api.Triangulation()
    assert (tria.dim, tria.spacedim) == (1, tangent.size)
    with pytest.raises(ValueError, match="distinct endpoints"):
        api.GridGenerator.line_segment(tria, origin, origin)
    with pytest.raises(ValueError, match="finite endpoints"):
        api.GridGenerator.line_segment(tria, origin, np.full(tangent.size, np.inf))
    assert tria.generation == tria.n_active_cells() == 0
    api.GridGenerator.line_segment(tria, origin, origin + tangent)
    assert tria.ufl_domain().ufl_cell() == ufl.interval
    assert (tria.n_active_cells(), tria.boundary_ids()) == (1, [0, 1])
    assert isinstance(tria.get_default_mapping(), api.Mapping)
    with pytest.raises(ValueError, match="must be empty"):
        api.GridGenerator.line_segment(tria, origin, origin + tangent)

    fe = api.FE_Q(2)
    dh = api.DoFHandler(tria)
    dh.distribute_dofs(fe)
    explicit = api.FunctionSpace(tria, fe, dh)
    assert explicit.dof_handler is dh and explicit.finite_element is fe
    assert explicit.n_dofs == api.FunctionSpace(tria, "Q", 2).n_dofs == 3
    assert (fe.dim, fe.spacedim) == (1, tangent.size)


@pytest.mark.parametrize("degree", [1, 2])
def test_embedded_interval_reaction_diffusion_and_reversal(curve, degree, tmp_path):
    api, origin, tangent = curve
    options = dict(quadrature=d.QGauss(3), cache_dir=tmp_path)
    for reversed_orientation in (False, True):
        start, end = origin, origin + tangent
        if reversed_orientation:
            start, end = end, start
        tria = api.Triangulation()
        api.GridGenerator.line_segment(tria, start, end)

        dx = ufl.dx(domain=tria)
        x = ufl.SpatialCoordinate(tria)
        assert x.ufl_shape == (api.spacedim,)
        assert api.assemble(1 * dx, **options) == pytest.approx(1., abs=TOL)
        for coordinate, center in zip(x, origin + tangent / 2, strict=True):
            assert api.assemble(coordinate * dx, **options) == pytest.approx(center, abs=TOL)

        for cells in (1, 4):
            if cells == 4:
                tria.refine_global(2)
            assert tria.n_active_cells() == cells and tria.boundary_ids() == [0, 1]
            space = api.FunctionSpace(tria, "Q", degree)
            points = api.DoFTools.map_dofs_to_support_points(space.dof_handler)
            assert points.shape == (space.n_dofs, api.spacedim)
            s = (points - origin) @ tangent
            order = np.argsort(s)
            np.testing.assert_allclose(s[order], np.linspace(0, 1, cells * degree + 1),
                                       atol=TOL, rtol=0)
            np.testing.assert_allclose(points, origin + s[:, None] * tangent, atol=TOL, rtol=0)

            p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
            assert ufl.grad(p).ufl_shape == (api.spacedim,)
            stiffness = ufl.inner(ufl.grad(p), ufl.grad(v)) * dx
            mass = p * v * dx
            load = 2 * v * dx
            if cells == 1:
                coordinate_field = api.Function(space)
                for axis, projected in enumerate(np.outer(tangent, tangent)):
                    coordinate_field.assign(points[:, axis])
                    gradient = ufl.grad(coordinate_field)
                    error = gradient - ufl.as_vector(projected)
                    assert abs(api.assemble(ufl.inner(error, error) * dx, **options)) < 1e-14

            for reaction in (0, 1):
                form = stiffness + reaction * mass
                matrix, rhs = _reference_system(cells, degree, reaction)
                raw = api.assemble(form, **options)
                assert (raw.dim, raw.spacedim) == (1, api.spacedim)
                np.testing.assert_allclose(_dense(raw, order), matrix, atol=TOL, rtol=0)
                np.testing.assert_allclose(api.assemble(load, **options)[order], rhs,
                                           atol=TOL, rtol=0)
                if cells == 1:
                    continue

                # Marker 0 follows the start vertex on reversal. Prescribe
                # different physical endpoint values using ambient coordinates.
                trace = 1 + 2 * ufl.dot(x - ufl.as_vector(origin), ufl.as_vector(tangent))
                bcs = [api.DirichletBC(space, trace, marker) for marker in (0, 1)]
                system = api.assemble_system(form, load, bcs, **options)
                assert [system.constraints.is_constrained(int(i)) for i in order] == (
                    [True] + [False] * (space.n_dofs - 2) + [True]
                )
                start_dof = int(order[-1] if reversed_orientation else order[0])
                end_dof = int(order[0] if reversed_orientation else order[-1])
                assert api.VectorTools.interpolate_boundary_values(
                    space.dof_handler, 0, 0.
                ) == {start_dof: 0.}
                assert api.VectorTools.interpolate_boundary_values(
                    space.dof_handler, 1, 0.
                ) == {end_dof: 0.}

                endpoints = [1., 3.]
                free_rhs = rhs[1:-1] - matrix[1:-1, [0, -1]] @ endpoints
                np.testing.assert_allclose(system.rhs[order][1:-1], free_rhs, atol=TOL, rtol=0)
                free_solution = np.linalg.solve(matrix[1:-1, 1:-1], free_rhs)
                reference = np.r_[endpoints[0], free_solution, endpoints[1]]
                solution = api.Function(space)
                assert api.solve(system, solution, solver="gmres").converged
                np.testing.assert_allclose(solution.snapshot()[1][order], reference, atol=TOL, rtol=0)


def test_embedded_interval_vectors_and_unsupported_geometry(curve, tmp_path):
    api, origin, tangent = curve
    tria = api.Triangulation()
    api.GridGenerator.line_segment(tria, origin, origin + tangent)
    space = api.VectorFunctionSpace(tria, "Lagrange", 1)
    p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    assert p.ufl_shape == (api.spacedim,)
    assert ufl.grad(v).ufl_shape == (api.spacedim, api.spacedim)
    assert space.n_dofs == 2 * api.spacedim

    dx = ufl.dx(domain=tria)
    mass = ufl.inner(p, v) * dx
    matrix = api.assemble(mass, cache_dir=tmp_path)
    assert sum(matrix.vmult(np.ones(space.n_dofs))) == pytest.approx(api.spacedim, abs=TOL)
    field = api.Function(space)
    field.assign(np.ones(space.n_dofs))
    # Cartesian components have a nonzero projection perpendicular to the line.
    perpendicular = np.zeros_like(tangent)
    perpendicular[:2] = [-tangent[1], tangent[0]]
    flux = api.assemble(ufl.dot(field, ufl.as_vector(perpendicular)) * dx, cache_dir=tmp_path)
    assert flux == pytest.approx(sum(perpendicular), abs=TOL)

    pair = rf"\(1, {api.spacedim}\)"
    with pytest.raises(NotImplementedError, match=rf"FEValues.*{pair}"):
        api.FEValues(space, d.QGauss(2), flags=d.update_normal_vectors)
    with pytest.raises(NotImplementedError, match=rf"FEFaceValues.*{pair}"):
        api.FEFaceValues(space, d.QGauss(2))
    with pytest.raises(NotImplementedError, match=rf"apply.*{pair}"):
        api.apply(mass, field)
    with pytest.raises(NotImplementedError, match=rf"nonlinear solve.*{pair}"):
        api.solve(mass == 0, field)
    with pytest.raises(NotImplementedError, match=rf"DataOut.*{pair}"):
        api.DataOut(u=field)
    with pytest.raises(FormLoweringError, match="CellNormal"):
        api.assemble(ufl.CellNormal(tria.ufl_domain())[0] * dx, cache_dir=tmp_path)
    with pytest.raises(FormLoweringError, match="Exterior facets require a scalar H1 linear or bilinear form"):
        api.assemble(1 * ufl.ds(domain=tria), cache_dir=tmp_path)


def test_embedded_intervals_share_a_process_but_keep_layouts_and_caches_separate(interval, tmp_path):
    cases = []
    for dim, spacedim in [(1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3)]:
        api = d.Dimensions(dim, spacedim)
        tria = api.Triangulation()
        if dim == spacedim:
            api.GridGenerator.hyper_cube(tria)
        elif dim == 1:
            api.GridGenerator.line_segment(tria, [0.] * spacedim, [1.] + [0.] * (spacedim - 1))
        else:
            api.GridGenerator.parallelogram(tria, (0., 0., 0.), (1., 0., 0.), (0., 1., 0.))
        form = 2 * ufl.dx(domain=tria)
        cases.append((api, tria, form, api.bind_form(form, cache_dir=tmp_path)))

    assert len({bound.kernel.path for _, _, _, bound in cases}) == len(cases)
    for api, tria, form, bound in reversed(cases):
        assert api.bind_form(form, cache_dir=tmp_path).kernel.path == bound.kernel.path
        assert api.assemble(bound) == pytest.approx(2., abs=TOL)

    plane, tria2, form2, bound2 = cases[1]
    space, tria3, form3, bound3 = cases[2]
    plane_layout = plane.FunctionSpace(tria2, "Q", 1)
    space_layout = space.FunctionSpace(tria3, "Q", 1)
    assert plane_layout.n_dofs == space_layout.n_dofs == 2
    rejected = tmp_path / "rejected"
    with pytest.raises(ValueError, match=r"assemble expects dimensions \(1, 2\), got \(1, 3\)"):
        plane.assemble(form2, mapping=tria3.get_default_mapping(), cache_dir=rejected)
    with pytest.raises(ValueError, match=r"assemble expects dimensions \(1, 3\), got \(1, 2\)"):
        space.assemble(bound2, cache_dir=rejected)
    with pytest.raises(ValueError, match=r"DoFHandler expects dimensions \(1, 2\), got \(1, 3\)"):
        plane.DoFHandler(tria3)
    with pytest.raises(ValueError, match=r"FunctionSpace expects dimensions \(1, 3\), got \(1, 2\)"):
        space.FunctionSpace(tria3, plane_layout.finite_element, plane_layout.dof_handler)
    assert not rejected.exists()

    for api, tria, layout, bound, form in (
        (plane, tria2, plane_layout, bound2, form2),
        (space, tria3, space_layout, bound3, form3),
    ):
        tria.refine_global(1)
        with pytest.raises(ValueError, match="stale after a triangulation change"):
            api.assemble(bound)
        with pytest.raises(ValueError, match="mesh changed after distribution"):
            api.DoFTools.map_dofs_to_support_points(layout.dof_handler)
        assert api.assemble(form, cache_dir=tmp_path) == pytest.approx(2., abs=TOL)
