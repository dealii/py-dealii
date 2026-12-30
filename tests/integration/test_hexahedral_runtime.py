"""Installed hexahedral runtime regressions with independent tensor-product references."""

import numpy as np
import pytest
import ufl

import dealii as d


pytest.importorskip("dealii._native")


def _poisson(space):
    x, y, z = ufl.SpatialCoordinate(space.ufl_domain())
    a, b, c = x * (1 - x), y * (1 - y), z * (1 - z)
    trial, test = ufl.TrialFunction(space), ufl.TestFunction(space)
    dx = ufl.dx(domain=space.ufl_domain())
    stiffness = ufl.inner(ufl.grad(trial), ufl.grad(test)) * dx
    forcing = 2 * (a * b + a * c + b * c) * test * dx
    return stiffness, forcing, a * b * c


def _cube(context, subdivisions=1):
    tria = context.Triangulation()
    if subdivisions == 1:
        context.GridGenerator.hyper_cube(tria, colorize=True)
    else:
        context.GridGenerator.subdivided_hyper_rectangle(
            tria, [subdivisions] * 3, (0., 0., 0.), (1., 1., 1.), colorize=True,
        )
    return tria


def test_cube_geometry_layout_and_physical_gradients(tmp_path):
    context = d.Dimensions(3)
    tria = _cube(context)
    assert (tria.dim, tria.spacedim) == (3, 3)
    assert sorted(tria.boundary_ids()) == list(range(6))
    assert tria.n_active_cells() == 1
    assert tria.ufl_domain().ufl_cell() == ufl.hexahedron
    assert isinstance(tria.get_default_mapping(), context.Mapping)
    x = ufl.SpatialCoordinate(tria)
    assert x.ufl_shape == (3,)
    dx = ufl.dx(domain=tria.ufl_domain())
    assert context.assemble(1 * dx, cache_dir=tmp_path) == pytest.approx(1., abs=1e-13)

    with pytest.raises(ValueError, match=r"FESystem expects dimensions \(3, 3\), got \(2, 2\)"):
        context.FESystem(d.FE_Q(1), 3)
    with pytest.raises(ValueError, match=r"GridGenerator.hyper_ball expects dimensions \(2, 2\)"):
        d.GridGenerator.hyper_ball(tria)
    element = context.FE_Q(2)
    handler = context.DoFHandler(tria)
    handler.distribute_dofs(element)
    space = context.FunctionSpace(tria, element, handler)
    assert handler.finite_element is space.finite_element is element
    assert handler.n_dofs() == element.n_dofs_per_cell() == 27
    assert ufl.grad(ufl.TestFunction(space)).ufl_shape == (3,)
    points = context.DoFTools.map_dofs_to_support_points(handler)
    assert points.shape == (27, 3) and not points.flags.writeable

    gradient = np.array([2., -3., 5.])
    field = context.Function(space)
    field.assign(1.0 + points @ gradient)
    for axis, expected in enumerate(gradient):
        actual = context.assemble(field.dx(axis) * dx, cache_dir=tmp_path)
        assert actual == pytest.approx(expected, abs=1e-12)

    top = context.DirichletBC(space, 2 * x[2] + x[0], 5)
    constraints = context.prepare_constraints(space, [top])
    lifted = context.apply_constraints(constraints, np.zeros(space.n_dofs))
    np.testing.assert_allclose(lifted, np.where(points[:, 2] == 1, 2 + points[:, 0], 0))

    vector = context.VectorFunctionSpace(tria, "Lagrange", 1)
    assert vector.n_dofs == 24
    trial, test = ufl.TrialFunction(vector), ufl.TestFunction(vector)
    assert trial.ufl_shape == (3,) and ufl.grad(test).ufl_shape == (3, 3)
    matrix = context.assemble(ufl.inner(trial, test) * dx, cache_dir=tmp_path)
    assert sum(matrix.vmult(np.ones(vector.n_dofs).tolist())) == pytest.approx(3., abs=1e-12)


def test_cube_q1_matrix_and_load_against_tensor_integrals(tmp_path):
    context = d.Dimensions(3)
    space = context.FunctionSpace(_cube(context), "Q", 1)
    a, load, _ = _poisson(space)
    system = context.assemble_system(a, load, quadrature=d.QGauss(3), cache_dir=tmp_path)
    points = context.DoFTools.map_dofs_to_support_points(space.dof_handler)
    corners = points.astype(int)
    np.testing.assert_array_equal(points, corners)
    assert len({tuple(point) for point in corners}) == 8
    mass = np.array([[2, 1], [1, 2]]) / 6
    stiffness = np.array([[1, -1], [-1, 1]])
    expected = np.empty((8, 8))
    for i, j in np.ndindex(expected.shape):
        factors = tuple(zip(corners[i], corners[j]))
        expected[i, j] = sum(
            np.prod([stiffness[pair] if axis == derivative else mass[pair]
                     for axis, pair in enumerate(factors)])
            for derivative in range(3)
        )
    actual = [[system.matrix.el(i, j) for j in range(8)] for i in range(8)]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-13)
    # Each endpoint function integrates to 1/2, or to 1/12 against x(1-x).
    np.testing.assert_allclose(system.rhs, np.full(8, 1 / 48), rtol=0, atol=1e-13)

    square = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(square, [1, 3], (0., 0.), (1., 1.))
    square_space = d.FunctionSpace(square, "Q", 1)
    assert square_space.n_dofs == space.n_dofs
    with pytest.raises(ValueError, match=r"Function expects dimensions \(3, 3\), got \(2, 2\)"):
        context.Function(square_space)
    with pytest.raises(ValueError, match=r"assemble expects dimensions \(3, 3\), got \(2, 2\)"):
        context.assemble(a, mapping=square.get_default_mapping(), cache_dir=tmp_path)


def test_cube_q1_convergence_q2_reproduction_and_legacy_coexistence(tmp_path):
    context = d.Dimensions(3)

    def solve_cube(degree, subdivisions):
        space = context.FunctionSpace(_cube(context, subdivisions), "Q", degree)
        assert space.n_dofs == (degree * subdivisions + 1) ** 3
        a, load, exact = _poisson(space)
        solution = context.Function(space)
        bc = context.DirichletBC(space, 0., "on_boundary")
        options = dict(quadrature=d.QGauss(4), cache_dir=tmp_path)
        report = context.solve(a == load, solution, [bc], backend="gmres", **options)
        assert isinstance(report, d.SolveReport) and report.converged
        assert report.residual_history[-1] < 1e-12
        dx = ufl.dx(domain=space.ufl_domain())
        error = context.assemble((solution - exact) ** 2 * dx, **options) ** 0.5
        return error, a, solution

    coarse, volume_form, solution = solve_cube(1, 2)
    square = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(square, [2, 2], (0., 0.), (1., 1.))
    v = d.FunctionSpace(square, "Q", 1)
    trial, test = ufl.TrialFunction(v), ufl.TestFunction(v)
    a = ufl.inner(ufl.grad(trial), ufl.grad(test)) * ufl.dx
    w = d.Function(v)
    report = d.solve(a == test * ufl.dx, w, [d.DirichletBC(v, 0., "on_boundary")],
                     backend="gmres", cache_dir=tmp_path)
    assert report.converged
    np.testing.assert_allclose(np.sort(w.snapshot()[1]), [0.] * 8 + [3 / 32], atol=1e-13)
    volume_kernel = context.bind_form(volume_form, cache_dir=tmp_path).kernel
    square_kernel = d.Dimensions(2).bind_form(a, cache_dir=tmp_path).kernel
    assert volume_kernel.path != square_kernel.path
    assert (square.dim, square.spacedim) == (2, 2)
    assert solve_cube(1, 4)[0] < 0.35 * coarse
    assert solve_cube(2, 2)[0] < 1e-11

    with pytest.raises(ValueError, match=r"assemble expects dimensions \(2, 2\), got \(3, 3\)"):
        d.assemble(volume_form, cache_dir=tmp_path)
    with pytest.raises(NotImplementedError, match=r"apply is unavailable for dimensions \(3, 3\)"):
        context.apply(volume_form, solution)
    with pytest.raises(NotImplementedError, match=r"nonlinear.*\(3, 3\)"):
        context.solve(volume_form == 0, solution)
