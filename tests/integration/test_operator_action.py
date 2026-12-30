"""Three compiler/runtime paths for scalar and vector directional operators."""

import dealii as d
import numpy as np
import pytest
import ufl

from dealii.assembly import prepare_constraints
from dealii._native import KernelDomainError


@pytest.mark.parametrize("method", ["fe_values", "matrix_free"])
@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("subdivisions", [1, 3])
def test_triangle_action_matches_assembled(tmp_path, method, degree, subdivisions):
    # Two or six cells exercise a partial batch on four-lane builds.
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(
        mesh, [subdivisions, 1], (0., 0.), (2.3, 0.8), colorize=True
    )
    space = d.FunctionSpace(mesh, "P", degree)
    v, p = ufl.TestFunction(space), ufl.TrialFunction(space)
    x = ufl.SpatialCoordinate(mesh)
    state, direction = d.Function(space), d.Function(space)
    scale = d.Constant(mesh, 1.3)
    form = ((scale + state + x[0])*v*p + 3*v*p.dx(0)
            - 5*v.dx(1)*p + (7 + state.dx(0))*v.dx(0)*p.dx(1))*ufl.dx
    rng = np.random.default_rng(815)
    direction_values = rng.normal(size=space.n_dofs)
    direction.assign(direction_values)
    bcs = [d.DirichletBC(space, 4.2, 0)]
    constraints = prepare_constraints(space, bcs)
    fixed = np.array([constraints.is_constrained(i) for i in range(space.n_dofs)])
    assert fixed.any() and (~fixed).any()
    increment = constraints.homogeneous().distribute(direction_values.tolist())
    options = dict(cache_dir=tmp_path)
    if subdivisions == 3:
        options.update(mapping=mesh.get_default_mapping(), quadrature=d.QGauss(degree + 2))
    previous = None
    for update in range(2):
        state_values = np.asarray(constraints.distribute(rng.normal(size=space.n_dofs).tolist()))
        state.assign(state_values)
        scale.assign(1.3 + update)
        actual = d.apply(form, direction, bcs, method=method, **options)
        expected = np.asarray(d.assemble(form, **options).vmult(increment))
        expected[fixed] = 0
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)
        np.testing.assert_array_equal(actual[fixed], 0)
        np.testing.assert_array_equal(direction.snapshot()[1], direction_values)
        np.testing.assert_array_equal(state.snapshot()[1], state_values)
        if previous is not None:
            assert np.linalg.norm(actual - previous) > 1e-5
        previous = actual


@pytest.mark.parametrize("quadrature", [None, d.QGauss(5)], ids=["automatic", "explicit"])
def test_triangle_action_high_order_quadrature(tmp_path, quadrature):
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(
        mesh, [1, 1], (0., 0.), (2.3, 0.8)
    )
    space = d.FunctionSpace(mesh, "P", 2)
    v, p = ufl.TestFunction(space), ufl.TrialFunction(space)
    state, direction = d.Function(space), d.Function(space)
    source = np.linspace(0.1, 1., space.n_dofs)
    state.assign(source[::-1])
    direction.assign(source)
    form = (1 + state**2)*v*p*ufl.dx  # Degree eight requires order five.
    options = dict(cache_dir=tmp_path, quadrature=quadrature)
    expected = d.assemble(form, cache_dir=tmp_path, quadrature=d.QGauss(5)).vmult(source.tolist())
    np.testing.assert_allclose(d.apply(form, direction, method="fe_values", **options),
                               expected, rtol=1e-11, atol=1e-11)
    with pytest.raises(ValueError, match="Triangle MatrixFree.*orders 1 through 4"):
        d.apply(form, direction, method="matrix_free", **options)


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("constrained", [False, True])
@pytest.mark.parametrize("operator", ["poisson", "nonsymmetric", "rectangular"])
def test_action_matches_assembled(tmp_path, degree, constrained, operator):
    # Fifteen cells exercise partial SIMD batches on the target four-lane build.
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [5, 3], (0., 0.), (1., 1.), colorize=True)
    V = d.FunctionSpace(mesh, "Q", degree)
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    x = ufl.SpatialCoordinate(mesh)
    state, direction = d.Function(V), d.Function(V)
    scale = d.Constant(mesh, 1.3)
    rng = np.random.default_rng(815)
    direction.assign(rng.normal(size=V.n_dofs))
    bcs = [d.DirichletBC(V, 4.2, 0), d.DirichletBC(V, -2.7, 1)] if constrained else []
    if operator == "poisson":
        a = scale * ufl.inner(ufl.grad(v), ufl.grad(p)) * ufl.dx
    elif operator == "nonsymmetric":
        a = (scale * (2*v*p + 3*v*p.dx(0) - 5*v.dx(1)*p + 7*v.dx(0)*p.dx(1))
             + (state**2 + x[0] + 1)*v*p + state.dx(1)*v.dx(0)*p) * ufl.dx
    else:
        a = (1 + x[1]) * v * p.dx(0) * ufl.dx
    options = dict(cache_dir=tmp_path, quadrature=d.QGauss(4))
    original = direction.snapshot()[1]
    for update in range(2):
        state.assign(rng.normal(size=V.n_dofs))
        scale.assign(1.3 + update)
        c = prepare_constraints(V, bcs)
        homogeneous = c.homogeneous().distribute(original.tolist())
        matrix = d.assemble(a, **options)
        expected = np.asarray(matrix.vmult(homogeneous))
        fixed = [c.is_constrained(i) for i in range(V.n_dofs)]
        expected[fixed] = 0
        for method in ("matrix_free", "fe_values"):
            actual = d.apply(a, direction, bcs, method=method, **options)
            np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)
            np.testing.assert_array_equal(actual[fixed], 0)
        np.testing.assert_array_equal(direction.snapshot()[1], original)


@pytest.mark.parametrize("method", ["matrix_free", "fe_values"])
@pytest.mark.parametrize("vector", [False, True])
def test_action_domain_failure_and_recovery(tmp_path, method, vector):
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [5, 3], (0., 0.), (1., 1.))
    V = (d.VectorFunctionSpace if vector else d.FunctionSpace)(mesh, "Q", 1)
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    direction, state = d.Function(V), d.Function(V)
    direction.assign(np.ones(V.n_dofs))
    state.assign(np.ones(V.n_dofs))
    a = (ufl.ln(state[1])*ufl.inner(v, p) if vector else ufl.ln(state)*v*p)*ufl.dx
    options = dict(method=method, cache_dir=tmp_path)
    np.testing.assert_allclose(d.apply(a, direction, **options), 0, atol=1e-14)
    state.assign(-np.ones(V.n_dofs))
    with pytest.raises(KernelDomainError, match="quadrature point"):
        d.apply(a, direction, **options)
    state.assign(2*np.ones(V.n_dofs))
    assert np.linalg.norm(d.apply(a, direction, **options)) > 0


def test_action_validation(tmp_path):
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [1, 1], (0., 0.), (1., 1.))
    V = d.FunctionSpace(mesh, "Q", 1)
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    h = d.Function(V)
    a = v*p*ufl.dx
    with pytest.raises(ValueError, match="method"):
        d.apply(a, h, method="automatic", cache_dir=tmp_path)
    with pytest.raises(TypeError, match="Function"):
        d.apply(a, np.ones(V.n_dofs), cache_dir=tmp_path)
    with pytest.raises(ValueError, match="bilinear"):
        d.apply(v*ufl.dx, h, cache_dir=tmp_path)
    other = d.FunctionSpace(mesh, "Q", 1)
    with pytest.raises(ValueError, match="DoF handler"):
        d.apply(a, d.Function(other), cache_dir=tmp_path)


@pytest.mark.parametrize("method", ["matrix_free", "fe_values"])
@pytest.mark.parametrize("vector", [False, True])
def test_direction_can_also_be_physical_coefficient(tmp_path, method, vector):
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [3, 3], (0., 0.), (1., 1.), colorize=True)
    V = (d.VectorFunctionSpace if vector else d.FunctionSpace)(mesh, "Q", 2)
    v, p = ufl.TestFunction(V), ufl.TrialFunction(V)
    h = d.Function(V)
    h.assign(np.random.default_rng(16).normal(size=V.n_dofs))
    a = ((1+ufl.inner(h, h))*ufl.inner(v, p) if vector else (1+h**2)*v*p)*ufl.dx
    bcs = [d.DirichletBC(V, (8.0, -3.0) if vector else 8.0, 0)]
    options = dict(cache_dir=tmp_path, quadrature=d.QGauss(4))
    c = prepare_constraints(V, bcs)
    values = h.snapshot()[1]
    expected = np.asarray(d.assemble(a, **options).vmult(
        c.homogeneous().distribute(values.tolist())))
    expected[[c.is_constrained(i) for i in range(V.n_dofs)]] = 0
    np.testing.assert_allclose(d.apply(a, h, bcs, method=method, **options),
                               expected, rtol=1e-11, atol=1e-11)
    np.testing.assert_array_equal(h.snapshot()[1], values)


@pytest.mark.parametrize("method", ["matrix_free", "fe_values"])
@pytest.mark.parametrize("vector", [False, True])
def test_all_dofs_constrained(tmp_path, method, vector):
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [1, 1], (0., 0.), (1., 1.))
    V = (d.VectorFunctionSpace if vector else d.FunctionSpace)(mesh, "Q", 1)
    h = d.Function(V)
    h.assign(np.ones(V.n_dofs))
    v, p = ufl.TestFunction(V), ufl.TrialFunction(V)
    a = ufl.inner(ufl.grad(v), ufl.grad(p))*ufl.dx
    np.testing.assert_array_equal(d.apply(
        a, h, [d.DirichletBC(V, (0.04, -0.02) if vector else 4.0, "on_boundary")],
        method=method, cache_dir=tmp_path), 0)


@pytest.mark.parametrize("degree", [1, 2])
def test_automatic_quadrature(tmp_path, degree):
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [5, 3], (0., 0.), (1., 1.))
    V = d.FunctionSpace(mesh, "Q", degree)
    h, state = d.Function(V), d.Function(V)
    rng = np.random.default_rng(591)
    h.assign(rng.normal(size=V.n_dofs))
    state.assign(rng.normal(size=V.n_dofs))
    v, p = ufl.TestFunction(V), ufl.TrialFunction(V)
    a = ((1+state**2)*v*p + v*p.dx(0) - 5*v.dx(1)*p)*ufl.dx
    expected = d.assemble(a, quadrature=d.QGauss(6), cache_dir=tmp_path).vmult(
        h.snapshot()[1].tolist())
    for method in ("matrix_free", "fe_values"):
        np.testing.assert_allclose(d.apply(a, h, method=method, cache_dir=tmp_path),
                                   expected, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("cells", [(1, 1), (5, 3)])
def test_neo_hooke_tangent_action(tmp_path, degree, cells):
    # One and fifteen cells both leave partial batches on the target SIMD build.
    # The adapter packs NaNs into inactive lanes: an unmasked constitutive call
    # would fail, while active results must match ordinary FEValues integration.
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, cells, (0., 0.), (1., 1.), colorize=True)
    V = d.VectorFunctionSpace(mesh, "Q", degree)
    state, direction = d.Function(V), d.Function(V)
    v, p = ufl.TestFunction(V), ufl.TrialFunction(V)
    mu, lam = d.Constant(mesh, 1.7), d.Constant(mesh, 2.4)
    F = ufl.Identity(2) + ufl.grad(state)
    log_j = ufl.ln(ufl.det(F))
    energy = (mu/2 * (ufl.inner(F, F) - 2) - mu*log_j + lam/2*log_j**2)*ufl.dx
    residual = ufl.derivative(energy, state, v)
    tangent = ufl.derivative(residual, state, p)
    bcs = ([d.DirichletBC(V, (0.01, -0.02), 0),
            d.DirichletBC(V, (0.06, 0.015), 1)] if cells != (1, 1) else [])
    constraints = prepare_constraints(V, bcs)
    fixed = np.array([constraints.is_constrained(i) for i in range(V.n_dofs)])
    rng = np.random.default_rng(1285)
    state.assign(constraints.distribute(rng.normal(0, 0.002, V.n_dofs).tolist()))
    direction.assign(rng.normal(size=V.n_dofs))
    options = dict(cache_dir=tmp_path, quadrature=d.QGauss(4))
    previous = None
    for update in ("initial", "state", "direction", "material"):
        if update == "state":
            state.assign(constraints.distribute(
                rng.normal(0, 0.004, V.n_dofs).tolist()))
        elif update == "direction":
            direction.assign(rng.normal(size=V.n_dofs))
        elif update == "material":
            mu.assign(2.1)
        state_values = state.snapshot()[1]
        direction_values = direction.snapshot()[1]
        # Both action paths run before construction of the reference matrix.
        matrix_free = d.apply(tangent, direction, bcs, **options)
        fe_values = d.apply(tangent, direction, bcs, method="fe_values", **options)
        increment = constraints.homogeneous().distribute(direction_values.tolist())
        expected = np.asarray(d.assemble(tangent, **options).vmult(increment))
        expected[fixed] = 0
        for actual in (matrix_free, fe_values):
            np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)
            np.testing.assert_array_equal(actual[fixed], 0)
            assert np.isfinite(actual).all()
        if previous is not None:
            assert np.linalg.norm(matrix_free - previous) > 1e-5, update
        previous = matrix_free.copy()
        np.testing.assert_array_equal(state.snapshot()[1], state_values)
        np.testing.assert_array_equal(direction.snapshot()[1], direction_values)
        np.testing.assert_array_equal(constraints.distribute(state_values.tolist()), state_values)
        # Constrained source values are ignored, even with nonzero physical BCs.
        if fixed.any():
            poisoned = direction_values.copy()
            poisoned[fixed] = 1e6
            direction.assign(poisoned)
            for method in ("matrix_free", "fe_values"):
                np.testing.assert_allclose(d.apply(tangent, direction, bcs, method=method,
                                                   **options), expected,
                                           rtol=1e-11, atol=1e-11)
            direction.assign(direction_values)


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("rectangular", [False, True])
def test_vector_component_slots(tmp_path, degree, rectangular):
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [5, 3], (0., 0.), (1., 1.), colorize=True)
    V = d.VectorFunctionSpace(mesh, "Q", degree)
    v, p = ufl.TestFunction(V), ufl.TrialFunction(V)
    state, direction = d.Function(V), d.Function(V)
    rng = np.random.default_rng(253)
    state.assign(rng.normal(size=V.n_dofs))
    direction.assign(rng.normal(size=V.n_dofs))
    x = ufl.SpatialCoordinate(mesh)
    if rectangular:
        a = (1 + x[1] + state[1]**2)*v[1]*p[0].dx(0)*ufl.dx
    else:
        a = ((2+state[1]**2)*v[0]*p[1] + 3*v[1]*p[0].dx(0)
             - (5+state[0].dx(1))*v[0].dx(1)*p[1]
             + 7*v[1].dx(0)*p[0].dx(1))*ufl.dx
    bcs = [d.DirichletBC(V, (0.03, -0.02), 0)]
    constraints = prepare_constraints(V, bcs)
    fixed = [constraints.is_constrained(i) for i in range(V.n_dofs)]
    options = dict(cache_dir=tmp_path, quadrature=d.QGauss(4))
    expected = np.asarray(d.assemble(a, **options).vmult(
        constraints.homogeneous().distribute(direction.snapshot()[1].tolist())))
    expected[fixed] = 0
    for method in ("matrix_free", "fe_values"):
        np.testing.assert_allclose(d.apply(a, direction, bcs, method=method, **options),
                                   expected, rtol=1e-11, atol=1e-11)
