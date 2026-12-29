"""Three real compiler/runtime paths for scalar directional operators."""

import dealii as d
import numpy as np
import pytest
import ufl

from dealii.assembly import prepare_constraints
from dealii._native import KernelDomainError


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("constrained", [False, True])
@pytest.mark.parametrize("operator", ["poisson", "nonsymmetric", "rectangular"])
def test_action_matches_assembled(tmp_path, degree, constrained, operator):
    # Fifteen cells exercise partial SIMD batches on the target four-lane build.
    mesh = d.UnitSquareMesh(5, 3, colorize=True)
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
def test_action_domain_failure_and_recovery(tmp_path, method):
    mesh = d.UnitSquareMesh(5, 3)
    V = d.FunctionSpace(mesh, "Q", 1)
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    direction, state = d.Function(V), d.Function(V)
    direction.assign(np.ones(V.n_dofs))
    state.assign(np.ones(V.n_dofs))
    a = ufl.ln(state)*v*p*ufl.dx
    options = dict(method=method, cache_dir=tmp_path)
    np.testing.assert_allclose(d.apply(a, direction, **options), 0, atol=1e-14)
    state.assign(-np.ones(V.n_dofs))
    with pytest.raises(KernelDomainError, match="quadrature point"):
        d.apply(a, direction, **options)
    state.assign(2*np.ones(V.n_dofs))
    assert np.linalg.norm(d.apply(a, direction, **options)) > 0


def test_action_validation(tmp_path):
    mesh = d.UnitSquareMesh(1, 1)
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
    W = d.VectorFunctionSpace(mesh, "Q", 1)
    with pytest.raises(NotImplementedError, match="scalar"):
        d.apply(ufl.inner(ufl.TrialFunction(W), ufl.TestFunction(W))*ufl.dx,
                d.Function(W), cache_dir=tmp_path)


@pytest.mark.parametrize("method", ["matrix_free", "fe_values"])
def test_direction_can_also_be_physical_coefficient(tmp_path, method):
    mesh = d.UnitSquareMesh(3, 3, colorize=True)
    V = d.FunctionSpace(mesh, "Q", 2)
    v, p = ufl.TestFunction(V), ufl.TrialFunction(V)
    h = d.Function(V)
    h.assign(np.random.default_rng(16).normal(size=V.n_dofs))
    a = (1+h**2)*v*p*ufl.dx
    bcs = [d.DirichletBC(V, 8.0, 0)]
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
def test_all_dofs_constrained(tmp_path, method):
    mesh = d.UnitSquareMesh(1, 1)
    V = d.FunctionSpace(mesh, "Q", 1)
    h = d.Function(V)
    h.assign(np.ones(V.n_dofs))
    v, p = ufl.TestFunction(V), ufl.TrialFunction(V)
    a = ufl.inner(ufl.grad(v), ufl.grad(p))*ufl.dx
    np.testing.assert_array_equal(d.apply(
        a, h, [d.DirichletBC(V, 4.0, "on_boundary")],
        method=method, cache_dir=tmp_path), 0)


@pytest.mark.parametrize("degree", [1, 2])
def test_automatic_quadrature(tmp_path, degree):
    mesh = d.UnitSquareMesh(5, 3)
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
