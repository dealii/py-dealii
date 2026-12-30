"""Exercise the installed scalar assembly path from actual UFL forms."""

import numpy as np
import pytest
import ufl

import dealii as d

_native = pytest.importorskip("dealii._native")
pytestmark = pytest.mark.skipif(
    not hasattr(_native, "KernelForm"), reason="native kernel bridge not installed"
)


def test_raw_forms_and_full_size_constrained_poisson(tmp_path):
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [2, 2], (0., 0.), (1., 1.), colorize=True)
    V = d.FunctionSpace(mesh, "Q", 1)
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
    L = v * ufl.dx

    assert d.assemble(1 * ufl.dx(domain=mesh), cache_dir=tmp_path) == pytest.approx(1.0)
    raw_rhs = d.assemble(L, cache_dir=tmp_path)
    assert raw_rhs.sum() == pytest.approx(1.0)
    raw_a = d.assemble(a, quadrature=d.QGauss(2), cache_dir=tmp_path)
    assert raw_a.shape == (V.n_dofs, V.n_dofs)
    np.testing.assert_allclose(raw_a.vmult([1.0] * V.n_dofs), 0.0, atol=1e-14)

    system = d.assemble_system(a, L, [d.DirichletBC(V, 1.0, "on_boundary")], cache_dir=tmp_path)
    A, b = system
    free = [i for i in range(V.n_dofs) if not system.constraints.is_constrained(i)]
    assert len(free) == 1
    i = free[0]
    assert b.shape == (V.n_dofs,)
    assert A.el(i, i) == pytest.approx(8 / 3)
    assert b[i] == pytest.approx(8 / 3 + 1 / 4)
    state = [0.0] * V.n_dofs
    state[i] = b[i] / A.el(i, i)
    constrained = system.constraints.distribute(state)
    assert constrained[i] == pytest.approx(35 / 32)
    np.testing.assert_allclose(np.delete(constrained, i), 1.0)


def test_discrete_coefficients_and_explicit_quadrature(tmp_path):
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [2, 2], (0., 0.), (1., 1.))
    space = d.FunctionSpace(mesh, "Q", 1)
    x = ufl.SpatialCoordinate(mesh)
    u, c = d.Function(space), d.Constant(mesh, 2.0)
    u.assign(np.full(space.n_dofs, 3.0))
    integral = (c * u + x[0]) * ufl.dx
    assert d.assemble(integral, cache_dir=tmp_path) == pytest.approx(6.5)
    c.assign(4.0)
    assert d.assemble(integral, quadrature=d.QGauss(3), cache_dir=tmp_path) == pytest.approx(12.5)


def test_piecewise_diffusion_and_quadrature(tmp_path):
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [1, 1], (0., 0.), (1., 1.))
    x = ufl.SpatialCoordinate(mesh)
    diffusion = ufl.conditional(ufl.lt(ufl.dot(x, x), 0.25), 20.0, 1.0)
    density = diffusion * ufl.dx

    def independent_integral(n):
        nodes, weights = np.polynomial.legendre.leggauss(n)
        points = (nodes + 1) / 2
        values = np.where(points[:, None]**2 + points[None, :]**2 < 0.25, 20, 1)
        assert values.min() == 1 and values.max() == 20
        return weights @ values @ weights / 4

    for n in (2, 3):
        assert d.assemble(density, quadrature=d.QGauss(n), cache_dir=tmp_path) == pytest.approx(
            independent_integral(n), abs=2e-13, rel=2e-13
        )
    # Rank zero on this mesh defaults to Q1. A conditional uses the
    # nonpolynomial fallback of degree + 2 points per direction.
    assert d.assemble(density, cache_dir=tmp_path) == pytest.approx(
        independent_integral(3), abs=2e-13, rel=2e-13
    )

    V = d.FunctionSpace(mesh, "Q", 2)
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    form = diffusion * ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
    direction = d.Function(V)
    coefficients = np.linspace(-1, 2, V.n_dofs)
    direction.assign(coefficients)
    options = dict(quadrature=d.QGauss(3), cache_dir=tmp_path)
    expected = d.assemble(form, **options).vmult(coefficients.tolist())
    for method in ("matrix_free", "fe_values"):
        np.testing.assert_allclose(d.apply(form, direction, method=method, **options),
                                   expected, rtol=1e-11, atol=1e-11)


def test_domain_only_assembly_on_nonunit_rectangle_uses_default_mapping(tmp_path, monkeypatch):
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [2, 3], (2., 4.), (5., 8.))
    mapping_calls = []
    default_mapping = d.Triangulation.get_default_mapping

    def record_default(owner):
        mapping_calls.append(owner)
        return default_mapping(owner)

    monkeypatch.setattr(d.Triangulation, "get_default_mapping", record_default)
    x, y = ufl.SpatialCoordinate(tria)
    form = (2 * x + y) * ufl.dx(domain=tria)
    assert d.assemble(form, cache_dir=tmp_path) == pytest.approx(12 * (2 * 3.5 + 6))
    domain = tria.ufl_domain()
    tria.refine_global(1)
    assert tria.ufl_domain() is domain
    assert d.assemble(form, cache_dir=tmp_path) == pytest.approx(156)
    assert mapping_calls == [tria, tria]
