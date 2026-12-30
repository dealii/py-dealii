"""Check the populated cell descriptors and mapping used by variational solves."""

import numpy as np
import pytest
import ufl

import dealii as d

pytest.importorskip("dealii._native")


@pytest.fixture(params=["triangle", "quadrilateral"])
def grid(request):
    tria = d.Triangulation()
    generate = (
        d.GridGenerator.subdivided_hyper_rectangle_with_simplices
        if request.param == "triangle"
        else d.GridGenerator.subdivided_hyper_rectangle
    )
    generate(tria, [2, 2], (0., 0.), (2., 1.), colorize=True)
    return tria, request.param


@pytest.mark.parametrize("degree", [1, 2])
def test_lagrange_space_matches_explicit_space(grid, degree, monkeypatch):
    tria, cell = grid
    element_type = d.FE_SimplexP if cell == "triangle" else d.FE_Q
    family, wrong = ("P", "Q") if cell == "triangle" else ("Q", "P")
    space = d.FunctionSpace(tria, "Lagrange", degree)
    explicit_family = d.FunctionSpace(tria, family, degree)
    element = element_type(degree)
    handler = d.DoFHandler(tria)
    handler.distribute_dofs(element)
    explicit_element = d.FunctionSpace(tria, element, handler)

    assert tria.ufl_domain().ufl_cell() == ufl.Cell(cell)
    coordinate = tria.ufl_domain().ufl_coordinate_element()
    assert all(sub.cell == ufl.Cell(cell) for sub in coordinate.sub_elements)
    assert space.n_dofs == explicit_family.n_dofs == explicit_element.n_dofs
    assert space.ufl_element() == explicit_element.ufl_element()
    assert hash(space.ufl_element()) == hash(explicit_element.ufl_element())

    def forbid_distribution(*args):
        pytest.fail("A mismatched family reached DoF distribution")

    monkeypatch.setattr(d.DoFHandler, "distribute_dofs", forbid_distribution)
    with pytest.raises(ValueError, match="family.*reference cell"):
        d.FunctionSpace(tria, wrong, degree)


def test_integral_and_mapping_checks_before_jit(grid, tmp_path):
    tria, cell = grid
    mapping = tria.get_default_mapping()
    x = ufl.SpatialCoordinate(tria)
    form = x[0] * ufl.dx(domain=tria)
    rule = d.QGauss(2)
    assert d.assemble(form, mapping=mapping, quadrature=rule, cache_dir=tmp_path) == pytest.approx(2)
    assert d.assemble(form, quadrature=rule, cache_dir=tmp_path) == pytest.approx(2)
    other_cache = tmp_path / "invalid"
    if cell == "triangle":
        with pytest.raises(ValueError, match="mapping.*reference cell"):
            d.assemble(form, mapping=d.MappingQ1(), cache_dir=other_cache)
    else:
        with pytest.raises(TypeError, match="Mapping"):
            d.assemble(form, mapping=object(), cache_dir=other_cache)
    assert not other_cache.exists()


@pytest.mark.parametrize("degree", [1, 2])
def test_solve_and_reuse_lifted_system_without_geometry(grid, degree, tmp_path, monkeypatch):
    tria, _ = grid
    space = d.FunctionSpace(tria, "Lagrange", degree)
    p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    a = ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
    L = d.Constant(tria, 0) * v * ufl.dx
    bcs = [d.DirichletBC(space, 1, 0), d.DirichletBC(space, 2, 1)]
    direct, explicit, from_system = (d.Function(space) for _ in range(3))

    choose_default = d.Triangulation.get_default_mapping
    mapping = choose_default(tria)
    calls = []

    def record_default(owner):
        calls.append(owner)
        return choose_default(owner)

    monkeypatch.setattr(d.Triangulation, "get_default_mapping", record_default)
    assert d.solve(a == L, direct, bcs, cache_dir=tmp_path, backend="gmres").converged
    assert calls == [tria]

    options = dict(mapping=mapping, quadrature=d.QGauss(3), cache_dir=tmp_path)
    system = d.assemble_system(a, L, bcs, **options)
    assert d.solve(a == L, explicit, bcs, backend="gmres", **options).converged
    assert calls == [tria]
    assert np.linalg.norm(system.rhs) > 0
    assert d.solve(system, from_system, backend="gmres").converged
    assert calls == [tria]
    for solution in (explicit, from_system):
        np.testing.assert_allclose(direct.snapshot()[1], solution.snapshot()[1], rtol=0, atol=1e-12)

    # The independent solution u = 1 + x/2 on [0,2] × [0,1] has these integrals.
    assert d.assemble(from_system * ufl.dx, **options) == pytest.approx(3)
    energy = ufl.inner(ufl.grad(from_system), ufl.grad(from_system)) * ufl.dx
    assert d.assemble(energy, **options) == pytest.approx(.5)
    with pytest.raises(TypeError, match="assemble|assembling"):
        d.solve(system, from_system, mapping=mapping)

    unrelated = d.Function(d.FunctionSpace(tria, "Lagrange", degree))
    with pytest.raises(ValueError, match="DoF handler"):
        d.solve(system, unrelated)
    tria.refine_global(1)
    with pytest.raises(ValueError, match="stale"):
        d.solve(system, from_system)


@pytest.mark.parametrize("method", ["matrix_free", "fe_values"])
def test_triangle_actions_reject_facet_integrals_before_kernel_creation(method, tmp_path):
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(tria, [1, 1], (0., 0.), (1., 1.))
    space = d.FunctionSpace(tria, "P", 1)
    product = ufl.TrialFunction(space) * ufl.TestFunction(space)
    a = product * ufl.dx + product * ufl.ds
    path = tmp_path / "invalid"
    with pytest.raises(NotImplementedError, match="only cell integrals"):
        d.apply(a, d.Function(space), method=method, cache_dir=path)
    assert not path.exists()


def test_p2_simplex_mass_matches_higher_rule(grid, tmp_path):
    tria, _ = grid
    space = d.FunctionSpace(tria, "Lagrange", 2)
    a = ufl.TrialFunction(space) * ufl.TestFunction(space) * ufl.dx
    automatic = d.assemble(a, cache_dir=tmp_path)
    high_order = d.assemble(a, cache_dir=tmp_path, quadrature=d.QGauss(6))
    samples = np.linspace(-1., 1., space.n_dofs)
    np.testing.assert_allclose(automatic.vmult(samples), high_order.vmult(samples), rtol=0, atol=1e-14)


def test_nonaffine_q2_uses_conservative_quadrature(tmp_path, monkeypatch):
    from dealii import assembly

    tria = d.Triangulation()
    d.GridGenerator.hyper_ball(tria)
    tria.refine_global(1)
    assert not tria._handle.has_affine_cells()
    space = d.FunctionSpace(tria, "Q", 2)
    p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    a = ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
    native = assembly._native()
    assemble_form = native.assemble_form
    orders = []

    def record_order(handler, mapping, order, kernel):
        orders.append(order)
        return assemble_form(handler, mapping, order, kernel)

    monkeypatch.setattr(native, "assemble_form", record_order)
    automatic = d.assemble(a, cache_dir=tmp_path)
    specified = d.assemble(a, quadrature=d.QGauss(4), cache_dir=tmp_path)
    assert orders == [4, 4]
    samples = np.linspace(-1., 1., space.n_dofs)
    np.testing.assert_allclose(automatic.vmult(samples), specified.vmult(samples), atol=1e-14)


def test_separately_prepared_constraints_keep_selected_mapping(tmp_path, monkeypatch):
    from dealii import assembly

    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [2, 1], (0., 0.), (2., 1.))
    space = d.FunctionSpace(tria, "Q", 1)
    mapping = d.MappingQ1()
    state, v = d.Function(space), ufl.TestFunction(space)
    residual = state * v * ufl.dx
    tangent = ufl.derivative(residual, state, ufl.TrialFunction(space))
    constraints = assembly.prepare_constraints(space, mapping=mapping)
    assert constraints._mapping is mapping
    assert constraints.homogeneous()._mapping is mapping

    def unexpected_default(*args):
        pytest.fail("A geometry was resolved again for separately prepared constraints")

    monkeypatch.setattr(d.Triangulation, "get_default_mapping", unexpected_default)
    system = assembly.assemble_nonlinear_system(tangent, residual, constraints, cache_dir=tmp_path)
    assert system.constraints._mapping is mapping
    np.testing.assert_array_equal(system.rhs, 0)


def test_scalar_triangle_nonlinear_residual_and_lifting(tmp_path):
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(
        tria, [2, 2], (0., 0.), (2., 1.), colorize=True
    )
    space = d.FunctionSpace(tria, "P", 2)
    u, v = d.Function(space), ufl.TestFunction(space)
    exact = 1 + ufl.SpatialCoordinate(tria)[0] / 2
    residual = (ufl.inner(ufl.grad(u), ufl.grad(v)) + (u**3 - exact**3) * v) * ufl.dx
    bcs = [d.DirichletBC(space, 1, 0), d.DirichletBC(space, 2, 1)]
    mapping = tria.get_default_mapping()
    rule = d.QGauss(5)
    options = dict(mapping=mapping, cache_dir=tmp_path, quadrature=rule)
    report = d.solve(residual == 0, u, bcs, backend="gmres", atol=1e-12, rtol=1e-12, **options)
    assert report.converged
    assert d.assemble((u - exact)**2 * ufl.dx, **options) < 1e-18
