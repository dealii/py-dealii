"""Compare physical scalar coefficient Hessians to analytic and FEValues integrals."""

import numpy as np
import pytest
import ufl

import dealii as d
from dealii.assembly import bind_form

pytest.importorskip("dealii._native")


def rectangular_space(degree):
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [2, 3], (-1., 0.5), (3., 2.))
    return d.FunctionSpace(tria, "Q", degree)


def assign_polynomial(field, function):
    x, y = d.DoFTools.map_dofs_to_support_points(field.function_space.dof_handler).T
    field.assign(function(x, y))


def reference_cell_integrals(field, rule):
    space = field.function_space
    values = d.FEValues(space, rule, flags=(
        d.update_hessians | d.update_JxW_values | d.update_quadrature_points
    ))
    _, coefficients = field.snapshot()
    integrals = []
    for cell in space.active_cells():
        values.reinit(cell)
        hessians = np.einsum("qiab,i->qab", values.shape_hessians, coefficients[cell.dof_indices])
        x, y = values.quadrature_points.T
        weight = 1. + 2. * x + 3. * y
        integrals.append(np.dot(values.JxW, (1. + np.trace(hessians, axis1=1, axis2=2)) * weight))
    return integrals


@pytest.mark.parametrize("discrete_weight", [False, True])
def test_physical_quadratic_laplacian_and_local_reduction(discrete_weight, tmp_path):
    space = rectangular_space(2)
    u = d.Function(space)
    if discrete_weight:
        weight = d.Function(space)
        assign_polynomial(weight, lambda x, y: 1. + 2. * x + 3. * y)
    else:
        x, y = ufl.SpatialCoordinate(space.triangulation)
        weight = 1. + 2. * x + 3. * y
    form = (1 + ufl.div(ufl.grad(u))) * weight * ufl.dx
    bound = bind_form(form, cache_dir=tmp_path)
    rule = d.QGauss(3)
    local = d.LocalAssembler(bound, quadrature=rule)
    weight_integral = 6. * (1. + 2. * 1. + 3. * 1.25)

    polynomials = (
        (lambda x, y: x**2 + 2. * y**2 + 3. * x * y + 4. * x - 5. * y + 7., 6., 3.),
        (lambda x, y: -3. * x**2 + 0.5 * y**2 + 4. * x * y, -5., 4.),
    )
    for polynomial, trace, mixed in polynomials:
        assign_polynomial(u, polynomial)
        expected = (1. + trace) * weight_integral
        actual = d.assemble(bound, quadrature=rule)
        assert actual == pytest.approx(expected, abs=2e-11, rel=0.)
        assert d.assemble(bound) == pytest.approx(expected, abs=2e-11, rel=0.)
        with_boundary = form + 2. * ufl.ds(domain=space.triangulation)
        assert d.assemble(with_boundary, quadrature=rule, cache_dir=tmp_path) == pytest.approx(
            expected + 22., abs=2e-11, rel=0.,
        )
        cells = [local.cell(cell) for cell in space.active_cells()]
        np.testing.assert_allclose(cells, reference_cell_integrals(u, rule),
                                   atol=7e-12, rtol=0.)
        assert sum(cells) == pytest.approx(actual, abs=2e-11, rel=0.)
        cross = d.assemble((u.dx(0).dx(1) + u.dx(1).dx(0)) * ufl.dx,
                           quadrature=rule, cache_dir=tmp_path)
        assert cross == pytest.approx(12. * mixed, abs=3e-12, rel=0.)

    # The native pointwise binder still dispatches ordinary gradient slots.
    assert d.assemble(u.dx(0) * ufl.dx, cache_dir=tmp_path) == pytest.approx(-6., abs=3e-12)


@pytest.mark.parametrize("degree", [1, 2])
def test_affine_fields_have_zero_laplacian_and_q1_mixed_terms_are_sampled(degree, tmp_path):
    u = d.Function(rectangular_space(degree))
    assign_polynomial(u, lambda x, y: 1. + 3. * x - 2. * y)
    laplacian = ufl.div(ufl.grad(u)) * ufl.dx
    assert d.assemble(laplacian, cache_dir=tmp_path) == pytest.approx(0., abs=2e-12)
    assign_polynomial(u, lambda x, y: x * y)
    assert d.assemble(laplacian, cache_dir=tmp_path) == pytest.approx(0., abs=2e-12)
    assert d.assemble(u.dx(0).dx(1) * ufl.dx, cache_dir=tmp_path) == pytest.approx(6., abs=2e-12)


def test_hessians_require_affine_cells_and_a_degree_one_mapping(tmp_path):
    u = d.Function(rectangular_space(1))
    form = ufl.div(ufl.grad(u)) * ufl.dx
    with pytest.raises(ValueError, match="degree-one"):
        d.assemble(form, mapping=d.MappingQ(2), cache_dir=tmp_path)

    tria = d.Triangulation()
    d.GridGenerator.hyper_ball(tria)
    u = d.Function(d.FunctionSpace(tria, "Q", 1))
    form = ufl.div(ufl.grad(u)) * ufl.dx
    with pytest.raises(ValueError, match="affine quadrilateral"):
        d.assemble(form, cache_dir=tmp_path)
    with pytest.raises(ValueError, match="affine quadrilateral"):
        d.LocalAssembler(form, cache_dir=tmp_path)


def test_affine_shear_uses_physical_derivative_axes(tmp_path):
    mesh_path = tmp_path / "sheared.vtk"
    mesh_path.write_text(
        "# vtk DataFile Version 3.0\n"
        "Affine quadrilateral\nASCII\nDATASET UNSTRUCTURED_GRID\n"
        "POINTS 4 double\n0 0 0\n2 0 0\n3 1 0\n1 1 0\n"
        "CELLS 1 5\n4 0 1 2 3\nCELL_TYPES 1\n9\n",
        encoding="ascii",
    )
    tria = d.Triangulation()
    d.GridIn(tria).read_vtk(str(mesh_path))
    u = d.Function(d.FunctionSpace(tria, "Q", 2))
    assign_polynomial(u, lambda x, y: x**2 + 2. * y**2 + 3. * x * y)
    laplacian = ufl.div(ufl.grad(u)) * ufl.dx
    mixed = u.dx(0).dx(1) * ufl.dx
    assert d.assemble(laplacian, cache_dir=tmp_path) == pytest.approx(12., abs=3e-12, rel=0.)
    assert d.assemble(mixed, cache_dir=tmp_path) == pytest.approx(6., abs=3e-12, rel=0.)
