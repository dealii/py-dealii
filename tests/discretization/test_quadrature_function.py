"""Symbolic quadrature coefficient storage and native assembly."""

import numpy as np
import pytest
import ufl

import dealii as d
from dealii.binding import bind_form
from dealii_ufl.forms import FormLoweringError

pytest.importorskip("dealii._native")


def test_quadrature_function_storage_identity_and_copy():
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)
    coefficient = d.QuadratureFunction(mesh, d.QGauss(2), shape=(3, 3))
    alias = d.QuadratureFunction.from_data(coefficient.data)
    clone = coefficient.copy()
    identity = hash(coefficient)
    with coefficient.edit() as values:
        values[:] = 2.0
    assert coefficient.shape == (3, 3)
    assert coefficient.ufl_domains() == (mesh.ufl_domain(),)
    assert coefficient.reference_cell == "quadrilateral"
    assert hash(coefficient) == identity
    assert clone != coefficient
    assert np.shares_memory(coefficient.values, alias.values)
    assert not np.shares_memory(coefficient.values, clone.values)
    np.testing.assert_array_equal(alias.values, 2.0)
    np.testing.assert_array_equal(clone.values, 0.0)


def test_deferred_affine_equation_rejects_quadrature_storage():
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)
    space = d.FunctionSpace(mesh, "Q", 1)
    coefficient = d.QuadratureFunction(mesh, d.QGauss(2))
    constraints = d.AffineConstraints(space.dof_handler)
    with pytest.raises(NotImplementedError, match="Deferred affine UFL equations.*QuadratureFunction"):
        constraints.add_constraint(coefficient * ufl.TestFunction(space) * ufl.dx, value=1.)
    constraints.close()


def test_bound_form_captures_fresh_quadrature_values(tmp_path):
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)
    coefficient = d.QuadratureFunction(mesh, d.QGauss(2))
    bound = bind_form(coefficient * ufl.dx, cache_dir=tmp_path)
    original = bound.prepare().quadrature_coefficients[0]
    with coefficient.edit() as values:
        values[:] = 2.0
    edited = bound.prepare().quadrature_coefficients[0]
    assert original.cells == edited.cells == (0,)
    np.testing.assert_array_equal(original.values, 0.0)
    np.testing.assert_array_equal(edited.values, 2.0)
    np.testing.assert_array_equal(edited.points, coefficient.reference_points)


def test_assembly_checks_order_and_observes_motion_and_edits(tmp_path):
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [2, 1], (0., 0.), (2., 1.))
    points = [[.2, .7], [.8, .1]]
    weights = [.25, .75]
    rule = d.Quadrature(points, weights)
    coefficient = d.QuadratureFunction(mesh, rule)
    with coefficient.edit() as values:
        values[:] = [[1., 3.], [7., 13.]]
    bound = bind_form(coefficient * ufl.dx, cache_dir=tmp_path)
    assert d.assemble(bound) == pytest.approx(14.)
    with pytest.raises(ValueError, match="points or order"):
        d.assemble(bound, quadrature=d.Quadrature(points[::-1], weights))
    with coefficient.edit() as values:
        values[:] += 2.
    assert d.assemble(bound, quadrature=rule) == pytest.approx(18.)
    with mesh.edit_vertices() as vertices:
        vertices[:, 0] *= 2.
    assert d.assemble(bound) == pytest.approx(36.)
    mesh.refine_global(1)
    with pytest.raises(ValueError, match="stale"):
        d.assemble(bound)


def test_tensor_stress_and_vector_force_match_manual_3d_load(tmp_path):
    api = d.Dimensions(3, 3)
    mesh = api.Triangulation()
    api.GridGenerator.hyper_cube(mesh)
    space = api.VectorFunctionSpace(mesh, "Q", 1)
    rule = api.QGauss(2)
    test = ufl.TestFunction(space)
    force = api.QuadratureFunction(mesh, rule, shape=(3,))
    stress = api.QuadratureFunction(mesh, rule, shape=(3, 3))
    with force.edit() as values:
        values[:] = np.arange(24.).reshape(1, 8, 3) / 5.
    with stress.edit() as values:
        values[:] = np.arange(72.).reshape(1, 8, 3, 3) / 7.
    field = api.Function(space)
    with field.edit() as values:
        values[:] = .25
    integrand = ufl.dot(force + field, test) - ufl.inner(stress, ufl.sym(ufl.grad(test)))
    actual = api.assemble(integrand * ufl.dx, quadrature=rule, cache_dir=tmp_path)
    fe = api.FEValues(space, rule)
    expected = np.zeros(space.n_dofs)
    for cell in space.active_cells():
        fe.reinit(cell)
        shapes, gradients = fe.shape_values, fe.shape_gradients
        symmetric = .5 * (gradients + gradients.swapaxes(-1, -2))
        density = np.einsum("qic,qc->qi", shapes, force.values[0] + .25)
        density -= np.einsum("qicd,qcd->qi", symmetric, stress.values[0])
        expected[cell.dof_indices] += fe.JxW @ density
    np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-12)
    np.testing.assert_allclose(actual.reshape(-1).sum(), np.mean(force.values[0].sum(axis=1)) + .75,
                               rtol=0., atol=1e-12)


def test_sampled_derivatives_and_faces_are_rejected(tmp_path):
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)
    coefficient = d.QuadratureFunction(mesh, d.QGauss(2))
    with pytest.raises(FormLoweringError, match="derivatives of quadrature"):
        bind_form(ufl.inner(ufl.grad(coefficient), ufl.grad(coefficient)) * ufl.dx,
                  cache_dir=tmp_path)
    with pytest.raises(FormLoweringError, match="require a cell integral"):
        bind_form(coefficient * ufl.ds, cache_dir=tmp_path)
