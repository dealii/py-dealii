"""Verify signed scalar cell functionals against direct FEValues integration."""

import numpy as np
import pytest
import ufl

import dealii as d
from dealii.binding import bind_form

pytest.importorskip("dealii._native")


def test_volume_functional_preserves_sign_and_active_cell_order(tmp_path):
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [2, 1], (0., 0.), (2., 1.))
    x = ufl.SpatialCoordinate(mesh.ufl_domain())
    volume = (x[0] - 1.) * ufl.dx
    data = d.Dimensions(2, 2).assemble_cells(volume, cache_dir=tmp_path)
    assert data.triangulation is mesh
    np.testing.assert_allclose(np.asarray(data), [-.5, .5], rtol=0., atol=1e-13)
    assert np.asarray(data).sum() == pytest.approx(d.assemble(volume, cache_dir=tmp_path))
    mesh.refine_global(1)
    with pytest.raises(ValueError, match="stale CellData"):
        np.asarray(data)


def test_volume_functional_samples_current_coefficients(tmp_path):
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [2, 1], (0., 0.), (2., 1.))
    space = d.FunctionSpace(mesh, "Q", 1)
    field = d.Function(space)
    rule = d.QGauss(2)
    form = bind_form(field * ufl.dx, cache_dir=tmp_path)
    original = d.assemble_cells(form, quadrature=rule)
    x = ufl.SpatialCoordinate(mesh.ufl_domain())
    field.interpolate(x[0] - 1.)
    actual = d.assemble_cells(form, quadrature=rule)
    fe = d.FEValues(space, rule)
    expected = []
    for cell in space.active_cells():
        fe.reinit(cell)
        expected.append(fe.JxW @ (fe.quadrature_points[:, 0] - 1.))
    np.testing.assert_array_equal(np.asarray(original), [0., 0.])
    np.testing.assert_allclose(np.asarray(actual), expected, rtol=0., atol=1e-13)
    with pytest.raises(ValueError, match="rank-zero"):
        d.assemble_cells(ufl.TestFunction(space) * ufl.dx, cache_dir=tmp_path)
    with pytest.raises(ValueError, match="cell .* and interior facet"):
        d.assemble_cells(field * ufl.ds, cache_dir=tmp_path)


@pytest.mark.parametrize("hanging", [False, True])
def test_interior_functionals_split_signed_integrals_in_both_orientations(hanging, tmp_path):
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [2, 1], (0., 0.), (2., 1.))
    if hanging:
        max(mesh.active_cells(), key=lambda cell: cell.center[0]).set_refine_flag()
        mesh.prepare_coarsening_and_refinement()
        mesh.execute_coarsening_and_refinement()
    space = d.FunctionSpace(mesh, "Q", 1)
    rule = d.QGauss(3)
    x = ufl.SpatialCoordinate(mesh.ufl_domain())
    field, weight = d.Function(space), d.Function(space)
    weight.interpolate(1. + x[1])
    normal = ufl.FacetNormal(mesh.ufl_domain())
    interior = ufl.jump(ufl.grad(field), normal) * ufl.avg(weight) * ufl.dS
    volume = (x[0] - 1.) * ufl.dx

    field.interpolate(x[0])
    bound = bind_form(interior, cache_dir=tmp_path)
    np.testing.assert_allclose(np.asarray(d.assemble_cells(bound, quadrature=rule)),
                               0., rtol=0., atol=1e-13)
    field.interpolate(x[0] + ufl.conditional(ufl.gt(x[0], 1.), 2. * (x[0] - 1.), 0.))
    signed = np.asarray(d.assemble_cells(bound, quadrature=rule))

    evaluator = d.FEInterfaceValues(space, rule)
    expected = np.zeros(mesh.n_active_cells())
    for face in space.interior_faces():
        plus = (face.plus_cell, face.plus_face, face.plus_subface)
        minus = (face.minus_cell, face.minus_face, face.minus_subface)
        integrals = []
        for sides in (plus + minus, minus + plus):
            evaluator.reinit(*sides)
            a, b = evaluator.plus, evaluator.minus
            jump = np.einsum("qd,qd->q", a.get_function_gradients(field), a.normal_vectors)
            jump += np.einsum("qd,qd->q", b.get_function_gradients(field), b.normal_vectors)
            average = .5 * (a.get_function_values(weight) + b.get_function_values(weight))
            integrals.append(a.JxW @ (jump * average))
        assert integrals[0] == pytest.approx(integrals[1], abs=1e-13)
        expected[face.plus_cell.active_cell_index] += .5 * integrals[0]
        expected[face.minus_cell.active_cell_index] += .5 * integrals[0]
    np.testing.assert_allclose(signed, expected, rtol=0., atol=1e-12)
    assert signed.sum() == pytest.approx(-3., abs=1e-12)

    mixed = np.asarray(d.assemble_cells(volume + interior, quadrature=rule, cache_dir=tmp_path))
    only_volume = np.asarray(d.assemble_cells(volume, quadrature=rule, cache_dir=tmp_path))
    np.testing.assert_allclose(mixed, only_volume + expected, rtol=0., atol=1e-12)
    assert mixed.sum() == pytest.approx(-3., abs=1e-12)
    global_total = d.assemble(volume + interior, quadrature=rule, cache_dir=tmp_path)
    assert mixed.sum() == pytest.approx(global_total, abs=1e-12)


def test_geometry_only_interface_counts_physical_face_once(tmp_path):
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [2, 1], (0., 0.), (2., 1.))
    integrand = 1. * ufl.dS(domain=mesh.ufl_domain())
    actual = d.assemble_cells(integrand, quadrature=d.QGauss(2), cache_dir=tmp_path)
    np.testing.assert_allclose(np.asarray(actual), [.5, .5], rtol=0., atol=1e-13)
