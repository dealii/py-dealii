"""Compare curved UFL integration with direct deal.II cell and face loops."""

import math

import dealii as d
import numpy as np
import pytest
import ufl
from dealii.binding import bind_form


def direct_integrals(tria, mapping, rule):
    # The pinned step-10 program uses these same cell and boundary loops.
    space = d.FunctionSpace(tria, "Q", 1)
    volume = d.FEValues(space, rule, mapping=mapping)
    boundary = d.FEFaceValues(space, rule, mapping=mapping)
    area = perimeter = moment = flux = 0.0
    for cell in space.active_cells():
        volume.reinit(cell)
        area += volume.JxW.sum()
        moment += np.dot(volume.quadrature_points[:, 0] ** 2, volume.JxW)
        for index, face in enumerate(cell.faces()):
            if face.at_boundary:
                boundary.reinit(cell, index)
                perimeter += boundary.JxW.sum()
                flux += np.dot(
                    boundary.quadrature_points[:, 0] * boundary.normal_vectors[:, 0],
                    boundary.JxW,
                )
    return area, perimeter, moment, flux


@pytest.mark.parametrize("disk", [False, True])
def test_curved_measures_match_direct_loops(disk, tmp_path):
    tria = d.Triangulation()
    if disk:
        d.GridGenerator.hyper_ball(tria)
    else:
        d.GridGenerator.hyper_cube(tria)
    dx, ds = ufl.dx(domain=tria), ufl.ds(domain=tria)
    x = ufl.SpatialCoordinate(tria)
    n = ufl.FacetNormal(tria)
    rule = d.QGauss(4)
    forms = (1 * dx, 1 * ds, x[0] ** 2 * dx, x[0] * n[0] * ds)
    for refinement in range(2):
        bound = [bind_form(form, cache_dir=tmp_path) for form in forms]
        observed = {}
        for order in (1, 4, 2, 3, 4):
            mapping = d.MappingQ(order)
            expected = direct_integrals(tria, mapping, rule)
            actual = tuple(d.assemble(form, mapping=mapping, quadrature=rule) for form in bound)
            np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-13)
            combined = d.assemble(1 * dx + 1 * ds, mapping=mapping, quadrature=rule,
                                  cache_dir=tmp_path)
            assert combined == pytest.approx(sum(expected[:2]), abs=2e-13, rel=0)
            if order in observed:
                assert actual == observed[order]
            observed[order] = actual
        if disk:
            assert abs(observed[4][0] - math.pi) < abs(observed[1][0] - math.pi)
            assert abs(observed[4][1] - 2 * math.pi) < abs(observed[1][1] - 2 * math.pi)
        else:
            assert observed[4][:2] == pytest.approx((1, 4), abs=2e-13, rel=0)
        if refinement == 0:
            tria.refine_global(1)
            with pytest.raises(ValueError, match="stale"):
                d.assemble(bound[0], mapping=d.MappingQ(3), quadrature=rule)


def test_curved_quadrature_selection_and_boundary_id_without_space(tmp_path, monkeypatch):
    tria = d.Triangulation()
    d.GridGenerator.hyper_cube(tria, colorize=True)
    dx, ds = ufl.dx(domain=tria), ufl.ds(domain=tria)
    mapping = d.MappingQ(3)

    def unexpected_space(*args, **kwargs):
        pytest.fail("A geometry-only integral must not synthesize a finite element space")

    monkeypatch.setattr("dealii.assembly.FunctionSpace", unexpected_space)
    def assemble(form, **kwargs):
        return d.assemble(form, mapping=mapping, cache_dir=tmp_path, **kwargs)

    assert assemble(1 * dx) == pytest.approx(1.0)
    assert assemble(1 * ds) == pytest.approx(4.0)
    assert assemble(1 * ds(1)) == pytest.approx(1.0)
    assert assemble(1 * ds(99)) == 0.0
    cell_rule = d.Quadrature([[0.5, 0.5]], [1.0])
    face_rule = d.Quadrature([[0.5]], [1.0])
    assert assemble(1 * dx, quadrature=cell_rule) == pytest.approx(1.0)
    assert assemble(1 * ds(1), quadrature=face_rule) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="integration dimension"):
        assemble(1 * ds, quadrature=cell_rule)
    with pytest.raises(ValueError, match="Mixed dx/ds"):
        assemble(1 * dx + 1 * ds, quadrature=cell_rule)


def test_curved_auto_rule_and_geometry_validation(tmp_path):
    tria = d.Triangulation()
    d.GridGenerator.hyper_ball(tria)
    mapping = d.MappingQ(3)
    form = 1 * ufl.ds(domain=tria)
    auto = d.assemble(form, mapping=mapping, cache_dir=tmp_path)
    explicit = d.assemble(form, mapping=mapping, quadrature=d.QGauss(5), cache_dir=tmp_path)
    assert auto == explicit
    metadata = 1 * ufl.ds(domain=tria, metadata={"quadrature_degree": 2})
    metadata_value = d.assemble(metadata, mapping=mapping, cache_dir=tmp_path)
    order_two = d.assemble(form, mapping=mapping, quadrature=d.QGauss(2), cache_dir=tmp_path)
    assert metadata_value == order_two
    assert abs(metadata_value - auto) > 1e-8

    space = d.FunctionSpace(tria, "Q", 2)
    field = d.Function(space).assign(np.ones(space.n_dofs))
    with pytest.raises(ValueError, match="scalar FE_Q field of degree one"):
        d.assemble(field * ufl.dx, mapping=mapping, cache_dir=tmp_path)
    with pytest.raises(ValueError, match="scalar FE_Q field of degree one"):
        d.errornorm(lambda point: 0., field, "L2", mapping=mapping)
    with pytest.raises((TypeError, ValueError), match="dimensions|Mapping"):
        d.assemble(form, mapping=d.Dimensions(3).MappingQ(3), cache_dir=tmp_path)
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(
        tria, [1, 1], (0., 0.), (1., 1.),
    )
    with pytest.raises(ValueError, match="reference cell"):
        d.assemble(1 * ufl.dx(domain=tria), mapping=mapping, cache_dir=tmp_path)


def direct_step11(space, mapping, rule, coefficients):
    """Use the cell and boundary loops of deal.II 9.8 step-11 before constraints."""
    cell_values = d.FEValues(space, rule, mapping=mapping)
    face_values = d.FEFaceValues(space, rule, mapping=mapping)
    stiffness = np.zeros((space.n_dofs, space.n_dofs))
    volume_load = np.zeros(space.n_dofs)
    flux_load = np.zeros(space.n_dofs)
    field_flux_load = np.zeros(space.n_dofs)
    for cell in space.active_cells():
        ids = cell.dof_indices
        cell_values.reinit(cell)
        gradients, weights = cell_values.shape_gradients, cell_values.JxW
        stiffness[np.ix_(ids, ids)] += np.einsum("qid,qjd,q->ij", gradients, gradients, weights)
        volume_load[ids] -= 2 * cell_values.shape_values.T @ weights
        for face_no, face in enumerate(cell.faces()):
            if face.at_boundary:
                face_values.reinit(cell, face_no)
                basis, weights = face_values.shape_values, face_values.JxW
                flux_load[ids] += basis.T @ weights
                flux = ((basis @ coefficients[ids]) * face_values.quadrature_points[:, 0]
                        * face_values.normal_vectors[:, 0])
                field_flux_load[ids] += basis.T @ (flux * weights)
    return stiffness, volume_load, flux_load, field_flux_load


def dense_matrix(matrix, size):
    return np.column_stack([matrix.vmult(column) for column in np.eye(size)])


class Zero(d.SpatialFunction):
    def value(self, point, component=0):
        return 0.

    def gradient(self, point, component=0):
        return np.zeros_like(point)


@pytest.mark.parametrize("refinements", [0, 1])
def test_curved_q1_forms_match_direct_step11_and_h1_seminorm(refinements, tmp_path):
    tria = d.Triangulation()
    d.GridGenerator.hyper_ball(tria)
    tria.refine_global(refinements)
    space = d.FunctionSpace(tria, "Q", 1)
    trial, test = ufl.TrialFunction(space), ufl.TestFunction(space)
    x, normal = ufl.SpatialCoordinate(tria), ufl.FacetNormal(tria)
    coefficients = np.linspace(-1., 1., space.n_dofs)
    field = d.Function(space).assign(coefficients)
    laplace = ufl.inner(ufl.grad(trial), ufl.grad(test)) * ufl.dx
    volume = -2 * test * ufl.dx
    flux = test * ufl.ds(0)
    field_flux = field * x[0] * normal[0]
    a, f, g, weighted_g, functional, L = (
        bind_form(form, cache_dir=tmp_path)
        for form in (
            laplace, volume, flux, field_flux * test * ufl.ds, field_flux * ufl.ds,
            volume + flux,
        )
    )
    norm_rule = d.QGauss(7)
    observed_flux = {}
    for degree in (1, 2, 3, 2):
        mapping = d.MappingQ(degree)
        rule = d.QGauss(5)
        expected_a, expected_f, expected_g, expected_weighted_g = direct_step11(
            space, mapping, rule, coefficients,
        )
        opts = dict(mapping=mapping, quadrature=rule)
        matrix = d.assemble(a, **opts)
        np.testing.assert_allclose(dense_matrix(matrix, space.n_dofs), expected_a, rtol=0, atol=4e-14)
        np.testing.assert_allclose(matrix.vmult(np.ones(space.n_dofs)), 0., rtol=0, atol=4e-14)
        np.testing.assert_allclose(d.assemble(f, **opts), expected_f, rtol=0, atol=4e-14)
        np.testing.assert_allclose(d.assemble(g, **opts), expected_g, rtol=0, atol=4e-14)
        np.testing.assert_allclose(d.assemble(weighted_g, **opts), expected_weighted_g,
                                   rtol=0, atol=4e-14)
        assert d.assemble(functional, **opts) == pytest.approx(
            expected_weighted_g.sum(), rel=0, abs=4e-14,
        )
        system = d.assemble_system(a, L, **opts)
        np.testing.assert_allclose(dense_matrix(system.matrix, space.n_dofs), expected_a,
                                   rtol=0, atol=4e-14)
        np.testing.assert_allclose(system.rhs, expected_f + expected_g, rtol=0, atol=4e-14)
        if degree in observed_flux:
            assert observed_flux[degree] == pytest.approx(system.rhs.sum(), abs=2e-14)
        observed_flux[degree] = system.rhs.sum()

        if degree > 1:
            auto = d.assemble_system(a, L, mapping=mapping)
            auto_reference = d.assemble_system(a, L, mapping=mapping, quadrature=d.QGauss(degree + 2))
            np.testing.assert_array_equal(auto.rhs, auto_reference.rhs)
            np.testing.assert_array_equal(dense_matrix(auto.matrix, space.n_dofs),
                                          dense_matrix(auto_reference.matrix, space.n_dofs))
            np.testing.assert_array_equal(dense_matrix(d.assemble(a, mapping=mapping), space.n_dofs),
                                          dense_matrix(auto_reference.matrix, space.n_dofs))

        # Integrate the seminorm with a separate quadrature, against zero.
        norm_values = d.FEValues(space, norm_rule, mapping=mapping)
        squared_norm = 0.
        for cell in space.active_cells():
            norm_values.reinit(cell)
            gradients = np.einsum("qid,i->qd", norm_values.shape_gradients,
                                  coefficients[cell.dof_indices])
            squared_norm += np.einsum("qd,qd,q->", gradients, gradients, norm_values.JxW)
        expected_norm = np.sqrt(squared_norm)
        vt = d.VectorTools
        errors = vt.integrate_difference(
            field, Zero(), norm=vt.H1_seminorm, mapping=mapping, quadrature=norm_rule,
        )
        assert vt.compute_global_error(tria, errors, vt.H1_seminorm) == pytest.approx(
            expected_norm, rel=0, abs=2e-14,
        )
        assert d.errornorm(Zero(), field, "H1_seminorm", mapping=mapping,
                           quadrature=norm_rule) == pytest.approx(expected_norm, rel=0, abs=2e-14)
    assert abs(observed_flux[1] - observed_flux[2]) > 1e-3

    cache = d.MappingQCache(2)
    cache.initialize(d.MappingQ(2), tria)
    np.testing.assert_allclose(d.assemble(g, mapping=cache, quadrature=rule), expected_g,
                               rtol=0, atol=4e-14)
    tria.refine_global(1)
    with pytest.raises(ValueError, match="stale"):
        d.assemble(g, mapping=cache, quadrature=rule)
    with pytest.raises(ValueError, match="stale"):
        d.assemble(a, mapping=d.MappingQ(2), quadrature=rule)


def test_coercive_curved_system_solves_with_mapped_dirichlet_values(tmp_path):
    tria = d.Triangulation()
    d.GridGenerator.hyper_ball(tria)
    tria.refine_global(1)
    space = d.FunctionSpace(tria, "Q", 1)
    trial, test = ufl.TrialFunction(space), ufl.TestFunction(space)
    a = (ufl.inner(ufl.grad(trial), ufl.grad(test)) + trial * test) * ufl.dx
    L = 2 * test * ufl.dx
    mapping = d.MappingQ(3)
    solution = d.Function(space)
    boundary = d.DirichletBC(space, lambda point: 2., "on_boundary")
    opts = dict(mapping=mapping, bcs=[boundary], cache_dir=tmp_path)
    report = d.solve(a == L, solution, **opts)
    assert report.converged
    np.testing.assert_allclose(solution.snapshot()[1], 2., rtol=0, atol=3e-14)
    # This direct volume path must use the same compatible mapping and constraints.
    system = d.assemble_system(a, L, **opts)
    d.solve(system, solution)
    np.testing.assert_allclose(solution.snapshot()[1], 2., rtol=0, atol=3e-14)

    # Joint assembly with a Robin term remains coercive and also exercises the
    # mapped exterior contribution in the operator.
    a += trial * test * ufl.ds
    L += 2 * test * ufl.ds
    report = d.solve(a == L, solution, mapping=mapping, cache_dir=tmp_path)
    assert report.converged
    np.testing.assert_allclose(solution.snapshot()[1], 2., rtol=0, atol=3e-14)


@pytest.mark.parametrize("cached", [False, True])
def test_curved_error_rejects_reentrant_geometry_changes(cached):
    tria = d.Triangulation()
    d.GridGenerator.hyper_ball(tria)
    space = d.FunctionSpace(tria, "Q", 1)
    field = d.Function(space)
    source = d.MappingQ(2)
    if cached:
        mapping = d.MappingQCache(2)
        mapping.initialize(source, tria)
    else:
        mapping = source

    def mutate(point):
        if cached:
            mapping.initialize(source, tria)
        else:
            tria.set_manifold(0, d.SphericalManifold((0., 0.)))
        return 0.

    vt = d.VectorTools
    with pytest.raises(ValueError, match="geometry changed|mapping cache changed"):
        vt.integrate_difference(field, mutate, mapping=mapping, quadrature=d.QGauss(4),
                                norm=vt.L2_norm)
