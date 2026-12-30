"""Check UFL quadrature transport against explicit FEValues and reference moments."""

import gc

import numpy as np
import pytest
import ufl

import dealii as d
from dealii._native import KernelDomainError
from dealii.assembly import (
    assemble_nonlinear_system, assemble_residual, assemble_tangent, prepare_constraints,
)
from dealii.binding import bind_form


def close(actual, expected, *, atol=3e-12):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)


def dense(matrix):
    rows, cols = matrix.shape
    return np.array([[matrix.el(i, j) for j in range(cols)] for i in range(rows)])


def square(s=d):
    mesh = s.Triangulation()
    s.GridGenerator.subdivided_hyper_rectangle(mesh, [1, 1], (0., 0.), (1., 1.), colorize=True)
    return s.FunctionSpace(mesh, "Q", 1)


def tensor_basis(points, support):
    # Unit square Q1 basis in the DoF order supplied by deal.II.
    return np.where(support == 1, points[:, None, :], 1 - points[:, None, :]).prod(axis=2)


def test_same_size_rules_change_mass_and_underintegration_is_preserved(tmp_path):
    V = square()
    cell, = V.active_cells()
    ids = cell.dof_indices
    support = d.DoFTools.map_dofs_to_support_points(V.dof_handler)
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = bind_form(p * v * ufl.dx, cache_dir=tmp_path)
    x = ufl.SpatialCoordinate(V.triangulation)[0]
    moment = bind_form(x**2 * ufl.dx, cache_dir=tmp_path)
    results = []

    for points, weights in (
        (np.array([[.75, .2], [.1, .6]]), np.array([.7, .3])),
        (np.array([[.2, .8], [.6, .3]]), np.array([-.15, .95])),
    ):
        phi = tensor_basis(points, support)
        expected = phi.T @ (weights[:, None] * phi)
        expected_moment = weights @ points[:, 0]**2
        rule = d.Quadrature(points, weights)
        fe = d.FEValues(V, rule)
        fe.reinit(cell)
        close(fe.quadrature_points, points)
        close(fe.JxW, weights)
        close(fe.shape_values, phi[:, ids])

        local = d.LocalAssembler(a, quadrature=rule)
        points[:] = 0
        weights[:] = 0
        results.append(dense(d.assemble(a, quadrature=rule)))
        close(d.assemble(moment, quadrature=rule), expected_moment)
        del rule
        gc.collect()
        close(results[-1], expected)
        close(local.assemble(cell), expected[np.ix_(ids, ids)])
        close(local.cell(cell), fe.shape_values.T @ (fe.JxW[:, None] * fe.shape_values))

    assert np.linalg.norm(results[0] - results[1]) > .05
    midpoint = d.Quadrature([[.5, .5]], [1.])
    mass = dense(d.assemble(a, quadrature=midpoint))
    close(mass, np.full((4, 4), 1 / 16))
    assert np.linalg.matrix_rank(mass, tol=1e-12) == 1
    close(d.assemble(moment, quadrature=midpoint), 1 / 4)
    close(d.assemble(moment), 1 / 3)


def test_custom_line_rule_on_marked_face(tmp_path):
    V = square()
    cell, = V.active_cells()
    v = ufl.TestFunction(V)
    y = ufl.SpatialCoordinate(V.triangulation)[1]
    load = (1 + y**2) * v * ufl.ds(1)
    points, weights = np.array([.8, .15]), np.array([.45, .35])
    rule = d.Quadrature(points[:, None], weights)
    opts = dict(cache_dir=tmp_path, quadrature=rule)
    assembler = d.LocalAssembler(load, **opts)
    fe = d.FEFaceValues(V, rule)
    close(assembler.cell(cell), np.zeros(V.n_dofs))
    for face, side in enumerate(cell.faces()):
        actual = assembler.face(cell, face)
        if side.boundary_id != 1:
            close(actual, np.zeros(V.n_dofs))
            continue
        fe.reinit(cell, face)
        close(fe.quadrature_points, np.column_stack((np.ones(2), points)))
        close(fe.JxW, weights)
        close(actual, fe.shape_values.T @ ((1 + points**2) * weights))
        close(d.assemble(load, **opts)[cell.dof_indices], actual)
        close(actual.sum(), weights @ (1 + points**2))
        system = d.assemble_system(ufl.TrialFunction(V) * v * ufl.ds(1), load, **opts)
        close(system.rhs[cell.dof_indices], actual)


def test_pointwise_failures_use_the_supplied_point_order(tmp_path):
    V = square()
    cell, = V.active_cells()
    x = ufl.SpatialCoordinate(V.triangulation)[0]
    form = bind_form(ufl.ln(x - .5) * ufl.dx, cache_dir=tmp_path)
    points = [[.1, .6], [.75, .2]]
    for row, coordinates in enumerate((points, points[::-1])):
        rule = d.Quadrature(coordinates, [.25, .75])
        with pytest.raises(KernelDomainError, match=f"quadrature point {row}"):
            d.assemble(form, quadrature=rule)
        local = d.LocalAssembler(form, quadrature=rule)
        with pytest.raises(KernelDomainError, match=f"quadrature point {row}"):
            local.cell(cell)


@pytest.mark.parametrize("rule", [d.QGaussLobatto(3), d.QIterated(d.QTrapezoid(), 2)])
def test_mixed_rule_local_global_lifting_and_form_solve(tmp_path, rule):
    s = d.Dimensions(2)
    V = square(s)
    cell, = V.active_cells()
    ids = cell.dof_indices
    right = next(i for i, face in enumerate(cell.faces()) if face.boundary_id == 1)
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    x = ufl.SpatialCoordinate(V.triangulation)
    exact = 1 + x[0]
    a = p * v * ufl.dx + 2 * p * v * ufl.ds(1)
    L = exact * v * ufl.dx + 2 * exact * v * ufl.ds(1)
    opts = dict(cache_dir=tmp_path, quadrature=rule)

    cv, fv = s.FEValues(V, rule), s.FEFaceValues(V, rule)
    cv.reinit(cell)
    fv.reinit(cell, right)
    local = s.LocalAssembler(a, L, **opts)

    def verify(tensors, evaluator, factor):
        phi = evaluator.shape_values
        weights = factor * evaluator.JxW
        x_q = evaluator.quadrature_points[:, 0]
        close(tensors[0], phi.T @ (weights[:, None] * phi))
        close(tensors[1], phi.T @ (weights * (1 + x_q)))

    volume, face = local.cell(cell), local.face(cell, right)
    verify(volume, cv, 1)
    verify(face, fv, 2)
    raw_a, raw_b = dense(s.assemble(a, **opts)), s.assemble(L, **opts)
    close(raw_a[np.ix_(ids, ids)], volume[0] + face[0])
    close(raw_b[ids], volume[1] + face[1])
    close(raw_b.sum(), 5.5)

    bcs = [s.DirichletBC(V, 1., 0)]
    points = s.DoFTools.map_dofs_to_support_points(V.dof_handler)
    constrained = points[:, 0] == 0
    free = ~constrained
    system = s.assemble_system(a, L, bcs, **opts)
    close(dense(system.matrix)[np.ix_(free, free)], raw_a[np.ix_(free, free)])
    close(system.rhs[free], raw_b[free] - raw_a[np.ix_(free, constrained)].sum(axis=1))
    u = s.Function(V)
    assert s.solve(a == L, u, bcs=bcs, backend="gmres", **opts).converged
    close(u.snapshot()[1], 1 + points[:, 0])


def test_custom_dimension_validation_checks_both_forms(tmp_path):
    V = square()
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a, L = p * v * ufl.dx, v * ufl.ds(1)
    opts = dict(cache_dir=tmp_path)
    cell = d.Quadrature([[.2, .6]], [1.])
    edge = d.Quadrature([[.4]], [1.])
    with pytest.raises(ValueError, match="dx requires integration dimension 2, got 1"):
        d.assemble(a, quadrature=edge, **opts)
    with pytest.raises(ValueError, match="ds requires integration dimension 1, got 2"):
        d.assemble(L, quadrature=cell, **opts)
    for rule in (cell, edge):
        with pytest.raises(ValueError, match=r"Mixed dx/ds.*2 \(dx\).*1 \(ds\)"):
            d.assemble_system(a, L, quadrature=rule, **opts)
        with pytest.raises(ValueError, match="Mixed dx/ds"):
            d.LocalAssembler(a, L, quadrature=rule, **opts)
        with pytest.raises(ValueError, match="Mixed dx/ds"):
            d.assemble(v * ufl.dx + L, quadrature=rule, **opts)


def test_mapped_triangle_uses_supplied_simplex_rule(tmp_path):
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(mesh, [1, 1], (1., -2.), (3., 1.))
    V = d.FunctionSpace(mesh, "Lagrange", 1)
    points = np.array([[.1, .55], [.6, .1], [.25, .3]])
    weights = np.array([.1, .15, .25])
    rule = d.Quadrature(points, weights)
    mapping = mesh.get_default_mapping()
    opts = dict(cache_dir=tmp_path, mapping=mapping, quadrature=rule)
    x, y = ufl.SpatialCoordinate(mesh)
    form = (x**2 - y) * ufl.dx
    local = d.LocalAssembler(form, **opts)
    fe = d.FEValues(V, rule, mapping=mapping)
    total = 0.
    for cell in V.active_cells():
        vertices = np.asarray(cell.vertices)
        jacobian = vertices[1:] - vertices[0]
        physical = vertices[0] + points @ jacobian
        jxw = abs(np.linalg.det(jacobian)) * weights
        expected = (physical[:, 0]**2 - physical[:, 1]) @ jxw
        fe.reinit(cell)
        close(fe.quadrature_points, physical)
        close(fe.JxW, jxw)
        close(local.cell(cell.triangulation_cell()), expected)
        total += expected
    close(d.assemble(form, **opts), total)

    with pytest.raises(ValueError, match="tensor-product quadrature is incompatible"):
        d.assemble(form, cache_dir=tmp_path, quadrature=d.QGaussLobatto(3))


@pytest.mark.parametrize("dim", [1, 3])
def test_cell_quadrature_respects_dimension_context(tmp_path, dim):
    s = d.Dimensions(dim)
    mesh = s.Triangulation()
    s.GridGenerator.hyper_cube(mesh)
    rule = s.Quadrature([np.linspace(.2, .8, dim)], [.7])
    x = ufl.SpatialCoordinate(mesh)
    close(s.assemble((x[0] + 1) * ufl.dx, quadrature=rule, cache_dir=tmp_path), .84)


def test_nonlinear_and_directional_fevalues_use_the_same_custom_rule(tmp_path):
    V = square()
    cell, = V.active_cells()
    ids = cell.dof_indices
    u, direction = d.Function(V), d.Function(V)
    initial = np.linspace(.9, 1.3, V.n_dofs)
    u.assign(initial)
    direction.assign(np.linspace(.1, .7, V.n_dofs))
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    x = ufl.SpatialCoordinate(V.triangulation)[0]
    R = (u**2 - (1 + x**2)) * v * ufl.dx
    K = ufl.derivative(R, u, p)
    rule = d.Quadrature([[.17, .24], [.81, .3], [.24, .89], [.75, .78]], [.2, .4, .1, .3])
    opts = dict(cache_dir=tmp_path, quadrature=rule)
    constraints = prepare_constraints(V)
    fe = d.FEValues(V, rule)
    fe.reinit(cell)
    phi, weights = fe.shape_values, fe.JxW
    samples = phi @ initial[ids]
    source = 1 + fe.quadrature_points[:, 0]**2
    expected_r = phi.T @ (weights * (samples**2 - source))
    expected_k = phi.T @ ((2 * samples * weights)[:, None] * phi)

    close(assemble_residual(R, constraints, **opts)[ids], expected_r)
    close(dense(assemble_tangent(K, constraints, **opts))[np.ix_(ids, ids)], expected_k)
    system = assemble_nonlinear_system(K, R, constraints, **opts)
    close(system.rhs[ids], -expected_r)
    close(dense(system.matrix)[np.ix_(ids, ids)], expected_k)
    action = d.apply(K, direction, method="fe_values", **opts)
    close(action[ids], expected_k @ direction.snapshot()[1][ids])
    with pytest.raises(TypeError, match="matrix_free.*requires QGauss"):
        d.apply(K, direction, **opts)

    report = d.solve(R == 0, u, J=K, backend="gmres", **opts)
    assert report.converged
    close(u.snapshot()[1][ids], np.linalg.solve(phi, np.sqrt(source)), atol=3e-9)
