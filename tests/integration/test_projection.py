"""Verify physical L² projection with independent sampled residuals."""

import numpy as np
import pytest
import ufl

import dealii as d


_DISKS = np.array([
    (0., 0., .025), (-.135, 0., .05), (.17, 0., .03),
    (-.25, 0., .02), (-.05, -.15, .015),
])


def _disk_union(points):
    offset = points[:, None, :] - _DISKS[None, :, :2]
    return (np.sum(offset**2, axis=-1) < _DISKS[:, 2]**2).any(axis=1)


def _orthogonality(space, projected, sample, rule, *, mapping=None, context=d):
    residual = np.zeros(space.n_dofs)
    evaluator = context.FEValues(space, rule, mapping=mapping)
    for cell in space.active_cells():
        evaluator.reinit(cell)
        shapes = evaluator.shape_values
        predicted = evaluator.get_function_values(projected)
        discrepancy = predicted - sample(evaluator.quadrature_points)
        if discrepancy.ndim == 1:
            shapes = shapes[..., None]
            discrepancy = discrepancy[:, None]
        np.add.at(residual, cell.dof_indices, np.einsum(
            "qic,qc,q->i", shapes, discrepancy, evaluator.JxW,
        ))
    np.testing.assert_allclose(residual, 0., rtol=0., atol=2e-12)


def test_step24_disks_use_requested_quadrature_without_nodal_sampling(tmp_path):
    mesh = d.Triangulation()
    d.GridGenerator.hyper_ball(mesh)
    mesh.refine_global(5)
    V = d.FunctionSpace(mesh, "Q", 1)
    rule = d.QGauss(2)
    calls = 0

    def initial_pressure(points):
        nonlocal calls
        calls += 1
        assert points.shape == (4, 2)
        return _disk_union(points).astype(float)

    projected = d.project(initial_pressure, V, quadrature=rule)
    assert calls == mesh.n_active_cells()
    values = projected.snapshot()[1]
    assert np.linalg.norm(values) > .5
    _orthogonality(V, projected, _disk_union, rule)

    x = ufl.SpatialCoordinate(mesh)
    indicator = ufl.as_ufl(0)
    for x0, y0, radius in _DISKS:
        inside = ufl.lt((x[0] - x0)**2 + (x[1] - y0)**2, radius**2)
        indicator = ufl.conditional(inside, 1, indicator)
    symbolic = d.VectorTools.project(V, indicator, rule, linear_solver="cg",
                                     preconditioner="identity", rtol=0., atol=1e-13,
                                     cache_dir=tmp_path)
    np.testing.assert_allclose(symbolic.snapshot()[1], values, rtol=0., atol=2e-9)


def test_callable_and_discrete_projection_on_curved_geometry(tmp_path):
    mesh = d.Triangulation()
    d.GridGenerator.hyper_ball(mesh)
    V = d.FunctionSpace(mesh, "Q", 1)
    mapping = d.MappingQ(2)
    rule = d.QGauss(3)

    def source(points):
        return 2. + points[:, 0]**2 - points[:, 1]

    projected = d.project(source, V, quadrature=rule, mapping=mapping,
                          solver="gmres", rtol=0., atol=1e-12)
    _orthogonality(V, projected, source, rule, mapping=mapping)
    x = ufl.SpatialCoordinate(mesh)
    from_ufl = d.project(2. + x[0]**2 - x[1], V, quadrature=rule, mapping=mapping,
                         cache_dir=tmp_path)
    np.testing.assert_allclose(from_ufl.snapshot()[1], projected.snapshot()[1],
                               rtol=0., atol=2e-10)
    recovered = d.project(projected, V, quadrature=rule, mapping=mapping, cache_dir=tmp_path)
    assert recovered is not projected
    np.testing.assert_allclose(recovered.snapshot()[1], projected.snapshot()[1],
                               rtol=0., atol=2e-12)


def test_volume_vector_projection_via_dimension_namespace(tmp_path):
    ctx = d.Dimensions(3)
    mesh = ctx.Triangulation()
    ctx.GridGenerator.hyper_cube(mesh)
    V = ctx.VectorFunctionSpace(mesh, "Q", 1, components=2)
    rule = ctx.QGauss(2)

    def source(points):
        return np.column_stack((1. + points[:, 0], points[:, 2] - 2.))

    field = ctx.VectorTools.project(V, source, rule, solver="gmres", atol=1e-12, rtol=0.)
    _orthogonality(V, field, source, rule, context=ctx)
    evaluator = ctx.FEValues(V, rule)
    evaluator.reinit(next(iter(V.active_cells())))
    np.testing.assert_allclose(evaluator.get_function_values(field), source(evaluator.quadrature_points),
                               rtol=0., atol=3e-12)
    x = ufl.SpatialCoordinate(mesh)
    symbolic = ctx.project(ufl.as_vector((1. + x[0], x[2] - 2.)), V, quadrature=rule,
                           cache_dir=tmp_path)
    np.testing.assert_allclose(symbolic.snapshot()[1], field.snapshot()[1], rtol=0., atol=3e-12)


def test_plane_triangle_callable_recovers_a_linear_field():
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(
        mesh, [2, 1], (0., 0.), (1., 1.),
    )
    V = d.FunctionSpace(mesh, "P", 1)
    rule = d.QGauss(2)

    def source(points):
        return 2. * points[:, 0] + points[:, 1]

    field = d.project(source, V, quadrature=rule)
    evaluator = d.FEValues(V, rule)
    for cell in V.active_cells():
        evaluator.reinit(cell)
        np.testing.assert_allclose(evaluator.get_function_values(field),
                                   source(evaluator.quadrature_points), rtol=0., atol=2e-12)


def test_projection_constraints_and_invalid_combinations():
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)
    V = d.FunctionSpace(mesh, "Q", 1)
    constant = lambda points: np.full(len(points), 3.)
    result = d.project(constant, V)
    np.testing.assert_allclose(result.snapshot()[1], 3., rtol=0., atol=2e-12)
    solver = d.SolverCG(d.SolverControl(40, 1.e-12))
    configured = d.project(constant, V, linear_solver=solver, preconditioner="identity")
    np.testing.assert_allclose(configured.snapshot()[1], result.snapshot()[1], rtol=0., atol=2e-12)
    constraints = d.AffineConstraints(V.dof_handler)
    constraints.add_constraint(0, [], inhomogeneity=1.)
    constraints.close()
    result = d.project(constant, V, constraints=constraints)
    assert result.snapshot()[1][0] == pytest.approx(1., abs=1e-14)
    bcs = (d.DirichletBC(V, 2., 0),)
    prescribed = d.project(constant, V, bcs=bcs)
    np.testing.assert_allclose(prescribed.snapshot()[1], 2., rtol=0., atol=1e-14)
    with pytest.raises(TypeError, match="only one"):
        d.project(constant, V, solver="cg", linear_solver="cg")
    with pytest.raises(ValueError, match="Explicit constraints replace"):
        d.project(constant, V, constraints=constraints, bcs=bcs)
    with pytest.raises(ValueError, match="must have shape"):
        d.project(lambda x: np.zeros((len(x), 2)), V)
    with pytest.raises(ValueError, match="finite"):
        d.project(lambda x: np.full(len(x), np.inf), V)
    with pytest.raises(TypeError, match="real numeric"):
        d.project(lambda x: np.zeros(len(x), dtype=complex), V)
    other_mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(other_mesh)
    other = d.Function(d.FunctionSpace(other_mesh, "Q", 1))
    with pytest.raises(ValueError, match="domain|mesh|triangulation"):
        d.project(other, V)
    d.DoFRenumbering.Cuthill_McKee(V.dof_handler)
    with pytest.raises(ValueError, match="stale"):
        d.project(constant, V)
