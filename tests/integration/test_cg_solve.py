"""Check both serial CG entry points and the reconstructed free residual."""

import numpy as np
import pytest
import ufl

import dealii as d

native = pytest.importorskip("dealii._native")


def _poisson(degree, adaptive):
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [3, 3], (0., 0.), (1., 1.))
    if adaptive:
        next(iter(mesh.active_cells())).set_refine_flag()
        mesh.execute_coarsening_and_refinement()
    space = d.FunctionSpace(mesh, "Q", degree)
    p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    x, y = ufl.SpatialCoordinate(mesh)
    a = ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
    L = (1 + x + y) * v * ufl.dx
    bcs = [d.DirichletBC(space, 1 + x + 2 * y, "on_boundary")]
    return space, a, L, bcs


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("adaptive", [False, True])
def test_cg_routes_and_free_residual(degree, adaptive, tmp_path):
    space, a, L, bcs = _poisson(degree, adaptive)
    quadrature = d.QGauss(degree + 1)
    assembly = dict(quadrature=quadrature, cache_dir=tmp_path)
    builder = d.SystemAssembler(space, bcs)
    flags = (d.update_values | d.update_gradients | d.update_quadrature_points
             | d.update_JxW_values)
    fe = d.FEValues(space, quadrature, flags=flags)
    for cell in space.active_cells():
        fe.reinit(cell)
        gradients, weights = fe.shape_gradients, fe.JxW
        forcing = 1 + fe.quadrature_points.sum(axis=1)
        local_A = np.einsum("qid,qjd,q->ij", gradients, gradients, weights)
        local_b = fe.shape_values.T @ (forcing * weights)
        builder.add(cell, local_A, local_b)
    system = builder.finalize()

    direct = d.Function(space)
    d.solve(system, direct)
    raw_A, raw_b = d.assemble(a, **assembly), d.assemble(L, **assembly)
    dofs = space.n_dofs
    free = [i for i in range(dofs) if not system.constraints.is_constrained(i)]
    lift = np.asarray(system.constraints.distribute([0.] * dofs))
    extension = np.column_stack([
        np.asarray(system.constraints.distribute(unit.tolist())) - lift
        for unit in np.eye(dofs)[free]
    ])

    for preconditioner in ("identity", "ssor"):
        for tolerance in (1e-6, 1e-12):
            options = dict(backend="cg", preconditioner=preconditioner,
                           rtol=tolerance, atol=0., max_iterations=1000)
            if preconditioner == "ssor":
                options["omega"] = 1.2
            manual, variational = d.Function(space), d.Function(space)
            manual.assign(np.full(dofs, -10.))
            report = d.solve(system, manual, **options)
            other = d.solve(a == L, variational, bcs, **assembly, **options)
            assert report.iterations == other.iterations > 0
            values = manual.snapshot()[1]
            np.testing.assert_allclose(values, variational.snapshot()[1], rtol=0., atol=2e-13)
            np.testing.assert_allclose(values, direct.snapshot()[1], rtol=0.,
                                       atol=1e-4 if tolerance == 1e-6 else 2e-10)
            target = tolerance * np.linalg.norm(system.rhs)
            assert report.residual_tolerance == pytest.approx(target, rel=2e-14)
            for result, field in ((report, manual), (other, variational)):
                assert result.converged and result.termination_reason == "solved"
                assert result.linear_solves == 1
                assert result.residual_history == (result.algebraic_residual_norm,)
                assert result.monitored_residual_norm <= result.residual_tolerance
                assert result.algebraic_residual_norm <= result.residual_tolerance
                assert result.free_residual_norm <= result.residual_tolerance
                physical = extension.T @ (np.asarray(raw_A.vmult(field.snapshot()[1].tolist())) - raw_b)
                assert result.free_residual_norm == pytest.approx(np.linalg.norm(physical), abs=2e-13)
            if adaptive:
                full = np.asarray(system.matrix.vmult(values.tolist())) - system.rhs
                assert np.linalg.norm(full) > 1e-2


def test_step3_identity_and_ssor_on_the_same_square(tmp_path):
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh, -1., 1.)
    mesh.refine_global(5)
    space = d.FunctionSpace(mesh, "Q", 1)
    p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    a = ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
    bcs = [d.DirichletBC(space, 0., "on_boundary")]
    system = d.assemble_system(a, v * ufl.dx, bcs, quadrature=d.QGauss(2), cache_dir=tmp_path)
    identity, ssor, direct = (d.Function(space) for _ in range(3))
    identity_report = d.solve(system, identity, backend="cg", preconditioner="identity")
    ssor_report = d.solve(system, ssor, backend="cg")
    d.solve(system, direct)
    assert space.n_dofs == 1089
    # The independent FEValues step-3 fixture in serial_system.cc uses the
    # tutorial's MatrixTools boundary elimination and reports the native count.
    assert identity_report.iterations == 36
    assert 0 < ssor_report.iterations < identity_report.iterations
    for report, field in ((identity_report, identity), (ssor_report, ssor)):
        values = field.snapshot()[1]
        free_residual = np.linalg.norm(np.asarray(system.matrix.vmult(values.tolist())) - system.rhs)
        assert free_residual == pytest.approx(report.free_residual_norm, abs=1e-14)
        assert free_residual <= 1e-6 * np.linalg.norm(system.rhs)
        np.testing.assert_allclose(values, direct.snapshot()[1], rtol=0., atol=1e-6)


def test_step4_identity_on_hexahedra(tmp_path):
    if native._for_dimensions(3, 3) is None:
        pytest.skip("This runtime has no (3, 3) pair")
    d3 = d.Dimensions(3)
    mesh = d3.Triangulation()
    d3.GridGenerator.hyper_cube(mesh, -1., 1.)
    mesh.refine_global(4)
    space = d3.FunctionSpace(mesh, "Q", 1)
    p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    x = ufl.SpatialCoordinate(mesh)
    a = ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
    L = sum(4 * x[i]**4 for i in range(3)) * v * ufl.dx
    bcs = [d3.DirichletBC(space, ufl.dot(x, x), "on_boundary")]
    assembly = dict(quadrature=d3.QGauss(2), cache_dir=tmp_path)
    system = d3.assemble_system(a, L, bcs, **assembly)
    assembled, variational, direct = (d3.Function(space) for _ in range(3))
    options = dict(backend="cg", preconditioner="identity")
    report = d3.solve(system, assembled, **options)
    other = d3.solve(a == L, variational, bcs, **assembly, **options)
    d3.solve(system, direct)
    assert space.n_dofs == 4913
    assert report.iterations == other.iterations > 0
    assert report.free_residual_norm <= report.residual_tolerance
    np.testing.assert_allclose(assembled.snapshot()[1], variational.snapshot()[1], rtol=0., atol=2e-13)
    np.testing.assert_allclose(assembled.snapshot()[1], direct.snapshot()[1], rtol=0., atol=2e-5)
