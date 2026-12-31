"""Verify high-order tensor-product layouts, assembly and output independently."""

import os

import numpy as np
import pytest
import ufl

import dealii as d


ATOL = 3e-11


def mesh_with_hanging_nodes():
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [2, 2], (0., 0.), (1., 1.), colorize=True)
    next(iter(mesh.active_cells())).set_refine_flag()
    mesh.execute_coarsening_and_refinement()
    return mesh


def exact_field(x, y):
    return x**5 + y**5 + x*y


def test_feq_degrees_and_default_quadrature(tmp_path):
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)

    # Sharing a pointwise kernel cache must not share degree-dependent FE
    # layouts or integration rules. Return to Q2 after the higher degrees.
    for degree in (1, 2, 3, 5, 6, 2):
        explicit_element = d.FE_Q(np.int64(degree))
        handler = d.DoFHandler(mesh)
        handler.distribute_dofs(explicit_element)
        explicit = d.FunctionSpace(mesh, explicit_element, handler)
        for family in ("Q", "Lagrange"):
            space = d.FunctionSpace(mesh, family, degree)
            assert space.ufl_element() == explicit.ufl_element()
            assert space.ufl_element().embedded_superdegree == degree
            assert space.n_dofs == explicit.n_dofs == (degree + 1)**2
            assert space.finite_element.n_dofs_per_cell() == (degree + 1)**2

        cell, = explicit.active_cells()
        nodes = d.DoFTools.map_dofs_to_support_points(handler)
        x, y = nodes.T
        nodal = x**degree * y**degree
        fv = d.FEValues(explicit, d.QGauss(degree + 1))
        fv.reinit(cell)
        qx, qy = fv.quadrature_points.T
        np.testing.assert_allclose(fv.shape_values.sum(axis=1), 1., atol=ATOL, rtol=0)
        np.testing.assert_allclose(fv.shape_values @ nodal[cell.dof_indices], qx**degree * qy**degree,
                                   atol=ATOL, rtol=0)

        p, v = ufl.TrialFunction(explicit), ufl.TestFunction(explicit)
        mass = d.assemble(p*v*ufl.dx, cache_dir=tmp_path)
        actual = nodal @ mass.vmult(nodal)
        assert actual == pytest.approx(1. / (2 * degree + 1)**2, abs=ATOL, rel=0)


@pytest.mark.parametrize("degree", [0, -1, True, 2.5])
def test_feq_invalid_degrees(degree):
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)
    with pytest.raises(ValueError, match="positive integer"):
        d.FunctionSpace(mesh, "Q", degree)
    with pytest.raises(ValueError if degree in (0, -1) else TypeError, match="degree"):
        d.FE_Q(degree)


def test_step9_initial_mesh_has_q5_layout(tmp_path):
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)
    mesh.refine_global(3)
    space = d.FunctionSpace(mesh, "Q", 5)
    assert mesh.n_active_cells() == 64
    assert space.finite_element.n_dofs_per_cell() == 36
    assert space.n_dofs == 1681
    p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    mass = d.assemble(p*v*ufl.dx, quadrature=d.QGauss(6), cache_dir=tmp_path)
    nodes = d.DoFTools.map_dofs_to_support_points(space.dof_handler)
    x5 = nodes[:, 0]**5
    assert x5 @ mass.vmult(x5) == pytest.approx(1. / 11., abs=ATOL, rel=0)


def test_q5_grouped_assembly_and_solve_on_nonconforming_grid(tmp_path):
    mesh = mesh_with_hanging_nodes()
    space = d.FunctionSpace(mesh, "Q", 5)
    p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    x, y = ufl.SpatialCoordinate(mesh)
    dx, ds = ufl.dx(domain=mesh), ufl.ds(domain=mesh)
    exact = exact_field(x, y)
    source = -20 * (x**3 + y**3)
    a = ufl.inner(ufl.grad(p), ufl.grad(v))*dx + p*v*ds(1) + p*v*ds(3)
    L = source*v*dx + (5 + y + exact)*v*ds(1) + (5 + x + exact)*v*ds(3)
    bcs = [d.DirichletBC(space, exact, side) for side in (0, 2)]
    rule = d.QGauss(6)
    options = dict(quadrature=rule, cache_dir=tmp_path)
    local = d.LocalAssembler(a, L, **options)
    fv, face_values = d.FEValues(space, rule), d.FEFaceValues(space, rule)
    matrix = np.zeros((space.n_dofs, space.n_dofs))
    rhs = np.zeros(space.n_dofs)
    for cell in space.active_cells():
        fv.reinit(cell)
        qx, qy = fv.quadrature_points.T
        gradients = fv.shape_gradients
        cell_matrix = np.einsum("qia,qja,q->ij", gradients, gradients, fv.JxW)
        cell_rhs = fv.shape_values.T @ ((-20 * (qx**3 + qy**3)) * fv.JxW)
        actual_matrix, actual_rhs = local.cell(cell)
        np.testing.assert_allclose(actual_matrix, cell_matrix, atol=ATOL, rtol=0)
        np.testing.assert_allclose(actual_rhs, cell_rhs, atol=ATOL, rtol=0)
        for index, face in enumerate(cell.faces()):
            if not face.at_boundary or face.boundary_id not in (1, 3):
                continue
            face_values.reinit(cell, index)
            qx, qy = face_values.quadrature_points.T
            density = exact_field(qx, qy) + (5 + qy if face.boundary_id == 1 else 5 + qx)
            basis, weights = face_values.shape_values, face_values.JxW
            expected_matrix = basis.T @ (weights[:, None] * basis)
            expected_rhs = basis.T @ (weights * density)
            actual_matrix, actual_rhs = local.face(cell, index)
            np.testing.assert_allclose(actual_matrix, expected_matrix, atol=ATOL, rtol=0)
            np.testing.assert_allclose(actual_rhs, expected_rhs, atol=ATOL, rtol=0)
            cell_matrix += expected_matrix
            cell_rhs += expected_rhs
        ids = cell.dof_indices
        matrix[np.ix_(ids, ids)] += cell_matrix
        rhs[ids] += cell_rhs

    probe = np.linspace(-1, 1, space.n_dofs)
    np.testing.assert_allclose(d.assemble(a, **options).vmult(probe), matrix @ probe, atol=ATOL, rtol=0)
    np.testing.assert_allclose(d.assemble(L, **options), rhs, atol=ATOL, rtol=0)

    handler = space.dof_handler
    nodes = d.DoFTools.map_dofs_to_support_points(handler)
    values = exact_field(*nodes.T)
    constraints = d.AffineConstraints()
    d.DoFTools.make_hanging_node_constraints(handler, constraints)
    d.VectorTools.interpolate_boundary_values(handler, 0, exact, constraints)
    d.VectorTools.interpolate_boundary_values(handler, 2, exact, constraints)
    constraints.close()
    assert any(constraints.entries(i) for i in range(space.n_dofs))
    np.testing.assert_allclose(constraints.distribute(values.tolist()), values, atol=ATOL, rtol=0)
    system = d.assemble_system(a, L, bcs=bcs, **options)
    assert any(system.constraints.entries(i) for i in range(space.n_dofs))

    result = d.Function(space)
    report = d.solve(a == L, result, bcs=bcs, backend="cg", rtol=1e-13, atol=1e-14, **options)
    assert report.converged
    assert report.free_residual_norm < 1e-10
    np.testing.assert_allclose(result.snapshot()[1], values, atol=2e-10, rtol=0)

    class Exact(d.SpatialFunction):
        def value(self, point, component=0):
            return exact_field(*point)

    assert d.errornorm(Exact(), result, "L2") < 2e-10


def test_q5_vector_path_and_dynamic_matrix_free(tmp_path):
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)
    space = d.VectorFunctionSpace(mesh, "Q", 5)
    p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    form = ufl.inner(p, v)*ufl.dx
    points = d.DoFTools.map_dofs_to_support_points(space.dof_handler)
    cell, = space.active_cells()
    rule = d.QGauss(6)
    fv = d.FEValues(space, rule)
    fv.reinit(cell)
    # Read each basis function's component instead of assuming that higher
    # order FESystem DoFs alternate in the cell's local numbering.
    active = np.any(fv.shape_values != 0, axis=0)
    np.testing.assert_array_equal(active.sum(axis=1), 1)
    x, y = points[cell.dof_indices].T
    values = np.empty(space.n_dofs)
    values[cell.dof_indices] = np.where(active[:, 0], x**5, y**5)
    direction = d.Function(space).assign(values)
    options = dict(quadrature=rule, cache_dir=tmp_path)
    action = d.assemble(form, **options).vmult(values)
    assert values @ action == pytest.approx(2. / 11., abs=ATOL, rel=0)
    for method in ("fe_values", "matrix_free"):
        np.testing.assert_allclose(d.apply(form, direction, method=method, **options),
                                   action, atol=ATOL, rtol=0)


@pytest.mark.parametrize("degree", [5, 6])
def test_high_order_readback_uses_equispaced_vtk_points(tmp_path, degree):
    if os.environ.get("PY_DEALII_REQUIRE_PYVISTA") != "1":
        pytest.importorskip("pyvista")
    import pyvista
    from vtkmodules.vtkCommonCore import reference

    mesh = mesh_with_hanging_nodes()
    space = d.FunctionSpace(mesh, "Q", degree)
    support = d.DoFTools.map_dofs_to_support_points(space.dof_handler)
    field = d.Function(space).assign(exact_field(*support.T))
    output = d.DataOut(solution=field)
    output.build_patches(n_subdivisions=degree)
    native = output.to_pyvista()
    path = tmp_path / f"q{degree}.vtu"
    output.write_vtu(path)
    saved = pyvista.read(path)
    assert saved.n_cells == mesh.n_active_cells()
    np.testing.assert_array_equal(saved.celltypes, pyvista.CellType.LAGRANGE_QUADRILATERAL)
    nodes_per_cell = (degree + 1)**2
    np.testing.assert_array_equal(np.diff(saved.offset), nodes_per_cell)
    np.testing.assert_array_equal(saved.cell_connectivity, native.cell_connectivity)
    np.testing.assert_array_equal(saved.points, native.points)
    np.testing.assert_array_equal(saved["solution"], native["solution"])
    x, y, _ = saved.points.astype(float).T
    np.testing.assert_allclose(saved["solution"], exact_field(x, y), atol=5e-7, rtol=0)
    # The first subdivision of a half-unit edge is one of the VTK nodes
    # and is absent from the Gauss-Lobatto FE_Q layout.
    equispaced_point = 0.5 / degree
    assert np.any(np.isclose(x, equispaced_point))
    assert not np.any(np.isclose(support[:, 0], equispaced_point))

    for index, cell in enumerate(space.active_cells()):
        vtk_cell = saved.GetCell(index)
        u, v = 0.37, 0.41
        weights, point = [0.] * nodes_per_cell, [0.] * 3
        vtk_cell.EvaluateLocation(reference(0), [u, v, 0.], point, weights)
        corner = np.asarray(cell.vertices)
        coordinate = np.array([(1-u)*(1-v), u*(1-v), (1-u)*v, u*v]) @ corner
        np.testing.assert_allclose(point[:2], coordinate, atol=5e-7, rtol=0)
        ids = saved.cell_connectivity[saved.offset[index]:saved.offset[index + 1]]
        actual = np.asarray(weights) @ saved["solution"][ids]
        assert actual == pytest.approx(exact_field(*coordinate), abs=5e-7, rel=0)
    assert field.plot(window_size=(320, 240)).size == (320, 240)
