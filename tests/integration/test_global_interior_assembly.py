"""Scalar dS assembly on planar DG meshes and joint constrained scatter."""

import numpy as np
import pytest
import ufl

import dealii as d

pytest.importorskip("dealii._native")


def patch(*, adaptive=False, degree=1, family="DG"):
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(
        tria, (2, 1), (0., 0.), (2., 1.), colorize=True,
    )
    if adaptive:
        max(tria.active_cells(), key=lambda c: c.center[0]).set_refine_flag()
        tria.execute_coarsening_and_refinement()
    return d.FunctionSpace(tria, family, degree)


def dense(matrix):
    rows, cols = matrix.shape
    return np.array([[matrix.el(i, j) for j in range(cols)] for i in range(rows)])


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0., atol=3e-12)


def upwind(space, speed):
    p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    n = ufl.FacetNormal(space.ufl_domain())
    vn = d.Constant(space.triangulation, speed) * n("+")[0]
    trace = ufl.conditional(ufl.ge(vn, 0), p("+"), p("-"))
    return vn * trace * ufl.jump(v) * ufl.dS


def native_side(space, rule, cell, face, subface):
    if subface is None:
        evaluator = d.FEFaceValues(space, rule)
        evaluator.reinit(cell, face)
    else:
        evaluator = d.FESubfaceValues(space, rule)
        evaluator.reinit(cell, face, subface)
    return evaluator


@pytest.mark.parametrize("speed", [2., -2., 0.])
@pytest.mark.parametrize("adaptive", [False, True])
def test_upwind_matrix_against_explicit_trace_contraction(tmp_path, speed, adaptive):
    space = patch(adaptive=adaptive)
    form = upwind(space, speed)
    quadrature = d.QGauss(3)
    evaluator = d.FEInterfaceValues(space, quadrature)
    assembler = d.LocalAssembler(form, quadrature=quadrature, cache_dir=tmp_path)
    expected = d.SparseMatrix(d.DoFTools.make_flux_sparsity_pattern(space.dof_handler))
    for face in space.interior_faces():
        plus = native_side(space, quadrature, face.plus_cell, face.plus_face, face.plus_subface)
        minus = native_side(space, quadrature, face.minus_cell, face.minus_face, face.minus_subface)
        distances = np.linalg.norm(plus.quadrature_points[:, None] - minus.quadrature_points, axis=2)
        aligned = distances.argmin(axis=1)
        close(distances.min(axis=1), 0.)
        close(plus.JxW, minus.JxW[aligned])
        close(plus.normal_vectors, -minus.normal_vectors[aligned])
        P, M = plus.shape_values, minus.shape_values[aligned]
        jump = np.concatenate((P, -M), axis=1)
        vn = speed * plus.normal_vectors[:, 0]
        trace = np.concatenate((P * (vn >= 0)[:, None], M * (vn < 0)[:, None]), axis=1)
        tensor = jump.T @ ((plus.JxW * vn)[:, None] * trace)
        indices = np.concatenate((face.plus_cell.dof_indices, face.minus_cell.dof_indices))
        expected.add(indices, indices, tensor)

        local_indices, local = assembler.interior_face(face)
        order = [list(indices).index(i) for i in local_indices]
        close(local, tensor[np.ix_(order, order)])

        # Swapping sides and recomputing the normal gives the same operator.
        evaluator.reinit(face.minus_cell, face.minus_face, face.minus_subface,
                         face.plus_cell, face.plus_face, face.plus_subface)
        new_vn = speed * evaluator.plus.normal_vectors[:, 0]
        P, M = evaluator.plus.shape_values, evaluator.minus.shape_values
        swapped_jump = np.concatenate((-M, P), axis=1)
        swapped_trace = np.concatenate((M * (new_vn < 0)[:, None],
                                        P * (new_vn >= 0)[:, None]), axis=1)
        close(swapped_jump.T @ ((evaluator.plus.JxW * new_vn)[:, None] * swapped_trace), tensor)

    matrix = d.assemble(form, quadrature=quadrature, cache_dir=tmp_path)
    expected = dense(expected)
    close(dense(matrix), expected)
    close(expected.sum(axis=0), 0.)
    assert np.any(np.abs(expected) > 1e-12) == (speed != 0.)


def test_coefficient_values_gradients_and_continuous_test(tmp_path):
    space = patch(adaptive=True)
    coefficient_space = d.FunctionSpace(space.triangulation, "DG", 1)
    w = d.Function(coefficient_space)
    values = np.arange(coefficient_space.n_dofs, dtype=float) / 8.
    with w.edit() as entries:
        entries[:] = values
    v = ufl.TestFunction(space)
    flux = (ufl.avg(w) * ufl.jump(v) +
            ufl.dot(ufl.grad(w("-")), ufl.grad(v("+"))) +
            ufl.dot(ufl.grad(w("+")), ufl.grad(v("-")))) * ufl.dS
    rule = d.QGauss(3)
    test = d.FEInterfaceValues(space, rule)
    coefficient = d.FEInterfaceValues(coefficient_space, rule)
    expected = np.zeros(space.n_dofs)
    cells = {c.active_cell_index: c for c in coefficient_space.active_cells()}
    for face in space.interior_faces():
        test.reinit(face)
        plus, minus = test.plus, test.minus
        coefficient.reinit(cells[face.plus_cell.active_cell_index], face.plus_face, face.plus_subface,
                           cells[face.minus_cell.active_cell_index], face.minus_face, face.minus_subface)
        cp, cm = coefficient.plus, coefficient.minus
        wp, wm = cp.get_function_values(w), cm.get_function_values(w)
        gp, gm = cp.get_function_gradients(w), cm.get_function_gradients(w)
        average = (wp + wm) / 2.
        expected[face.plus_cell.dof_indices] += plus.shape_values.T @ (plus.JxW * average)
        expected[face.minus_cell.dof_indices] -= minus.shape_values.T @ (plus.JxW * average)
        expected[face.plus_cell.dof_indices] += np.einsum("q,qid,qd->i", plus.JxW, plus.shape_gradients, gm)
        expected[face.minus_cell.dof_indices] += np.einsum("q,qid,qd->i", plus.JxW, minus.shape_gradients, gp)
    close(d.assemble(flux, quadrature=rule, cache_dir=tmp_path), expected)

    local = d.LocalAssembler(flux, quadrature=rule, cache_dir=tmp_path)
    face = next(iter(space.interior_faces()))
    indices, before = local.interior_face(face)
    w.assign(2. * values)
    updated_indices, after = local.interior_face(face)
    assert updated_indices == indices
    close(after, 2. * before)
    close(d.assemble(flux, quadrature=rule, cache_dir=tmp_path), 2. * expected)

    continuous = patch(family="Q")
    test_h1 = ufl.TestFunction(continuous)
    close(d.assemble(ufl.jump(test_h1) * ufl.dS, cache_dir=tmp_path), 0.)


@pytest.mark.parametrize("speed", [1., -1.])
def test_manufactured_transport_with_exterior_inflow_and_reaction(tmp_path, speed):
    space = patch(adaptive=True)
    domain = space.ufl_domain()
    p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    x, n = ufl.SpatialCoordinate(domain), ufl.FacetNormal(domain)
    exterior_vn = speed * n[0]
    outflow = ufl.conditional(ufl.ge(exterior_vn, 0), exterior_vn, 0.)
    inflow = ufl.conditional(ufl.lt(exterior_vn, 0), -exterior_vn, 0.)
    exact = 1. + x[0] + x[1]
    a = (p * v - speed * p * v.dx(0)) * ufl.dx + upwind(space, speed) + outflow * p * v * ufl.ds
    L = (exact + speed) * v * ufl.dx + inflow * exact * v * ufl.ds
    options = dict(cache_dir=tmp_path, quadrature=d.QGauss(3))
    raw = d.assemble(a, **options)
    system = d.assemble_system(a, L, **options)
    assert not any(system.constraints.is_constrained(i) for i in range(space.n_dofs))
    close(dense(raw), dense(system.matrix))
    close(d.assemble(L, **options), system.rhs)
    solution = d.Function(space)
    report = d.solve(a == L, solution, solver="gmres", **options)
    assert report.converged
    expected = d.Function(space)
    expected.interpolate(exact)
    close(solution.snapshot()[1], expected.snapshot()[1])


def test_joint_inhomogeneous_rows_and_load_only_faces(tmp_path):
    space = patch()
    p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    a = p * v * ufl.dx + upwind(space, -1.)
    L = v * ufl.dx + ufl.jump(v) * ufl.dS
    opts = dict(cache_dir=tmp_path)
    raw_matrix = dense(d.assemble(a, **opts))
    raw_rhs = d.assemble(L, **opts)

    face, = space.interior_faces()
    i, j = int(face.plus_cell.dof_indices[1]), int(face.minus_cell.dof_indices[0])
    rows = d.AffineConstraints(space.dof_handler)
    rows.add_constraint(i, [(j, .7)], inhomogeneity=.2)
    rows.close()
    free = np.delete(np.arange(space.n_dofs), i)
    extension = np.eye(space.n_dofs)
    extension[i, i] = 0.
    extension[i, j] = .7
    extension = extension[:, free]
    shift = np.zeros(space.n_dofs)
    shift[i] = .2

    system = d.assemble_system(a, L, constraints=rows, **opts)
    close(dense(system.matrix)[np.ix_(free, free)], extension.T @ raw_matrix @ extension)
    close(system.rhs[free], extension.T @ (raw_rhs - raw_matrix @ shift))

    cell_operator = p * v * ufl.dx
    pure_cell = d.assemble(cell_operator, **opts)
    load_only = d.assemble_system(cell_operator, L, **opts)
    close(dense(load_only.matrix), dense(pure_cell))
    close(load_only.rhs, raw_rhs)


def test_geometry_and_equal_traces_use_one_physical_interface(tmp_path):
    space = patch(adaptive=True)
    domain = space.ufl_domain()
    x = ufl.SpatialCoordinate(domain)
    normal = ufl.FacetNormal(domain)
    opts = dict(cache_dir=tmp_path)
    # The interface length is two vertical half segments and four fine edges.
    measure = ufl.dS(domain=domain)
    assert d.assemble(1 * measure, **opts) == pytest.approx(3.)
    assert d.assemble((normal("+")[0] + normal("-")[0]) * measure, **opts) == pytest.approx(0.)
    field = d.Function(space)
    field.interpolate(x[0] + 2. * x[1])
    assert d.assemble(ufl.jump(field) ** 2 * measure, **opts) == pytest.approx(0., abs=3e-12)


def test_explicit_facet_quadrature_and_stale_local_layout(tmp_path):
    space = patch()
    p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    form = ufl.jump(p) * ufl.jump(v) * ufl.dS
    opts = dict(cache_dir=tmp_path)
    rule = d.Quadrature([(0.5,)], [1.])
    close(dense(d.assemble(form, quadrature=rule, **opts)),
          dense(d.assemble(form, quadrature=d.QGauss(1), **opts)))
    with pytest.raises(ValueError, match="integration dimension"):
        d.assemble(form, quadrature=d.Quadrature([(0.5, 0.5)], [1.]), **opts)
    with pytest.raises(ValueError, match="integration dimension"):
        d.assemble(form + p * v * ufl.dx, quadrature=rule, **opts)

    assembler = d.LocalAssembler(form, **opts)
    interface, = space.interior_faces()
    indices, matrix = assembler.interior_face(interface)
    assert matrix.shape == (len(indices), len(indices))
    d.DoFRenumbering.Cuthill_McKee(space.dof_handler)
    with pytest.raises(ValueError, match="stale"):
        assembler.interior_face(interface)


def aligned_native_sides(space, quadrature, face):
    plus = native_side(space, quadrature, face.plus_cell, face.plus_face, face.plus_subface)
    minus = native_side(space, quadrature, face.minus_cell, face.minus_face, face.minus_subface)
    distances = np.linalg.norm(plus.quadrature_points[:, None] - minus.quadrature_points, axis=2)
    close(distances.min(axis=1), 0.)
    return plus, minus, distances.argmin(axis=1)


@pytest.mark.parametrize("adaptive", [False, True])
def test_vector_diffusion_penalty_and_joint_scatter(tmp_path, adaptive):
    mesh = patch(adaptive=adaptive).triangulation
    space = d.VectorFunctionSpace(mesh, "DG", 1, components=3)
    assert space.ufl_element().sobolev_space == ufl.L2
    assert space.ufl_element().reference_value_shape == (3,)
    assert all(element.sobolev_space == ufl.L2 for element in space.ufl_element().sub_elements)
    u, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    normal = ufl.FacetNormal(space.ufl_domain())
    # Nondiagonal penalty exercises coupling between distinct components.
    penalty = np.array([[3., 1., 0.], [1., 4., .5], [0., .5, 2.]])
    facet = (ufl.inner(ufl.dot(ufl.as_matrix(penalty.tolist()), ufl.jump(u)), ufl.jump(v))
             - ufl.inner(ufl.dot(ufl.avg(ufl.grad(u)), normal("+")), ufl.jump(v))
             - ufl.inner(ufl.dot(ufl.avg(ufl.grad(v)), normal("+")), ufl.jump(u))) * ufl.dS
    quadrature = d.QGauss(3)
    opts = dict(cache_dir=tmp_path)
    local = d.LocalAssembler(facet, quadrature=quadrature, **opts)
    interfaces = d.FEInterfaceValues(space, quadrature)
    expected = d.SparseMatrix(d.DoFTools.make_flux_sparsity_pattern(space.dof_handler))
    for face in space.interior_faces():
        plus, minus, aligned = aligned_native_sides(space, quadrature, face)
        jump = np.concatenate((plus.shape_values, -minus.shape_values[aligned]), axis=1)
        average = .5 * np.concatenate((plus.shape_gradients, minus.shape_gradients[aligned]), axis=1)
        normal_derivative = np.einsum("qica,qa->qic", average, plus.normal_vectors)
        penalty_matrix = np.einsum("q,qic,cd,qjd->ij", plus.JxW, jump, penalty, jump)
        consistency = np.einsum("q,qic,qjc->ij", plus.JxW, jump, normal_derivative)
        tensor = penalty_matrix - consistency - consistency.T
        indices = np.concatenate((face.plus_cell.dof_indices, face.minus_cell.dof_indices))
        expected.add(indices, indices, tensor)
        joint, actual = local.interior_face(face)
        order = [list(indices).index(i) for i in joint]
        close(actual, tensor[np.ix_(order, order)])
        interfaces.reinit(face)
        close(interfaces.jump_in_shape_values, jump[:, order])
        close(interfaces.average_of_shape_gradients, average[:, order])
    close(dense(d.assemble(facet, quadrature=quadrature, **opts)), dense(expected))

    mass = ufl.inner(u, v) * ufl.dx
    boundary = ufl.inner(u, v) * ufl.ds
    load = ufl.dot(ufl.as_vector((1., 2., 3.)), v) * ufl.dx
    combined = mass + boundary + facet
    expected_all = dense(d.assemble(mass, **opts)) + dense(d.assemble(boundary, **opts)) + dense(expected)
    system = d.assemble_system(combined, load, **opts)
    close(dense(system.matrix), expected_all)
    close(system.rhs, d.assemble(load, **opts))


def test_tensor_traction_and_basis_component_order(tmp_path, monkeypatch):
    mesh = patch(adaptive=True).triangulation
    stress_space = d.TensorFunctionSpace(mesh, "DGQ", 1, shape=(3, 2))
    vector_space = d.VectorFunctionSpace(mesh, "DG", 1, components=3)
    assert stress_space.ufl_element().reference_value_shape == (3, 2)
    assert stress_space.finite_element.n_components == 6
    stress = d.Function(stress_space)
    values = np.linspace(-.75, 1.25, stress_space.n_dofs)
    stress.assign(values)
    v = ufl.TestFunction(vector_space)
    n = ufl.FacetNormal(mesh.ufl_domain())
    form = (ufl.inner(ufl.jump(stress, n), ufl.avg(v))
            + ufl.dot(ufl.avg(ufl.grad(stress))[2, 0, :], ufl.avg(ufl.grad(v))[1, :])) * ufl.dS
    rule = d.QGauss(3)
    opts = dict(cache_dir=tmp_path, quadrature=rule)
    local = d.LocalAssembler(form, **opts)
    expected = np.zeros(vector_space.n_dofs)
    stress_cells = {cell.active_cell_index: cell for cell in stress_space.active_cells()}
    evaluator = d.FEInterfaceValues(stress_space, rule)
    for face in vector_space.interior_faces():
        plus, minus, aligned = aligned_native_sides(vector_space, rule, face)
        vector_cells = (face.plus_cell, face.minus_cell)
        tensor_cells = [stress_cells[cell.active_cell_index] for cell in vector_cells]
        tp = native_side(stress_space, rule, tensor_cells[0], face.plus_face, face.plus_subface)
        tm = native_side(stress_space, rule, tensor_cells[1], face.minus_face, face.minus_subface)
        sources = (tp, tm)
        coefficients = [values[cell.dof_indices] for cell in tensor_cells]
        tensors = [side.get_function_values(stress).reshape(-1, 3, 2) for side in sources]
        gradients = [np.einsum("qica,i->qca", side.shape_gradients, values)
                     for side, values in zip(sources, coefficients, strict=True)]
        traction = np.einsum("qca,qa->qc", tensors[0] - tensors[1][aligned], plus.normal_vectors)
        gradient = .5 * (gradients[0][:, 4] + gradients[1][aligned, 4])
        expected_local = []
        for cell, values_side, grad_side in (
                (vector_cells[0], plus.shape_values, plus.shape_gradients),
                (vector_cells[1], minus.shape_values[aligned], minus.shape_gradients[aligned])):
            contribution = .5 * (np.einsum("q,qic,qc->i", plus.JxW, values_side, traction)
                                 + np.einsum("q,qia,qa->i", plus.JxW, grad_side[:, :, 1], gradient))
            expected[cell.dof_indices] += contribution
            expected_local.extend(zip(cell.dof_indices, contribution, strict=True))
        local_indices, rhs = local.interior_face(face)
        ordered = dict(expected_local)
        close(rhs, [ordered[index] for index in local_indices])

        evaluator.reinit(tensor_cells[0], face.plus_face, face.plus_subface,
                         tensor_cells[1], face.minus_face, face.minus_subface)
        assert evaluator.plus.shape_values.shape[2:] == (3, 2)
        assert evaluator.plus.shape_gradients.shape[2:] == (3, 2, 2)
        close(evaluator.plus.get_function_values(stress), tensors[0])
        close(evaluator.get_jump_in_function_values(stress), tensors[0] - tensors[1][aligned])
        close(evaluator.plus.get_function_gradients(stress), gradients[0].reshape(-1, 3, 2, 2))
    close(d.assemble(form, **opts), expected)
    stress.assign(2. * values)
    close(d.assemble(form, **opts), 2. * expected)

    volume = stress[2, 0] * v[0] * ufl.dx
    boundary = stress[0, 1] * v[1] * ufl.ds
    expected_all = d.assemble(volume, cache_dir=tmp_path) + d.assemble(boundary, cache_dir=tmp_path)
    snapshots = []
    original_snapshot = stress.snapshot

    def capture():
        snapshots.append(stress)
        return original_snapshot()

    monkeypatch.setattr(stress, "snapshot", capture)
    close(d.assemble(volume + boundary + form, cache_dir=tmp_path), expected_all + 2. * expected)
    assert snapshots == [stress]

    uniform = np.empty(stress_space.n_dofs)
    constant_tensor = np.array([1., 2., 3., 5., 7., 11.])
    element = stress_space.finite_element
    local_components = [element.system_to_component_index(i)[0]
                        for i in range(element.n_dofs_per_cell())]
    for cell in stress_space.active_cells():
        uniform[cell.dof_indices] = constant_tensor[local_components]
    stress.assign(uniform)
    close(d.assemble(form, **opts), 0.)

    trial, test = ufl.TrialFunction(stress_space), ufl.TestFunction(stress_space)
    tensor_matrix = d.assemble(ufl.inner(ufl.jump(trial), ufl.jump(test)) * ufl.dS, **opts)
    assert tensor_matrix.shape == (stress_space.n_dofs, stress_space.n_dofs)
    close(dense(tensor_matrix), dense(tensor_matrix).T)
    close(dense(tensor_matrix).sum(axis=1), 0.)


def test_vector_interior_preflight_rejects_unrelated_layouts(tmp_path):
    mesh = patch().triangulation
    first = d.VectorFunctionSpace(mesh, "DG", 1, components=3)
    second = d.VectorFunctionSpace(mesh, "DG", 1, components=3)
    u, v = ufl.TrialFunction(first), ufl.TestFunction(second)
    cache = tmp_path / "jit"
    with pytest.raises(ValueError, match="same DoF handler"):
        d.assemble(ufl.inner(ufl.jump(u), ufl.jump(v)) * ufl.dS,
                   cache_dir=cache, compiler="missing-compiler")
    assert not cache.exists()
