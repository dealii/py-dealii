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
